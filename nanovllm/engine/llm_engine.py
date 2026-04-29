import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


def _dp_worker_fn(config, dp_rank, conn):
    """Entry point for a DP worker process (dp_rank >= 1).

    Each DP worker manages its own TP group and scheduler independently.
    It receives commands from the main process via a Pipe connection.
    """
    Sequence.block_size = config.kvcache_block_size
    ctx = mp.get_context("spawn")
    tp_events = []
    tp_procs = []
    for tp_rank in range(1, config.tensor_parallel_size):
        event = ctx.Event()
        p = ctx.Process(target=ModelRunner, args=(config, tp_rank, event, dp_rank))
        p.start()
        tp_procs.append(p)
        tp_events.append(event)

    model_runner = ModelRunner(config, 0, tp_events, dp_rank)
    scheduler = Scheduler(config)
    request_id_map = {}

    while True:
        cmd = conn.recv()
        if cmd[0] == "add_request":
            request_id, tokens, sp = cmd[1], cmd[2], cmd[3]
            seq = Sequence(tokens, sp)
            request_id_map[seq.seq_id] = request_id
            scheduler.add(seq)
        elif cmd[0] == "step":
            if scheduler.is_finished():
                conn.send(([], 0, True))
            else:
                seqs, is_prefill = scheduler.schedule()
                num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
                token_ids = model_runner.call("run", seqs, is_prefill)
                scheduler.postprocess(seqs, token_ids, is_prefill)
                outputs = []
                for seq in seqs:
                    if seq.is_finished:
                        rid = request_id_map.pop(seq.seq_id)
                        outputs.append((rid, seq.completion_token_ids))
                conn.send((outputs, num_tokens, scheduler.is_finished()))
        elif cmd[0] == "exit":
            model_runner.call("exit")
            del model_runner
            for p in tp_procs:
                p.join()
            break


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.dp_size = config.data_parallel_size

        # Load tokenizer and set eos before spawning workers
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id

        ctx = mp.get_context("spawn")

        # Spawn remote DP workers (dp_rank >= 1), each manages its own TP group
        self.dp_conns = []
        self.dp_procs = []
        for dp_rank in range(1, self.dp_size):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_dp_worker_fn, args=(config, dp_rank, child_conn))
            p.start()
            self.dp_conns.append(parent_conn)
            self.dp_procs.append(p)

        # DP group 0: local ModelRunner + Scheduler (same as original single-DP path)
        self.tp_procs = []
        self.tp_events = []
        for tp_rank in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, tp_rank, event, 0))
            process.start()
            self.tp_procs.append(process)
            self.tp_events.append(event)
        self.model_runner = ModelRunner(config, 0, self.tp_events, 0)
        self.scheduler = Scheduler(config)

        self._next_request_id = 0
        self._request_id_map = {}  # seq_id -> request_id for local DP group 0
        self._dp_next = 0  # round-robin counter
        self._dp_finished = [False] * self.dp_size
        atexit.register(self.exit)

    def exit(self):
        # Exit local DP group 0
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.tp_procs:
            p.join()
        # Exit remote DP workers
        for conn in self.dp_conns:
            conn.send(("exit",))
        for p in self.dp_procs:
            p.join()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        request_id = self._next_request_id
        self._next_request_id += 1
        dp_rank = self._dp_next % self.dp_size
        self._dp_next += 1

        if dp_rank == 0:
            seq = Sequence(prompt, sampling_params)
            self._request_id_map[seq.seq_id] = request_id
            self.scheduler.add(seq)
        else:
            self.dp_conns[dp_rank - 1].send(("add_request", request_id, prompt, sampling_params))

    def step(self):
        all_outputs = []
        total_num_tokens = 0

        # Send step to all remote DP workers first (non-blocking sends for parallelism)
        for i, conn in enumerate(self.dp_conns):
            if not self._dp_finished[i + 1]:
                conn.send(("step",))

        # Run local DP group 0
        if not self._dp_finished[0]:
            if self.scheduler.is_finished():
                self._dp_finished[0] = True
            else:
                seqs, is_prefill = self.scheduler.schedule()
                num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
                token_ids = self.model_runner.call("run", seqs, is_prefill)
                self.scheduler.postprocess(seqs, token_ids, is_prefill)
                for seq in seqs:
                    if seq.is_finished:
                        rid = self._request_id_map.pop(seq.seq_id)
                        all_outputs.append((rid, seq.completion_token_ids))
                total_num_tokens += num_tokens
                if self.scheduler.is_finished():
                    self._dp_finished[0] = True

        # Collect results from remote DP workers
        for i, conn in enumerate(self.dp_conns):
            if not self._dp_finished[i + 1]:
                outputs, num_tokens, finished = conn.recv()
                all_outputs.extend(outputs)
                total_num_tokens += num_tokens
                if finished:
                    self._dp_finished[i + 1] = True

        return all_outputs, total_num_tokens

    def is_finished(self):
        return all(self._dp_finished)

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        prefill_throughput = decode_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens = self.step()
            if num_tokens > 0:
                prefill_throughput = num_tokens / (perf_counter() - t)
            else:
                decode_throughput = -num_tokens / (perf_counter() - t)
            pbar.set_postfix({
                "Prefill": f"{int(prefill_throughput)}tok/s",
                "Decode": f"{int(decode_throughput)}tok/s",
            })
            for request_id, token_ids in output:
                outputs[request_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[rid] for rid in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        # Reset state for next generate call
        self._dp_finished = [False] * self.dp_size
        self._dp_next = 0
        return outputs

import os
import torch
from torch import nn
from nanovllm.utils.context import get_context

_NAIVE_ATTN = os.environ.get("NANOVLLM_NAIVE_ATTN", "0") == "1"
"""
原来的速度： Prefill=34tok/s, Decode=67tok/s
使用新的实现：Prefill=35tok/s, Decode=43tok/s
"""

if not _NAIVE_ATTN:
    import triton
    import triton.language as tl
    from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache


# ==================== Naive Implementations (for learning) ====================
# 设置环境变量 NANOVLLM_NAIVE_ATTN=1 启用，纯 PyTorch 实现，不依赖 Triton / Flash Attention

def _gather_from_paged_cache(k_cache, v_cache, block_ids, seqlen):
    """从 paged KV cache 中按 block_table 收集指定序列的 KV。

    Args:
        k_cache:   (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache:   (num_blocks, block_size, num_kv_heads, head_dim)
        block_ids: (max_blocks_per_seq,)  该序列使用的 block id 列表
        seqlen:    该序列的实际 token 数

    Returns:
        k: (seqlen, num_kv_heads, head_dim)
        v: (seqlen, num_kv_heads, head_dim)
    """
    block_size = k_cache.shape[1]
    num_blocks_needed = (seqlen + block_size - 1) // block_size
    k_parts, v_parts = [], []
    for i in range(num_blocks_needed):
        bid = block_ids[i]
        if i == num_blocks_needed - 1:
            # 最后一个 block 可能不满
            remaining = seqlen - i * block_size
            k_parts.append(k_cache[bid, :remaining])
            v_parts.append(v_cache[bid, :remaining])
        else:
            k_parts.append(k_cache[bid])
            v_parts.append(v_cache[bid])
    return torch.cat(k_parts, dim=0), torch.cat(v_parts, dim=0)


def _expand_kv_heads(x, num_heads):
    """GQA: 将 (seq, num_kv_heads, head_dim) 扩展为 (seq, num_heads, head_dim)。

    当 num_kv_heads < num_heads 时，每个 kv head 重复 num_heads/num_kv_heads 次。
    """
    num_kv_heads = x.shape[1]
    if num_kv_heads == num_heads:
        return x
    num_groups = num_heads // num_kv_heads
    # (seq, kv_h, dim) -> (seq, kv_h, groups, dim) -> (seq, num_heads, dim)
    return x.unsqueeze(2).expand(-1, -1, num_groups, -1).reshape(x.shape[0], num_heads, x.shape[2])


def store_kvcache_naive(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    """逐 token 将 key/value 写入 paged KV cache 对应的 slot 位置。

    Args:
        key:          (N, num_kv_heads, head_dim)  当前 step 新产生的 key
        value:        (N, num_kv_heads, head_dim)  当前 step 新产生的 value
        k_cache:      (num_blocks, block_size, num_kv_heads, head_dim)  paged key cache
        v_cache:      (num_blocks, block_size, num_kv_heads, head_dim)  paged value cache
        slot_mapping: (N,)  每个 token 在 cache 中的 flat slot 索引，-1 表示跳过
    """
    N, num_kv_heads, head_dim = key.shape
    # 展平 cache 为 (total_slots, num_kv_heads, head_dim) 方便按 slot 索引
    k_flat = k_cache.view(-1, num_kv_heads, head_dim)
    v_flat = v_cache.view(-1, num_kv_heads, head_dim)
    for i in range(N):
        slot = slot_mapping[i].item()
        if slot == -1:
            continue
        k_flat[slot] = key[i]
        v_flat[slot] = value[i]


def naive_attn_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, softmax_scale, causal=True, block_table=None):
    """标准 scaled dot-product attention，支持 variable-length packed 输入 (用于 prefill)。

    多个不同长度的序列 pack 在一起，用 cu_seqlens 标记每个序列的起止位置。

    Args:
        q:  (total_q, num_heads, head_dim)           packed query
        k:  (total_k, num_kv_heads, head_dim)         packed key (无 block_table)
            或 (num_blocks, block_size, num_kv_heads, head_dim) paged KV cache
        v:  同 k
        cu_seqlens_q: (batch+1,)  query 累积序列长度，如 [0, 5, 12] 表示两个序列长 5 和 7
        cu_seqlens_k: (batch+1,)  key 累积序列长度
        softmax_scale: 缩放因子，通常为 1/sqrt(head_dim)
        causal: 是否使用因果 mask（下三角）
        block_table: (batch, max_blocks_per_seq) 或 None

    Returns:
        output: (total_q, num_heads, head_dim)
    """
    batch_size = cu_seqlens_q.shape[0] - 1
    num_heads = q.shape[1]

    outputs = []
    for b in range(batch_size):
        sq = (cu_seqlens_q[b + 1] - cu_seqlens_q[b]).item()    # 当前序列 query 长度
        sk = (cu_seqlens_k[b + 1] - cu_seqlens_k[b]).item()    # 当前序列 key 长度

        # 1) 取出当前序列的 query
        q_b = q[cu_seqlens_q[b]:cu_seqlens_q[b + 1]]           # (sq, num_heads, head_dim)

        # 2) 取出当前序列的 key/value
        if block_table is not None:
            # prefix cache: 从 paged KV cache 中按 block_table 收集
            k_b, v_b = _gather_from_paged_cache(k, v, block_table[b], sk)
        else:
            # 普通 prefill: 从 packed tensor 中切片
            k_b = k[cu_seqlens_k[b]:cu_seqlens_k[b + 1]]       # (sk, num_kv_heads, head_dim)
            v_b = v[cu_seqlens_k[b]:cu_seqlens_k[b + 1]]

        # 3) GQA: 将 num_kv_heads 扩展到 num_heads（每个 kv head 服务多个 query head）
        k_b = _expand_kv_heads(k_b, num_heads)                  # (sk, num_heads, head_dim)
        v_b = _expand_kv_heads(v_b, num_heads)

        # 4) 转置为 (num_heads, seq_len, head_dim) 方便批量矩阵乘
        q_b = q_b.transpose(0, 1)                               # (num_heads, sq, head_dim)
        k_b = k_b.transpose(0, 1)                               # (num_heads, sk, head_dim)
        v_b = v_b.transpose(0, 1)                               # (num_heads, sk, head_dim)

        # 5) 计算 attention score: Q @ K^T * scale
        scores = torch.matmul(q_b, k_b.transpose(-2, -1)) * softmax_scale  # (num_heads, sq, sk)

        # 6) 因果 mask: query 位置 i 只能看到 key 位置 <= i
        if causal:
            offset = sk - sq     # prefix cache 时 q 从 offset 位置开始
            q_pos = torch.arange(sq, device=q.device).unsqueeze(1) + offset  # (sq, 1)
            k_pos = torch.arange(sk, device=q.device).unsqueeze(0)           # (1, sk)
            mask = k_pos > q_pos                                             # True = 未来位置，需屏蔽
            scores.masked_fill_(mask.unsqueeze(0), float('-inf'))

        # 7) softmax 归一化 + 加权求和
        attn_weights = torch.softmax(scores, dim=-1)                         # (num_heads, sq, sk)
        o_b = torch.matmul(attn_weights, v_b)                               # (num_heads, sq, head_dim)
        o_b = o_b.transpose(0, 1)                                           # (sq, num_heads, head_dim)
        outputs.append(o_b)

    return torch.cat(outputs, dim=0)                                         # (total_q, num_heads, head_dim)


def naive_attn_with_kvcache(q, k_cache, v_cache, cache_seqlens, block_table, softmax_scale, causal=True):
    """Naive decode attention: 从 paged KV cache 取出历史 KV，与当前 query 做 attention。

    Decode 阶段每次只生成 1 个 token，所以 seqlen_q=1。

    Args:
        q:             (batch, 1, num_heads, head_dim)
        k_cache:       (num_blocks, block_size, num_kv_heads, head_dim)  paged key cache
        v_cache:       (num_blocks, block_size, num_kv_heads, head_dim)  paged value cache
        cache_seqlens: (batch,)  每个序列的实际长度（包含当前 token）
        block_table:   (batch, max_blocks_per_seq)  每个序列的 block 映射表
        softmax_scale: 缩放因子
        causal: decode 时 seqlen_q=1，causal mask 等效于看全部历史

    Returns:
        output: (batch, 1, num_heads, head_dim)
    """
    batch_size = q.shape[0]
    num_heads = q.shape[2]

    outputs = []
    for b in range(batch_size):
        seqlen = cache_seqlens[b].item()
        q_b = q[b, 0]                                                       # (num_heads, head_dim)

        # 1) 从 paged cache 收集该序列的全部历史 KV
        k_b, v_b = _gather_from_paged_cache(k_cache, v_cache, block_table[b], seqlen)
        # k_b: (seqlen, num_kv_heads, head_dim)

        # 2) GQA 扩展
        k_b = _expand_kv_heads(k_b, num_heads)                              # (seqlen, num_heads, head_dim)
        v_b = _expand_kv_heads(v_b, num_heads)

        # 3) attention score: q @ k^T * scale
        scores = torch.einsum('hd,shd->hs', q_b, k_b) * softmax_scale      # (num_heads, seqlen)
        attn_weights = torch.softmax(scores, dim=-1)                         # (num_heads, seqlen)

        # 4) 加权求和得到输出
        o_b = torch.einsum('hs,shd->hd', attn_weights, v_b)                 # (num_heads, head_dim)
        outputs.append(o_b)

    return torch.stack(outputs, dim=0).unsqueeze(1)                          # (batch, 1, num_heads, head_dim)


# ==================== Triton / Flash Attention Implementations ====================

if not _NAIVE_ATTN:
    @triton.jit
    def store_kvcache_kernel(
        key_ptr,
        key_stride,
        value_ptr,
        value_stride,
        k_cache_ptr,
        v_cache_ptr,
        slot_mapping_ptr,
        D: tl.constexpr,
    ):
        idx = tl.program_id(0)
        slot = tl.load(slot_mapping_ptr + idx)
        if slot == -1: return
        key_offsets = idx * key_stride + tl.arange(0, D)
        value_offsets = idx * value_stride + tl.arange(0, D)
        key = tl.load(key_ptr + key_offsets)
        value = tl.load(value_ptr + value_offsets)
        cache_offsets = slot * D + tl.arange(0, D)
        tl.store(k_cache_ptr + cache_offsets, key)
        tl.store(v_cache_ptr + cache_offsets, value)

    def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
        N, num_heads, head_dim = key.shape
        D = num_heads * head_dim
        assert key.stride(-1) == 1 and value.stride(-1) == 1
        assert key.stride(1) == head_dim and value.stride(1) == head_dim
        assert k_cache.stride(1) == D and v_cache.stride(1) == D
        assert slot_mapping.numel() == N
        store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)
else:
    store_kvcache = store_kvcache_naive


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            if _NAIVE_ATTN:
                o = naive_attn_varlen_func(q, k, v,
                                           max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                           max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                           softmax_scale=self.scale, causal=True, block_table=context.block_tables)
            else:
                o = flash_attn_varlen_func(q, k, v,
                                           max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                           max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                           softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            if _NAIVE_ATTN:
                o = naive_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                            cache_seqlens=context.context_lens, block_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True)
            else:
                o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                            cache_seqlens=context.context_lens, block_table=context.block_tables,
                                            softmax_scale=self.scale, causal=True)
        return o

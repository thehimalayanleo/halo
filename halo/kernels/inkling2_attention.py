"""Fused Triton FlashAttention (forward and backward) for Inkling 2's compact relative-logits bias, sliding window,
packed documents, GQA, and query-conditioned attention sinks without scatter atomics on relative-bias gradients."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.kernels.inkling2 import inkling2_kernels_enabled

_FA3_ENABLED = env_flag("HALO_INKLING2_DISTANT_KEYS", False)
if _FA3_ENABLED:
    try:
        from flash_attn_interface import _flash_attn_backward, flash_attn_func
    except (ImportError, OSError):
        _FA3_ENABLED = False

_RCP_LN2 = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
_large_smem_cache: dict[int, bool] = {}


def _has_large_smem(device: torch.device) -> bool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _large_smem_cache.get(idx)
    if cached is None:
        cached = torch.cuda.get_device_properties(idx).shared_memory_per_block_optin >= 163840
        _large_smem_cache[idx] = cached
    return cached


# Specialize index arithmetic for repeated layouts. Sequence length stays a runtime argument,
# but a new set of strides (for example a different padded length) may compile a new variant.
@triton.jit
def _rel_sink_flash_fwd_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Bias_ptr,
    Sinks_ptr,
    FirstKeys_ptr,
    Out_ptr,
    Lse_ptr,
    Far_ptr,
    FarLse_ptr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qq: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bq: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_sh: tl.constexpr,
    stride_fkb: tl.constexpr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_oq: tl.constexpr,
    num_heads: tl.constexpr,
    seq_len,
    rel_extent: tl.constexpr,
    sliding_window: tl.constexpr,
    scale,
    SPLIT: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_FIRST_KEYS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // num_heads
    h = bh - b * num_heads
    h_kv = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)
    q_mask = q_offs < seq_len
    offs_d = tl.arange(0, HEAD_DIM)

    q_base = Q_ptr + b.to(tl.int64) * stride_qb + h.to(tl.int64) * stride_qh
    k_base = K_ptr + b.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh
    v_base = V_ptr + b.to(tl.int64) * stride_vb + h_kv.to(tl.int64) * stride_vh
    b_base = Bias_ptr + b.to(tl.int64) * stride_bb + h.to(tl.int64) * stride_bh
    s_base = Sinks_ptr + b.to(tl.int64) * stride_sb + h.to(tl.int64) * stride_sh
    o_base = Out_ptr + b.to(tl.int64) * stride_ob + h.to(tl.int64) * stride_oh

    q = tl.load(
        q_base + q_offs[:, None].to(tl.int64) * stride_qq + offs_d[None, :],
        mask=q_mask[:, None],
        other=0.0,
    )

    if HAS_FIRST_KEYS:
        fk = tl.load(FirstKeys_ptr + b.to(tl.int64) * stride_fkb + q_offs, mask=q_mask, other=seq_len)
        min_fk = tl.min(fk, axis=0)
        kv_min = (min_fk // BLOCK_N) * BLOCK_N
    else:
        if HAS_WINDOW:
            fk = tl.maximum(0, q_offs - (sliding_window - 1))
            kv_min = (tl.maximum(0, q_start - (sliding_window - 1)) // BLOCK_N) * BLOCK_N
        else:
            fk = tl.zeros([BLOCK_M], dtype=tl.int32)
            kv_min = 0

    kv_max = tl.minimum(seq_len, q_start + BLOCK_M)

    m_i = tl.full([BLOCK_M], -float("inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if SPLIT:
        # Keys farther than the bias extent were reduced by FA3 on shifted causal rows.
        tail = seq_len - rel_extent
        r = q_offs - rel_extent
        valid_far = q_mask & (r >= 0)
        m_i = tl.load(FarLse_ptr + bh.to(tl.int64) * tail + r, valid_far, other=-float("inf")) * _RCP_LN2
        l_i = valid_far.to(tl.float32)
        base = ((b.to(tl.int64) * tail + r) * num_heads + h) * HEAD_DIM
        acc = tl.load(Far_ptr + base[:, None] + offs_d[None, :], valid_far[:, None], other=0).to(tl.float32)

    for kv_start in range(kv_min, kv_max, BLOCK_N):
        kv_offs = kv_start + tl.arange(0, BLOCK_N)
        kv_mask = kv_offs < seq_len
        k = tl.load(
            k_base + kv_offs[:, None].to(tl.int64) * stride_kn + offs_d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk_log2 = tl.dot(q, tl.trans(k)) * scale

        if (q_start + BLOCK_M - 1) >= kv_start and q_start < (kv_start + BLOCK_N - 1 + rel_extent):
            dist = q_offs[:, None] - kv_offs[None, :]
            in_rel = q_mask[:, None] & kv_mask[None, :] & (dist >= 0) & (dist < rel_extent)
            rb = tl.load(
                b_base + q_offs[:, None].to(tl.int64) * stride_bq + dist.to(tl.int64),
                mask=in_rel,
                other=0.0,
            ).to(tl.float32)
            qk_log2 = qk_log2 + rb

        valid = (
            q_mask[:, None]
            & kv_mask[None, :]
            & (kv_offs[None, :] <= q_offs[:, None])
            & (kv_offs[None, :] >= fk[:, None])
        )
        qk_log2 = tl.where(valid, qk_log2 * _RCP_LN2, -float("inf"))

        m_ij = tl.max(qk_log2, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_new > -float("inf"), tl.exp2(m_i - m_new), 0.0)
        p = tl.where(valid, tl.exp2(qk_log2 - m_new[:, None]), 0.0)

        v = tl.load(
            v_base + kv_offs[:, None].to(tl.int64) * stride_vn + offs_d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None]
        acc = tl.dot(p.to(v.dtype), v, acc)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_new

    has_keys = l_i > 0.0
    lse = tl.where(has_keys, (m_i + tl.log2(tl.where(has_keys, l_i, 1.0))) * _LN2, -float("inf"))
    tl.store(Lse_ptr + bh.to(tl.int64) * seq_len + q_offs, lse, mask=q_mask)

    sink = tl.load(s_base + q_offs.to(tl.int64), mask=q_mask, other=0.0).to(tl.float32)
    sink_share = tl.sigmoid(lse - sink)
    # Match the reference rounding point between attention and the learned sink.
    inv_l = tl.where(has_keys, 1.0 / tl.where(has_keys, l_i, 1.0), 0.0)
    unsunk = (acc * inv_l[:, None]).to(Out_ptr.dtype.element_ty).to(tl.float32)
    out = unsunk * sink_share[:, None]
    tl.store(
        o_base + q_offs[:, None].to(tl.int64) * stride_oq + offs_d[None, :],
        out.to(Out_ptr.dtype.element_ty),
        mask=q_mask[:, None],
    )


@triton.jit
def _rel_sink_flash_bwd_prep_kernel(
    Out_ptr,
    DOut_ptr,
    Lse_ptr,
    Sinks_ptr,
    Delta_ptr,
    LseEffLog2_ptr,
    DSinks_ptr,
    stride_ob: tl.constexpr,
    stride_oh: tl.constexpr,
    stride_oq: tl.constexpr,
    stride_dob: tl.constexpr,
    stride_doh: tl.constexpr,
    stride_doq: tl.constexpr,
    stride_sb: tl.constexpr,
    stride_sh: tl.constexpr,
    stride_dsb: tl.constexpr,
    stride_dsh: tl.constexpr,
    num_heads: tl.constexpr,
    seq_len,
    COMPUTE_DSINKS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // num_heads
    h = bh - b * num_heads

    q_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    q_mask = q_offs < seq_len
    offs_d = tl.arange(0, HEAD_DIM)

    o_base = Out_ptr + b.to(tl.int64) * stride_ob + h.to(tl.int64) * stride_oh
    do_base = DOut_ptr + b.to(tl.int64) * stride_dob + h.to(tl.int64) * stride_doh
    s_base = Sinks_ptr + b.to(tl.int64) * stride_sb + h.to(tl.int64) * stride_sh

    o = tl.load(
        o_base + q_offs[:, None].to(tl.int64) * stride_oq + offs_d[None, :], mask=q_mask[:, None], other=0.0
    ).to(tl.float32)
    do = tl.load(
        do_base + q_offs[:, None].to(tl.int64) * stride_doq + offs_d[None, :], mask=q_mask[:, None], other=0.0
    ).to(tl.float32)
    delta = tl.sum(o * do, axis=1)
    tl.store(Delta_ptr + bh.to(tl.int64) * seq_len + q_offs, delta, mask=q_mask)

    lse = tl.load(Lse_ptr + bh.to(tl.int64) * seq_len + q_offs, mask=q_mask, other=-float("inf"))
    sink = tl.load(s_base + q_offs, mask=q_mask, other=0.0).to(tl.float32)
    sink_share = tl.sigmoid(lse - sink)

    if COMPUTE_DSINKS:
        ds_base = DSinks_ptr + b.to(tl.int64) * stride_dsb + h.to(tl.int64) * stride_dsh
        d_sink = -(1.0 - sink_share) * delta
        tl.store(ds_base + q_offs, d_sink.to(DSinks_ptr.dtype.element_ty), mask=q_mask)

    m_ls = tl.maximum(lse, sink)
    lse_eff = m_ls + tl.log(tl.exp(lse - m_ls) + tl.exp(sink - m_ls))
    tl.store(LseEffLog2_ptr + bh.to(tl.int64) * seq_len + q_offs, lse_eff * _RCP_LN2, mask=q_mask)


@triton.jit
def _rel_sink_flash_bwd_dq_dbias_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Bias_ptr,
    FirstKeys_ptr,
    DOut_ptr,
    Delta_ptr,
    LseEffLog2_ptr,
    DQ_ptr,
    DBias_ptr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qq: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bq: tl.constexpr,
    stride_fkb: tl.constexpr,
    stride_dob: tl.constexpr,
    stride_doh: tl.constexpr,
    stride_doq: tl.constexpr,
    stride_dqb: tl.constexpr,
    stride_dqh: tl.constexpr,
    stride_dqq: tl.constexpr,
    stride_dbb: tl.constexpr,
    stride_dbh: tl.constexpr,
    stride_dbq: tl.constexpr,
    num_heads: tl.constexpr,
    seq_len,
    rel_extent: tl.constexpr,
    sliding_window: tl.constexpr,
    scale,
    GQA_GROUP: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_FIRST_KEYS: tl.constexpr,
    COMPUTE_DQ: tl.constexpr,
    COMPUTE_DBIAS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact dQ and atomic-free direct-store d_position_bias (each (q, k) maps uniquely to (q, q - k))."""
    pid_m = (tl.num_programs(0) - 1) - tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // num_heads
    h = bh - b * num_heads
    h_kv = h // GQA_GROUP

    q_start = pid_m * BLOCK_M
    q_offs = q_start + tl.arange(0, BLOCK_M)
    q_mask = q_offs < seq_len
    offs_d = tl.arange(0, HEAD_DIM)
    scale_log2 = scale * _RCP_LN2

    q_base = Q_ptr + b.to(tl.int64) * stride_qb + h.to(tl.int64) * stride_qh
    k_base = K_ptr + b.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh
    v_base = V_ptr + b.to(tl.int64) * stride_vb + h_kv.to(tl.int64) * stride_vh
    b_base = Bias_ptr + b.to(tl.int64) * stride_bb + h.to(tl.int64) * stride_bh
    do_base = DOut_ptr + b.to(tl.int64) * stride_dob + h.to(tl.int64) * stride_doh

    q = tl.load(q_base + q_offs[:, None].to(tl.int64) * stride_qq + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    do = tl.load(
        do_base + q_offs[:, None].to(tl.int64) * stride_doq + offs_d[None, :], mask=q_mask[:, None], other=0.0
    )
    delta = tl.load(Delta_ptr + bh.to(tl.int64) * seq_len + q_offs, mask=q_mask, other=0.0)
    lse_eff_log2 = tl.load(LseEffLog2_ptr + bh.to(tl.int64) * seq_len + q_offs, mask=q_mask, other=0.0)

    if HAS_FIRST_KEYS:
        fk = tl.load(FirstKeys_ptr + b.to(tl.int64) * stride_fkb + q_offs, mask=q_mask, other=seq_len)
        kv_min = (tl.min(fk, axis=0) // BLOCK_N) * BLOCK_N
    else:
        if HAS_WINDOW:
            fk = tl.maximum(0, q_offs - (sliding_window - 1))
            kv_min = (tl.maximum(0, q_start - (sliding_window - 1)) // BLOCK_N) * BLOCK_N
        else:
            fk = tl.zeros([BLOCK_M], dtype=tl.int32)
            kv_min = 0

    kv_max = tl.minimum(seq_len, q_start + BLOCK_M)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    if COMPUTE_DBIAS:
        db_base = DBias_ptr + b.to(tl.int64) * stride_dbb + h.to(tl.int64) * stride_dbh

    for kv_start in range(kv_min, kv_max, BLOCK_N):
        kv_offs = kv_start + tl.arange(0, BLOCK_N)
        kv_mask = kv_offs < seq_len
        k = tl.load(
            k_base + kv_offs[:, None].to(tl.int64) * stride_kn + offs_d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        qk_log2 = tl.dot(q, tl.trans(k)) * scale_log2

        has_rel_overlap = (q_start + BLOCK_M - 1) >= kv_start and q_start < (kv_start + BLOCK_N - 1 + rel_extent)
        if has_rel_overlap:
            dist = q_offs[:, None] - kv_offs[None, :]
            in_rel = q_mask[:, None] & kv_mask[None, :] & (dist >= 0) & (dist < rel_extent)
            rb = tl.load(
                b_base + q_offs[:, None].to(tl.int64) * stride_bq + dist.to(tl.int64),
                mask=in_rel,
                other=0.0,
            ).to(tl.float32)
            qk_log2 = qk_log2 + rb * _RCP_LN2

        valid = (
            q_mask[:, None]
            & kv_mask[None, :]
            & (kv_offs[None, :] <= q_offs[:, None])
            & (kv_offs[None, :] >= fk[:, None])
        )
        p_eff = tl.where(valid, tl.exp2(qk_log2 - lse_eff_log2[:, None]), 0.0)
        v = tl.load(
            v_base + kv_offs[:, None].to(tl.int64) * stride_vn + offs_d[None, :],
            mask=kv_mask[:, None],
            other=0.0,
        )
        dp = tl.dot(do, tl.trans(v))
        ds = tl.where(valid, p_eff * (dp - delta[:, None]), 0.0)

        if COMPUTE_DQ:
            dq = tl.dot(ds.to(k.dtype), k, dq)
        if COMPUTE_DBIAS and has_rel_overlap:
            dist_b = q_offs[:, None] - kv_offs[None, :]
            valid_bias = valid & (dist_b >= 0) & (dist_b < rel_extent)
            tl.store(
                db_base + q_offs[:, None].to(tl.int64) * stride_dbq + dist_b.to(tl.int64),
                ds.to(DBias_ptr.dtype.element_ty),
                mask=valid_bias,
            )

    if COMPUTE_DQ:
        dq_base = DQ_ptr + b.to(tl.int64) * stride_dqb + h.to(tl.int64) * stride_dqh
        tl.store(
            dq_base + q_offs[:, None].to(tl.int64) * stride_dqq + offs_d[None, :],
            (dq * scale).to(DQ_ptr.dtype.element_ty),
            mask=q_mask[:, None],
        )


@triton.jit
def _rel_sink_flash_bwd_dkv_kernel(
    Q_ptr,
    K_ptr,
    V_ptr,
    Bias_ptr,
    FirstKeys_ptr,
    DOut_ptr,
    Delta_ptr,
    LseEffLog2_ptr,
    DK_ptr,
    DV_ptr,
    stride_qb: tl.constexpr,
    stride_qh: tl.constexpr,
    stride_qq: tl.constexpr,
    stride_kb: tl.constexpr,
    stride_kh: tl.constexpr,
    stride_kn: tl.constexpr,
    stride_vb: tl.constexpr,
    stride_vh: tl.constexpr,
    stride_vn: tl.constexpr,
    stride_bb: tl.constexpr,
    stride_bh: tl.constexpr,
    stride_bq: tl.constexpr,
    stride_fkb: tl.constexpr,
    stride_dob: tl.constexpr,
    stride_doh: tl.constexpr,
    stride_doq: tl.constexpr,
    stride_dkb: tl.constexpr,
    stride_dkh: tl.constexpr,
    stride_dkn: tl.constexpr,
    stride_dvb: tl.constexpr,
    stride_dvh: tl.constexpr,
    stride_dvn: tl.constexpr,
    num_heads: tl.constexpr,
    seq_len,
    rel_extent: tl.constexpr,
    sliding_window: tl.constexpr,
    scale,
    GQA_GROUP: tl.constexpr,
    HAS_WINDOW: tl.constexpr,
    HAS_FIRST_KEYS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Exact atomic-free dK and dV parallelized across every query head (reduced across GQA heads on output)."""
    pid_n = tl.program_id(0)
    bh = tl.program_id(1)
    b = bh // num_heads
    h = bh - b * num_heads
    h_kv = h // GQA_GROUP

    kv_start = pid_n * BLOCK_N
    kv_offs = kv_start + tl.arange(0, BLOCK_N)
    kv_mask = kv_offs < seq_len
    offs_d = tl.arange(0, HEAD_DIM)
    scale_log2 = scale * _RCP_LN2

    k_base = K_ptr + b.to(tl.int64) * stride_kb + h_kv.to(tl.int64) * stride_kh
    v_base = V_ptr + b.to(tl.int64) * stride_vb + h_kv.to(tl.int64) * stride_vh
    k = tl.load(
        k_base + kv_offs[:, None].to(tl.int64) * stride_kn + offs_d[None, :],
        mask=kv_mask[:, None],
        other=0.0,
    )
    v = tl.load(
        v_base + kv_offs[:, None].to(tl.int64) * stride_vn + offs_d[None, :],
        mask=kv_mask[:, None],
        other=0.0,
    )

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    q_lo = (kv_start // BLOCK_M) * BLOCK_M
    q_hi = tl.minimum(seq_len, kv_start + BLOCK_N - 1 + sliding_window) if HAS_WINDOW else seq_len

    q_base = Q_ptr + b.to(tl.int64) * stride_qb + h.to(tl.int64) * stride_qh
    b_base = Bias_ptr + b.to(tl.int64) * stride_bb + h.to(tl.int64) * stride_bh
    do_base = DOut_ptr + b.to(tl.int64) * stride_dob + h.to(tl.int64) * stride_doh

    for q_start in range(q_lo, q_hi, BLOCK_M):
        q_offs = q_start + tl.arange(0, BLOCK_M)
        q_mask = q_offs < seq_len

        if HAS_FIRST_KEYS:
            fk = tl.load(FirstKeys_ptr + b.to(tl.int64) * stride_fkb + q_offs, mask=q_mask, other=seq_len)
            skip_block = tl.min(fk, axis=0) >= (kv_start + BLOCK_N)
        else:
            fk = tl.maximum(0, q_offs - (sliding_window - 1)) if HAS_WINDOW else tl.zeros([BLOCK_M], dtype=tl.int32)
            skip_block = False

        if not skip_block:
            q = tl.load(
                q_base + q_offs[:, None].to(tl.int64) * stride_qq + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            do = tl.load(
                do_base + q_offs[:, None].to(tl.int64) * stride_doq + offs_d[None, :],
                mask=q_mask[:, None],
                other=0.0,
            )
            delta = tl.load(Delta_ptr + bh.to(tl.int64) * seq_len + q_offs, mask=q_mask, other=0.0)
            lse_eff_log2 = tl.load(LseEffLog2_ptr + bh.to(tl.int64) * seq_len + q_offs, mask=q_mask, other=0.0)

            qk_log2 = tl.dot(q, tl.trans(k)) * scale_log2
            if (q_start + BLOCK_M - 1) >= kv_start and q_start < (kv_start + BLOCK_N - 1 + rel_extent):
                dist = q_offs[:, None] - kv_offs[None, :]
                in_rel = q_mask[:, None] & kv_mask[None, :] & (dist >= 0) & (dist < rel_extent)
                rb = tl.load(
                    b_base + q_offs[:, None].to(tl.int64) * stride_bq + dist.to(tl.int64),
                    mask=in_rel,
                    other=0.0,
                ).to(tl.float32)
                qk_log2 = qk_log2 + rb * _RCP_LN2

            valid = (
                q_mask[:, None]
                & kv_mask[None, :]
                & (kv_offs[None, :] <= q_offs[:, None])
                & (kv_offs[None, :] >= fk[:, None])
            )
            p_eff = tl.where(valid, tl.exp2(qk_log2 - lse_eff_log2[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = tl.where(valid, p_eff * (dp - delta[:, None]), 0.0)

            dv = tl.dot(tl.trans(p_eff.to(do.dtype)), do, dv)
            dk = tl.dot(tl.trans(ds.to(q.dtype)), q, dk)

    dk_base = DK_ptr + b.to(tl.int64) * stride_dkb + h.to(tl.int64) * stride_dkh
    dv_base = DV_ptr + b.to(tl.int64) * stride_dvb + h.to(tl.int64) * stride_dvh
    tl.store(
        dk_base + kv_offs[:, None].to(tl.int64) * stride_dkn + offs_d[None, :],
        (dk * scale).to(DK_ptr.dtype.element_ty),
        mask=kv_mask[:, None],
    )
    tl.store(
        dv_base + kv_offs[:, None].to(tl.int64) * stride_dvn + offs_d[None, :],
        dv.to(DV_ptr.dtype.element_ty),
        mask=kv_mask[:, None],
    )


def _unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _alloc_matching_layout(ref: torch.Tensor) -> torch.Tensor:
    """Allocate a `[B, H, N, D]` tensor whose storage layout matches `ref` (`[B, N, H, D]` transposed or contiguous)."""
    batch, heads, seq_len, dim = ref.shape
    if ref.stride(2) > ref.stride(1) and ref.stride(-1) == 1:
        return torch.empty((batch, seq_len, heads, dim), device=ref.device, dtype=ref.dtype).transpose(1, 2)
    return torch.empty_like(ref)


class _FusedRelativeSinkFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        position_bias: torch.Tensor,
        sinks: torch.Tensor,
        first_keys: torch.Tensor | None,
        scaling: float,
        sliding_window: int | None,
        slot: dict | None,
    ) -> torch.Tensor:
        batch, num_heads, seq_len, head_dim = query.shape
        num_kv_heads = key.shape[1]
        rel_extent = position_bias.shape[-1]

        # Accept `[B, N, H, D].transpose(1, 2)` directly without copying (stride(-1) == 1 is already coalesced).
        q = _unit_last_stride(query)
        k = _unit_last_stride(key)
        v = _unit_last_stride(value)
        bias = _unit_last_stride(position_bias)
        s = sinks.squeeze(-1).contiguous()
        has_fk = first_keys is not None
        fk = (
            first_keys.to(torch.int32).contiguous()
            if has_fk
            else torch.empty((1, 1), device=q.device, dtype=torch.int32)
        )

        ctx.split = (
            _FA3_ENABLED
            and seq_len >= 8192
            and sliding_window is None
            and not has_fk
            and head_dim == 128
            and not torch.cuda.is_current_stream_capturing()
            and 0 < rel_extent < seq_len
            and q.dtype == torch.bfloat16
            and torch.cuda.get_device_capability(q.device)[0] == 9
        )
        if ctx.split:
            sliding_window = rel_extent
        replay = slot.pop("forward", None) if slot is not None else None
        if replay is not None:
            out, lse = replay
        else:
            # Store output in `[B, N, H, D]` contiguous layout (viewed as `[B, H, N, D]`), so the caller's
            # `out.transpose(1, 2).reshape(B, N, -1).contiguous()` is a zero-copy view.
            out = torch.empty((batch, seq_len, num_heads, head_dim), device=q.device, dtype=q.dtype).transpose(1, 2)
            lse = torch.empty((batch, num_heads, seq_len), device=q.device, dtype=torch.float32)

            far = far_lse = None
            if ctx.split:
                # The shifted diagonal is exactly the first key outside the learned band.
                far, far_lse = flash_attn_func(
                    q[:, :, rel_extent:].transpose(1, 2),
                    k[:, :, :-rel_extent].transpose(1, 2),
                    v[:, :, :-rel_extent].transpose(1, 2),
                    causal=True,
                    softmax_scale=float(scaling),
                    return_attn_probs=True,
                )
                far, far_lse = far.contiguous(), far_lse.contiguous()
            large_smem = _has_large_smem(q.device)
            block_m, block_n = (128, 128) if (large_smem and seq_len >= 512) else (64, 64)
            fwd_warps = 8 if block_m == 128 else 4
            _rel_sink_flash_fwd_kernel[(triton.cdiv(seq_len, block_m), batch * num_heads)](
                q,
                k,
                v,
                bias,
                s,
                fk,
                out,
                lse,
                far,
                far_lse,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                bias.stride(0),
                bias.stride(1),
                bias.stride(2),
                s.stride(0),
                s.stride(1),
                fk.stride(0),
                out.stride(0),
                out.stride(1),
                out.stride(2),
                num_heads,
                seq_len,
                rel_extent,
                sliding_window if sliding_window is not None else 0,
                float(scaling),
                SPLIT=ctx.split,
                GQA_GROUP=num_heads // num_kv_heads,
                HAS_WINDOW=sliding_window is not None,
                HAS_FIRST_KEYS=has_fk,
                HEAD_DIM=head_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=fwd_warps,
                num_stages=2,
            )
            if slot is not None:
                slot["forward"] = (out.detach(), lse)
        compact, projection = getattr(bias, "_inkling_basis", (bias, None))
        ctx.save_for_backward(q, k, v, compact, s, fk, out, lse, projection)
        ctx.has_fk = has_fk
        ctx.scaling = float(scaling)
        ctx.sliding_window = sliding_window
        ctx.sinks_shape = sinks.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out: torch.Tensor):
        q, k, v, bias, s, fk, out, lse, projection = ctx.saved_tensors
        if projection is not None:
            bias = bias @ projection
        batch, num_heads, seq_len, head_dim = q.shape
        num_kv_heads = k.shape[1]
        rel_extent = bias.shape[-1]
        do = _unit_last_stride(grad_out)

        delta = torch.empty((batch, num_heads, seq_len), device=q.device, dtype=torch.float32)
        lse_eff_log2 = torch.empty((batch, num_heads, seq_len), device=q.device, dtype=torch.float32)
        need_dsinks = ctx.needs_input_grad[4]
        d_sinks = torch.empty_like(s) if need_dsinks else torch.empty((1, 1, 1), device=q.device, dtype=s.dtype)
        _rel_sink_flash_bwd_prep_kernel[(triton.cdiv(seq_len, 64), batch * num_heads)](
            out,
            do,
            lse,
            s,
            delta,
            lse_eff_log2,
            d_sinks,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            s.stride(0),
            s.stride(1),
            d_sinks.stride(0),
            d_sinks.stride(1),
            num_heads,
            seq_len,
            COMPUTE_DSINKS=need_dsinks,
            HEAD_DIM=head_dim,
            BLOCK_M=64,
            num_warps=4,
        )

        need_dq = ctx.needs_input_grad[0]
        need_dk = ctx.needs_input_grad[1]
        need_dv = ctx.needs_input_grad[2]
        need_dbias = ctx.needs_input_grad[3]

        large_smem = _has_large_smem(q.device)
        block_m, block_n = (64, 64) if large_smem else (32, 32)
        # Long full attention has more KV tiles to amortize per-CTA overhead.
        wide = large_smem and (ctx.sliding_window is not None or seq_len < 4096 or head_dim != 128)
        bwd_warps = 8 if wide else 4
        bwd_dq_stages = 3 if wide else 2
        gqa = num_heads // num_kv_heads
        has_window = ctx.sliding_window is not None
        win = ctx.sliding_window if has_window else 0

        dq = _alloc_matching_layout(q) if need_dq else None
        if need_dbias:
            if not ctx.has_fk and (ctx.sliding_window is None or ctx.sliding_window >= rel_extent):
                dbias = torch.empty_like(bias)
                prefix = min(seq_len, rel_extent - 1)
                if prefix > 0:
                    dbias[:, :, :prefix, :].zero_()
            else:
                dbias = torch.zeros_like(bias)
        else:
            dbias = None
        if need_dq or need_dbias:
            dq_buf = dq if need_dq else torch.empty((1, 1, 1, 1), device=q.device, dtype=q.dtype)
            db_buf = dbias if need_dbias else torch.empty((1, 1, 1, 1), device=q.device, dtype=bias.dtype)
            _rel_sink_flash_bwd_dq_dbias_kernel[(triton.cdiv(seq_len, block_m), batch * num_heads)](
                q,
                k,
                v,
                bias,
                fk,
                do,
                delta,
                lse_eff_log2,
                dq_buf,
                db_buf,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                bias.stride(0),
                bias.stride(1),
                bias.stride(2),
                fk.stride(0),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                dq_buf.stride(0),
                dq_buf.stride(1),
                dq_buf.stride(2),
                db_buf.stride(0),
                db_buf.stride(1),
                db_buf.stride(2),
                num_heads,
                seq_len,
                rel_extent,
                win,
                ctx.scaling,
                GQA_GROUP=gqa,
                HAS_WINDOW=has_window,
                HAS_FIRST_KEYS=ctx.has_fk,
                COMPUTE_DQ=need_dq,
                COMPUTE_DBIAS=need_dbias,
                HEAD_DIM=head_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=bwd_warps,
                num_stages=bwd_dq_stages,
            )

        dk = dv = None
        if need_dk or need_dv:
            if gqa == 1:
                dk_part = _alloc_matching_layout(k)
                dv_part = _alloc_matching_layout(v)
                dk_view, dv_view = dk_part, dv_part
            else:
                dk_part = torch.empty(
                    (batch, seq_len, num_kv_heads, gqa, head_dim), device=k.device, dtype=torch.float32
                )
                dv_part = torch.empty(
                    (batch, seq_len, num_kv_heads, gqa, head_dim), device=v.device, dtype=torch.float32
                )
                dk_view = dk_part.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
                dv_view = dv_part.view(batch, seq_len, num_heads, head_dim).transpose(1, 2)
            _rel_sink_flash_bwd_dkv_kernel[(triton.cdiv(seq_len, block_n), batch * num_heads)](
                q,
                k,
                v,
                bias,
                fk,
                do,
                delta,
                lse_eff_log2,
                dk_view,
                dv_view,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                bias.stride(0),
                bias.stride(1),
                bias.stride(2),
                fk.stride(0),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                dk_view.stride(0),
                dk_view.stride(1),
                dk_view.stride(2),
                dv_view.stride(0),
                dv_view.stride(1),
                dv_view.stride(2),
                num_heads,
                seq_len,
                rel_extent,
                win,
                ctx.scaling,
                GQA_GROUP=gqa,
                HAS_WINDOW=has_window,
                HAS_FIRST_KEYS=ctx.has_fk,
                HEAD_DIM=head_dim,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                num_warps=bwd_warps,
                num_stages=2,
            )
            if gqa == 1:
                dk, dv = dk_part, dv_part
            else:
                dk = dk_part.sum(dim=3).to(k.dtype).transpose(1, 2)
                dv = dv_part.sum(dim=3).to(v.dtype).transpose(1, 2)

        if ctx.split and (need_dq or need_dk or need_dv):
            fq = q[:, :, rel_extent:].transpose(1, 2)
            fk = k[:, :, :-rel_extent].transpose(1, 2)
            fv = v[:, :, :-rel_extent].transpose(1, 2)
            gq, gk, gv = [torch.empty_like(x, memory_format=torch.contiguous_format) for x in (fq, fk, fv)]
            # The global output and partition give each remote key its full-softmax gradient.
            _flash_attn_backward(
                do[:, :, rel_extent:].transpose(1, 2),
                fq,
                fk,
                fv,
                out[:, :, rel_extent:].transpose(1, 2),
                torch.logaddexp(lse[:, :, rel_extent:], s[:, :, rel_extent:].float()).contiguous(),
                dq=gq,
                dk=gk,
                dv=gv,
                softmax_scale=ctx.scaling,
                is_causal=True,
            )
            if need_dq:
                dq[:, :, rel_extent:].add_(gq.transpose(1, 2))
            if need_dk:
                dk[:, :, :-rel_extent].add_(gk.transpose(1, 2))
            if need_dv:
                dv[:, :, :-rel_extent].add_(gv.transpose(1, 2))
        return (
            dq,
            dk if need_dk else None,
            dv if need_dv else None,
            dbias,
            d_sinks.view(ctx.sinks_shape) if need_dsinks else None,
            None,
            None,
            None,
            None,
        )


def supports_fused_relative_sink_flash(
    query: torch.Tensor,
    key: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> bool:
    """Whether the custom Triton Relative-Sink FlashAttention kernel serves this call."""
    return (
        inkling2_kernels_enabled()
        and query.is_cuda
        and attention_mask is None
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] in (64, 128)
        and query.shape[1] % key.shape[1] == 0
    )


def fused_relative_sink_flash_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first_keys: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
    slot: dict | None = None,
) -> torch.Tensor:
    """Fused causal/sliding/packed FlashAttention with compact relative bias and sinks (`[B, H, N, D]`)."""
    return _FusedRelativeSinkFlashAttention.apply(
        query, key, value, position_bias, sinks, first_keys, scaling, sliding_window, slot
    )

# SPDX-License-Identifier: MIT
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
# Adapted from the GLA output stage in flash-linear-attention (fla/ops/gla/chunk.py).
# See the MIT license in the repository root.

import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def exp2(x):
    return tl.math.exp2(x.to(tl.float32))


@gluon.jit
def chunk_gla_fwd_kernel_o_gluon(
    q,
    v,
    g,
    h,
    o,
    A,
    scale,
    T,
    H: gl.constexpr,
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    BT: gl.constexpr,
    BLOCK_T: gl.constexpr,
    BK: gl.constexpr,
    BV: gl.constexpr,
    USE_EXP2: gl.constexpr,
    TRANSPOSE_STATE: gl.constexpr,
    BUFFERED: gl.constexpr,
    LOAD_CACHE: gl.constexpr,
    STORE_CACHE: gl.constexpr,
    SOURCE_BARRIER: gl.constexpr = False,
):
    # One CTA processes a contiguous range of complete chunks for one head.
    gl.static_assert(USE_EXP2, "pipelined path: USE_EXP2=True only")
    gl.static_assert(not TRANSPOSE_STATE, "pipelined path: TRANSPOSE_STATE=False only")
    gl.static_assert(K == 128, "pipelined path: K=128 only (i_k=0,1)")
    gl.static_assert(BT == 64, "pipelined path: BT=64 only")
    gl.static_assert(BK == 64, "pipelined path: BK=64 only")
    gl.static_assert(BV == 128, "pipelined path: BV=128 only")

    dtype = q.type.element_ty

    # Stage Q, h and V in LDS. Load g and A directly into registers.
    blocked_lhs: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=((0, 1), (0, 2), (0, 4), (32, 0)),
        lane_bases=((0, 8), (0, 16), (0, 32), (4, 0), (8, 0), (16, 0)),
        warp_bases=((1, 0), (2, 0)),
        block_bases=[],
        shape=[64, 64],
    )
    shared_lhs: gl.constexpr = gl.PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [4, 0],
            [8, 0],
            [16, 0],
            [1, 0],
            [2, 0],
            [32, 0],
        ],
        cga_layout=[],
        shape=[64, 64],
    )

    bufs_q1 = gl.allocate_shared_memory(dtype, shape=[BUFFERED, BT, BK], layout=shared_lhs)
    bufs_q2 = gl.allocate_shared_memory(dtype, shape=[BUFFERED, BT, BK], layout=shared_lhs)

    blocked_rhs: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=((0, 1), (0, 2), (0, 4), (8, 0), (4, 0)),
        lane_bases=((0, 8), (0, 16), (0, 32), (0, 64), (16, 0), (32, 0)),
        warp_bases=((1, 0), (2, 0)),
        block_bases=[],
        shape=[64, 128],
    )
    shared_rhs: gl.constexpr = gl.PaddedSharedLayout(
        interval_padding_pairs=[[512, 16]],
        offset_bases=[
            [0, 1],
            [0, 2],
            [0, 4],
            [0, 8],
            [0, 16],
            [0, 32],
            [0, 64],
            [16, 0],
            [32, 0],
            [1, 0],
            [2, 0],
            [8, 0],
            [4, 0],
        ],
        cga_layout=[],
        shape=[64, 128],
    )
    bufs_h1 = gl.allocate_shared_memory(dtype, shape=[BUFFERED, BT, BV], layout=shared_rhs)
    bufs_h2 = gl.allocate_shared_memory(dtype, shape=[BUFFERED, BT, BV], layout=shared_rhs)
    bufs_v = gl.allocate_shared_memory(dtype, shape=[BUFFERED, BT, BV], layout=shared_rhs)

    mfma_layout: gl.constexpr = gl.amd.AMDMFMALayout(
        version=4,
        instr_shape=[16, 16, 32],
        transposed=True,
        warps_per_cta=[4, 1],
    )
    mfma_layout_a: gl.constexpr = gl.DotOperandLayout(
        operand_index=0, parent=mfma_layout, k_width=8
    )
    mfma_layout_b: gl.constexpr = gl.DotOperandLayout(
        operand_index=1, parent=mfma_layout, k_width=8
    )
    blocked_o: gl.constexpr = gl.DistributedLinearLayout(
        reg_bases=((0, 1), (0, 2), (0, 4), (4, 0), (8, 0)),
        lane_bases=((0, 8), (0, 16), (0, 32), (0, 64), (1, 0), (2, 0)),
        warp_bases=((16, 0), (32, 0)),
        block_bases=[],
        shape=[64, 128],
    )

    # CTA coordinates and base offsets in elements.
    i_t_outer = gl.program_id(0)
    i_bh = gl.program_id(1)
    i_v = gl.program_id(2)

    i_b, i_hv = i_bh // HV, i_bh % HV
    i_h = i_hv // (HV // H)

    NT: gl.constexpr = T // BT
    NT_PER_BLOCK: gl.constexpr = BLOCK_T // BT

    base_q = (i_b * T * H + i_h) * K
    base_g = (i_b * T * HV + i_hv) * K
    base_v = (i_b * T * HV + i_hv) * V
    base_o = (i_b * T * HV + i_hv) * V
    base_A_off = (i_b * T * HV + i_hv) * BT
    base_h_init = (i_b * NT * HV + i_t_outer * NT_PER_BLOCK * HV + i_hv) * K * V

    # Tile offsets shared across all chunks of the CTA.
    range_q_bt = gl.arange(0, BT, layout=gl.SliceLayout(1, blocked_lhs))
    range_q_bk = gl.arange(0, BK, layout=gl.SliceLayout(0, blocked_lhs))
    base_offs_q = range_q_bt[:, None] * (H * K) + range_q_bk[None, :]

    range_g_bt = gl.arange(0, BT, layout=gl.SliceLayout(1, mfma_layout_a))
    range_g_bk = gl.arange(0, BK, layout=gl.SliceLayout(0, mfma_layout_a))
    base_offs_g = range_g_bt[:, None] * (HV * K) + range_g_bk[None, :]

    range_h_bk = gl.arange(0, BK, layout=gl.SliceLayout(1, blocked_rhs))
    range_h_bv = gl.arange(0, BV, layout=gl.SliceLayout(0, blocked_rhs))
    base_offs_h = range_h_bk[:, None] * V + (i_v * BV) + range_h_bv[None, :]

    range_v_bt = gl.arange(0, BT, layout=gl.SliceLayout(1, blocked_rhs))
    range_v_bv = gl.arange(0, BV, layout=gl.SliceLayout(0, blocked_rhs))
    base_offs_v_arr = range_v_bt[:, None] * (HV * V) + (i_v * BV) + range_v_bv[None, :]

    range_a_bt0 = gl.arange(0, BT, layout=gl.SliceLayout(1, mfma_layout_a))
    range_a_bt1 = gl.arange(0, BT, layout=gl.SliceLayout(0, mfma_layout_a))
    base_offs_a = range_a_bt0[:, None] * (HV * BT) + range_a_bt1[None, :]

    range_o_bt = gl.arange(0, BT, layout=gl.SliceLayout(1, blocked_o))
    range_o_bv = gl.arange(0, BV, layout=gl.SliceLayout(0, blocked_o))
    base_offs_o = range_o_bt[:, None] * (HV * V) + (i_v * BV) + range_o_bv[None, :]

    range_ms_m = gl.arange(0, BT, layout=gl.SliceLayout(1, mfma_layout_a))
    range_ms_n = gl.arange(0, BT, layout=gl.SliceLayout(0, mfma_layout_a))
    m_s = range_ms_m[:, None] >= range_ms_n[None, :]

    # Prologue. Prefetch the first chunk.
    i_t0 = i_t_outer * NT_PER_BLOCK

    offs_q1_0 = i_t0 * BT * H * K + base_offs_q
    offs_q2_0 = offs_q1_0 + BK
    offs_h1_0 = base_offs_h
    offs_h2_0 = offs_h1_0 + BK * V
    offs_a_0 = i_t0 * BT * HV * BT + base_offs_a
    offs_v_0 = i_t0 * BT * HV * V + base_offs_v_arr

    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        bufs_q1.index(0), q, base_q + offs_q1_0, cache_modifier=LOAD_CACHE
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        bufs_q2.index(0), q, base_q + offs_q2_0, cache_modifier=LOAD_CACHE
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        bufs_h1.index(0), h, base_h_init + offs_h1_0, cache_modifier=LOAD_CACHE
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        bufs_h2.index(0), h, base_h_init + offs_h2_0, cache_modifier=LOAD_CACHE
    )
    gl.amd.cdna4.async_copy.commit_group()
    gl.amd.cdna4.async_copy.buffer_load_to_shared(
        bufs_v.index(0), v, base_v + offs_v_0, cache_modifier=LOAD_CACHE
    )
    gl.amd.cdna4.async_copy.commit_group()

    offs_g1_0 = i_t0 * BT * HV * K + base_offs_g
    offs_g2_0 = offs_g1_0 + BK
    g_curr1 = gl.amd.cdna4.buffer_load(g, base_g + offs_g1_0, cache=LOAD_CACHE)
    g_curr2 = gl.amd.cdna4.buffer_load(g, base_g + offs_g2_0, cache=LOAD_CACHE)
    a_curr = gl.amd.cdna4.buffer_load(A, base_A_off + offs_a_0, cache=LOAD_CACHE)

    buf_idx = 0

    # Pipeline. While computing this chunk, prefetch the next one.
    for i_t_local in range(NT_PER_BLOCK - 1):
        gl.amd.cdna4.async_copy.wait_group(0)

        async_idx = (buf_idx + 1) % BUFFERED
        i_t_next_local = i_t_local + 1
        i_t_next = i_t_outer * NT_PER_BLOCK + i_t_next_local
        base_h_next = base_h_init + i_t_next_local * HV * K * V

        offs_q1_n = i_t_next * BT * H * K + base_offs_q
        offs_q2_n = offs_q1_n + BK
        offs_h1_n = base_offs_h
        offs_h2_n = offs_h1_n + BK * V
        offs_a_n = i_t_next * BT * HV * BT + base_offs_a
        offs_v_n = i_t_next * BT * HV * V + base_offs_v_arr

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            bufs_q1.index(async_idx), q, base_q + offs_q1_n, cache_modifier=LOAD_CACHE
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            bufs_q2.index(async_idx), q, base_q + offs_q2_n, cache_modifier=LOAD_CACHE
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            bufs_h1.index(async_idx), h, base_h_next + offs_h1_n, cache_modifier=LOAD_CACHE
        )
        gl.amd.cdna4.async_copy.commit_group()

        gl.amd.cdna4.async_copy.wait_group(3)

        # Accumulate the first 64 columns of the gated query against h.
        b_q1 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_q1.index(buf_idx), mfma_layout_a)
        b_qg1 = (b_q1 * exp2(g_curr1)).to(dtype)
        b_h1 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_h1.index(buf_idx), mfma_layout_b)
        b_o = gl.zeros([BT, BV], dtype=gl.float32, layout=mfma_layout)
        b_o = gl.amd.cdna4.mfma(b_qg1, b_h1, b_o)

        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            bufs_h2.index(async_idx), h, base_h_next + offs_h2_n, cache_modifier=LOAD_CACHE
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.buffer_load_to_shared(
            bufs_v.index(async_idx), v, base_v + offs_v_n, cache_modifier=LOAD_CACHE
        )
        gl.amd.cdna4.async_copy.commit_group()
        gl.amd.cdna4.async_copy.wait_group(2)

        # Accumulate the remaining 64 columns.
        b_q2 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_q2.index(buf_idx), mfma_layout_a)
        b_qg2 = (b_q2 * exp2(g_curr2)).to(dtype)
        b_h2 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_h2.index(buf_idx), mfma_layout_b)
        b_o = gl.amd.cdna4.mfma(b_qg2, b_h2, b_o)

        # The wideIR region starts here, after the second MFMA group.
        if SOURCE_BARRIER:
            gl.amd.hint.sched_barrier()
        b_o = b_o * scale

        offs_g1_n = i_t_next * BT * HV * K + base_offs_g
        offs_g2_n = offs_g1_n + BK

        # Load the next g and A while the current A and V are still live.
        g_next1 = gl.amd.cdna4.buffer_load(g, base_g + offs_g1_n, cache=LOAD_CACHE)
        g_next2 = gl.amd.cdna4.buffer_load(g, base_g + offs_g2_n, cache=LOAD_CACHE)
        a_next = gl.amd.cdna4.buffer_load(A, base_A_off + offs_a_n, cache=LOAD_CACHE)

        b_A_masked = gl.where(m_s, a_curr, 0.0).to(dtype)
        b_v = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_v.index(buf_idx), mfma_layout_b)

        # The wideIR region ends just before this third MFMA group.
        if SOURCE_BARRIER:
            gl.amd.hint.sched_barrier()
        b_o = gl.amd.cdna4.mfma(b_A_masked, b_v, b_o)

        b_o_bf16 = b_o.to(dtype)
        i_t_curr = i_t_outer * NT_PER_BLOCK + i_t_local
        offs_o_curr = i_t_curr * BT * HV * V + base_offs_o
        b_o = gl.convert_layout(b_o_bf16, blocked_o)
        gl.amd.cdna4.buffer_store(b_o, ptr=o, offsets=base_o + offs_o_curr, cache=STORE_CACHE)

        g_curr1 = g_next1
        g_curr2 = g_next2
        a_curr = a_next
        buf_idx = async_idx

    # Epilogue. The final chunk has no successor. For H=32 this is the only chunk.
    i_t_last_local = NT_PER_BLOCK - 1
    i_t_last = i_t_outer * NT_PER_BLOCK + i_t_last_local

    gl.amd.cdna4.async_copy.wait_group(0)

    # Accumulate the first 64 columns of the gated query against h.
    b_q1 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_q1.index(buf_idx), mfma_layout_a)
    b_qg1 = (b_q1 * exp2(g_curr1)).to(dtype)
    b_h1 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_h1.index(buf_idx), mfma_layout_b)
    b_o = gl.zeros([BT, BV], dtype=gl.float32, layout=mfma_layout)
    b_o = gl.amd.cdna4.mfma(b_qg1, b_h1, b_o)

    # Accumulate the remaining 64 columns.
    b_q2 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_q2.index(buf_idx), mfma_layout_a)
    b_qg2 = (b_q2 * exp2(g_curr2)).to(dtype)
    b_h2 = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_h2.index(buf_idx), mfma_layout_b)
    b_o = gl.amd.cdna4.mfma(b_qg2, b_h2, b_o)

    # The wideIR region starts here, after the second MFMA group.
    if SOURCE_BARRIER:
        gl.amd.hint.sched_barrier()
    b_o = b_o * scale

    b_A_masked = gl.where(m_s, a_curr, 0.0).to(dtype)
    b_v = gl.amd.cdna4.async_copy.load_shared_relaxed(bufs_v.index(buf_idx), mfma_layout_b)

    # The wideIR region ends just before this third MFMA group.
    if SOURCE_BARRIER:
        gl.amd.hint.sched_barrier()
    b_o = gl.amd.cdna4.mfma(b_A_masked, b_v, b_o)

    b_o_bf16 = b_o.to(dtype)
    offs_o_last = i_t_last * BT * HV * V + base_offs_o
    b_o = gl.convert_layout(b_o_bf16, blocked_o)
    gl.amd.cdna4.buffer_store(b_o, ptr=o, offsets=base_o + offs_o_last, cache=STORE_CACHE)

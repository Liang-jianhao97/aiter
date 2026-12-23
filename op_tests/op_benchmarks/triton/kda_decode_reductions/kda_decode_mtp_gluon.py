# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KDA decode with input-side MTP, Gluon backend (gfx950 / CDNA4).

Entry point: ``fused_conv_recurrent_kda_mtp_gluon``. It takes the same keyword
arguments as ``fused_conv_recurrent_kda_mtp`` in ``kda_decode_recurrent_torch.py``
(the numerical reference) and ``fused_conv_recurrent_kda_mtp_triton`` (the Triton
baseline).

Shape class: ``H = HV = 64``, ``K = 64``, ``V = 128``; MTP 0 and 1..15; batch
1..256; short prefill, checkpoint slots, cold start and padding rows. MTP 0 decode
is expressed as ``num_spec = 1`` with one fresh token per row.

The kernel and its device helpers live in ``kda_decode_mtp_gluon_kernels.py``; this
module chooses the layouts and code-generation switches for a call and launches it.
"""

import functools

import torch

from kda_decode_mtp_gluon_kernels import _kda_mtp_gluon_kernel

# ---------------------------------------------------------------------------
# Launch configuration. Every flag is passed to the kernel as a constexpr. The values
# below are the shipped ones; they are named constants so that a variant can be built
# by editing one line.
# ---------------------------------------------------------------------------
_BASE_WARPS = 2  # warps per workgroup before the grid-size widening of _num_warps
_LANES_K = 8  # lanes along K per warp in the compute layout (8 fp32 per lane)
_WARPS_K = 1  # warps along K in the compute layout (the rest split V)
_USE_BUFFER_OPS = True  # buffer_load / buffer_store instead of 64-bit pointers
_FAST_MATH = True  # exp2 / rsqrt^2 sigmoid instead of exp and an IEEE divide
_AUTO_WIDEN = True  # widen the workgroup when the grid cannot cover the device
_FACTORED_REPLAY = True  # decay-factored state for runs of fresh steps
_LOOP_UNROLL = 3  # unroll factor of the replay / short-prefill token loops
_HOIST_OUT_GATE = True  # load the output gate ahead of the state update
_COMMIT_VIA_LDS = True  # stage the commit reshape through LDS
_V_SPLIT = True  # carry the ordinary-branch state as two V halves

# Largest LDS staging buffer the commit reshape may allocate, in bytes. This is a
# hardware bound: CDNA4 has 160 KB of LDS per CU, and at 218 VGPR (2 waves / SIMD)
# four 2-warp workgroups are resident, so staging stops being free at 160 / 4 =
# 40 KB. 32 KB is the power of two below that and inside the 64 KB per-workgroup
# allocation limit. Above it the kernel uses the register permutation instead.
_LDS_STAGE_BYTES = 32768

# (vec, per_phase, max_phase) of the SwizzledSharedLayout of the staging buffer.
# (1, 1, 1) is the unswizzled identity; swizzled variants lower to the same
# 16 + 16 b128 LDS operations and only change bank-conflict behaviour.
_STAGE_SWIZZLE = (1, 1, 1)

# Resident workgroups per CU from which the commit-store reshape pays. It adds
# instructions to the critical path, so with the machine mostly empty (latency,
# not throughput, is the limit) it is a loss. The decision compares the request
# count with the CU count and nothing else, so that pinning ``num_warps`` in a test
# does not change which program is compiled.
_STORE_RESHAPE_WG_PER_CU = 3

# Largest ``num_spec`` the unrolled fold is emitted for; above it the kernel takes
# the runtime-trip-count fallback. A compile-size bound, not a tunable.
_FOLD_MAX_SPEC = 15

# Largest ``FMAX`` for which the fold's two layout conversions are staged through
# LDS (``_fold_land``). This is a correctness bound: with ``FMAX = 16`` (num_spec
# 8..15) and the non-factored decay (``|lower_bound| > 80``) the unrolled draft loop
# faults on the current toolchain (a GPU memory fault at num_spec = 15). The fault
# sits in the ``[K] -> KSU`` round trip inside the unrolled loop and is not avoided
# by re-spelling the staging. The gate is deliberately wider than that one program,
# because the failure is a miscompile whose boundary source-level reasoning cannot
# bound.
_FOLD_LDS_MAX = 8


@functools.cache
def _dummy(device: torch.device) -> torch.Tensor:
    """Placeholder pointer for optional tensors the kernel does not read."""
    return torch.empty(1, device=device, dtype=torch.float32)


@functools.cache
def _cu_count(device: torch.device) -> int:
    return int(torch.cuda.get_device_properties(device).multi_processor_count)


def _weight_strides(w: torch.Tensor, transposed: bool) -> tuple[int, int]:
    """(channel stride, tap stride) of a conv weight in either layout."""
    if transposed:
        return w.stride(1), w.stride(0)
    return w.stride(0), w.stride(1)


def _num_warps(n_workgroups: int, device: torch.device) -> int:
    """Widen the workgroup when the grid cannot cover the device.

    The grid is ``(HV, N)``, so a small request count leaves most CUs idle (N * HV =
    64 on a 256-CU part uses a quarter of the machine), and the kernel is a long
    serial dependency chain. Doubling ``num_warps`` splits the ``[V, K]`` tile over
    twice as many lanes, which adds waves and shortens each wave's chain. It stops
    paying once there is one wave per CU, or at 8 warps.
    """
    nw = _BASE_WARPS
    if not _AUTO_WIDEN:
        return nw
    cu = _cu_count(device)
    while nw < 8 and n_workgroups * nw < cu:
        nw *= 2
    return nw


def _state_tile(K: int, V: int, nw: int) -> tuple[int, ...]:
    """Blocking of the ``[V, K]`` state tile for the compute (reduction) layout.

    Returns ``(nw, tv, tk, wv, wk, sv, sk, dk, dv)``: lanes per warp along V / K,
    warps along V / K, elements per lane along V / K, and the per-lane element
    counts of the dense 1-D ``[K]`` / ``[V]`` layouts. ``nw`` is returned because
    it shrinks when the tile is too small to give every warp work.
    """
    wk = _WARPS_K
    tk = min(_LANES_K, K, 64)
    while tk > 1 and tk * wk > K:
        tk //= 2
    while wk > 1 and tk * wk > K:
        wk //= 2
    tv = 64 // tk
    wv = max(1, nw // wk)
    while wv > 1 and tv * wv > V:
        wv //= 2
    nw = wv * wk
    sk = max(1, K // (tk * wk))
    sv = max(1, V // (tv * wv))
    dk = max(1, K // (64 * nw))
    dv = max(1, V // (64 * nw))
    return nw, tv, tk, wv, wk, sv, sk, dk, dv


def _commit_tile(K: int, V: int, nw: int) -> tuple[int, int, int, int] | None:
    """Blocking of the commit store of the ``[V, K]`` state tile.

    The compute blocking and the commit store pull in opposite directions: the
    reduction wants a long per-lane K run, the store wants consecutive lanes to be
    contiguous. The store blocking is four fp32 per lane along K (one
    ``buffer_store_dwordx4``, consecutive lanes contiguous), the rest of the
    wavefront walking V, and the warps split along V.

    Returns ``(sv2, sk2, tv2, tk2)``, or None when the shape does not divide, in
    which case the caller keeps the compute blocking.
    """
    sk2 = 4
    if K % sk2 or K < sk2:
        return None
    tk2 = K // sk2
    if tk2 > 64 or 64 % tk2:
        return None
    tv2 = 64 // tk2
    if V % (tv2 * nw):
        return None
    return V // (tv2 * nw), sk2, tv2, tk2


def _pow2_ceil(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def fused_conv_recurrent_kda_mtp_gluon(
    x_q: torch.Tensor,
    x_k: torch.Tensor,
    x_v: torch.Tensor,
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    bias_q: torch.Tensor | None,
    bias_k: torch.Tensor | None,
    bias_v: torch.Tensor | None,
    cs_q: torch.Tensor,
    cs_k: torch.Tensor,
    cs_v: torch.Tensor,
    g: torch.Tensor,
    onorm_g: torch.Tensor | None,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor | None,
    recurrent_state: torch.Tensor,
    conv_spec_cache_qk: torch.Tensor,
    conv_spec_cache_v: torch.Tensor,
    kg_cache: torch.Tensor,
    v_cache: torch.Tensor,
    beta_cache: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_spec: int,
    num_accepted_tokens: torch.Tensor,
    short_prefill_mask: torch.Tensor | None = None,
    num_pad_tokens: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    lower_bound: float | None = None,
    pad_slot_id: int = -1,
    use_beta_sigmoid_in_kernel: bool = False,
    onorm_weight: torch.Tensor | None = None,
    onorm_eps: float = 1e-5,
    transpose_state_layout: bool = True,
    out: torch.Tensor | None = None,
    tile_barrier: torch.Tensor | None = None,
    transposed_weight: bool = False,
    use_pdl: bool = True,
    ckpt_positions: torch.Tensor | None = None,
    ckpt_slots: torch.Tensor | None = None,
    cu_ckpt_num: torch.Tensor | None = None,
    work_metadata: object | None = None,
    **_ignored,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""
    KDA decode with input-side MTP: causal depthwise conv, SiLU, L2 norm, gate and
    the delta-rule recurrence for ``N`` requests, updating the state and the draft
    pools in place.

    Notation: ``N`` requests, ``P`` pool pages, ``T`` token capacity, ``H`` / ``HV``
    q-k / value heads (``HV % H == 0``), ``K`` / ``V`` key / value dims (powers of
    two), ``S = num_spec`` draft capacity, ``L >= 3`` conv history length.

    Args:
        x_q, x_k (torch.Tensor):
            raw projections of shape `[1, T, H, K]`, bf16.
        x_v (torch.Tensor):
            raw value projection of shape `[1, T, HV, V]`, bf16.
        w_q, w_k, w_v (torch.Tensor):
            fp32 conv weights of shape `[HV*K, 4]` (`[HV*V, 4]` for `w_v`), oldest
            tap first, or `[4, HV*K]` with `transposed_weight=True`.
        bias_q, bias_k, bias_v (torch.Tensor, optional):
            fp32 conv biases of shape `[HV*K]` / `[HV*V]`; all three or none.
        cs_q, cs_k, cs_v (torch.Tensor):
            committed raw conv history of shape `[P, HV*K, L]` (`[P, HV*V, L]` for
            `cs_v`), bf16, `stride(1) == 1`. Updated in place.
        g (torch.Tensor):
            pre-activation gate of shape `[1, T, HV, K]`, bf16.
        onorm_g (torch.Tensor, optional):
            raw output-gate logits of shape `[1, T, HV, V]`, bf16. `None` skips the
            output RMSNorm and gate.
        beta (torch.Tensor):
            pre-sigmoid beta of shape `[1, T, HV]`, bf16, `stride(-1) == 1`.
        A_log (torch.Tensor):
            fp32 `[HV]`, log-scale of the gate.
        dt_bias (torch.Tensor, optional):
            fp32 `[HV*K]`, added to the gate pre-activation.
        recurrent_state (torch.Tensor):
            committed state of shape `[P, HV, V, K]`, fp32. Updated in place.
        conv_spec_cache_qk, conv_spec_cache_v (torch.Tensor):
            draft pools of raw q/k (`[P, S, 2, HV*K]`) and raw v (`[P, S, HV*V]`),
            bf16. Updated in place.
        kg_cache, v_cache, beta_cache (torch.Tensor):
            draft pools of normalised k and log-decay (`[P, S, 2, HV*K]`, fp16),
            conv+SiLU v (`[P, S, HV*V]`, bf16) and sigmoid-ed beta (`[P, S, HV]`,
            fp16). Updated in place.
        ssm_state_indices (torch.Tensor):
            pool page of each request, shape `[N]`; rows equal to `pad_slot_id` are
            skipped.
        cu_seqlens (torch.Tensor):
            packed request boundaries of shape `[N+1]`.
        num_spec (int):
            draft capacity `S > 0` (MTP depth), not counting the bonus token.
        num_accepted_tokens (torch.Tensor):
            accepted drafts per ordinary row, shape `[N]`, range `[0, S]`.
        short_prefill_mask, num_pad_tokens, has_initial_state (torch.Tensor, optional):
            `[N]` flags marking short-prefill rows, their trailing padding and
            whether they start from the stored state; all three or none.
        lower_bound (float):
            required; log-decay is `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`.
        pad_slot_id (int):
            page value that marks a padding request. Default: `-1`.
        use_beta_sigmoid_in_kernel (bool):
            accepted for signature parity; beta is always sigmoid-ed in fp32.
        onorm_weight (torch.Tensor, optional):
            `[V]` RMSNorm weight shared by all heads; `None` means unit weight.
        onorm_eps (float):
            RMSNorm epsilon. Default: `1e-5`.
        transpose_state_layout (bool):
            accepted for signature parity; the state layout is always `[P, HV, V, K]`.
        out (torch.Tensor, optional):
            output of shape `[1, T, HV, V]`; allocated when `None`.
        tile_barrier, use_pdl, work_metadata:
            accepted for signature parity and ignored.
        transposed_weight (bool):
            conv weights are `[4, channels]` instead of `[channels, 4]`.
        ckpt_positions, ckpt_slots, cu_ckpt_num (torch.Tensor, optional):
            checkpoint requests of short-prefill rows: token positions, destination
            pages and per-row offsets.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: `(out, recurrent_state)`.
    """
    del tile_barrier, use_pdl, work_metadata, transpose_state_layout
    del use_beta_sigmoid_in_kernel
    if lower_bound is None:
        raise ValueError("lower_bound is required")

    H = x_q.shape[-2]
    K = x_q.shape[-1]
    HV = x_v.shape[-2]
    V = x_v.shape[-1]
    N = ssm_state_indices.shape[0]
    if HV % H != 0:
        raise ValueError(f"HV {HV} must be a multiple of H {H}")
    if out is None:
        out = torch.zeros_like(x_v)

    one = _dummy(x_q.device)
    has_short = short_prefill_mask is not None
    has_ckpt = ckpt_positions is not None
    has_bias = bias_q is not None
    has_dt = dt_bias is not None
    has_onorm = onorm_g is not None
    has_w = onorm_weight is not None

    nw, tv, tk, wv, wk, sv, sk, dk, dv = _state_tile(
        K, V, _num_warps(N * HV, x_q.device)
    )

    # Buffer ops need the dense [V] / [K] layouts to fill a 64-lane wave
    # (threadsPerWarp = 64), so they are disabled below that. One program on this
    # toolchain (V = 32, K = 128, a short-prefill row with |lower_bound| > 80 and no
    # padding) emits a buffer access whose 64-bit base has lost its low 32 bits,
    # which is a hard GPU fault. The gate is wider than that program because the
    # failure is a miscompile whose boundary cannot be bounded from the source.
    # The shipped shape (K = 64, V = 128) is inside the gate.
    buffer_ok = V >= 64 and K >= 64

    # A shared-memory allocation must have power-of-two dimensions, so the staging
    # of the per-token [K] vectors is only expressible when K is one. Off it, the
    # kernel keeps three separate ``convert_layout`` calls.
    prep_lds = (K & (K - 1)) == 0
    # One staging buffer serves ``_fresh_prep_lds`` (three [K] vectors) and
    # ``_fold_land`` ([K] + [V]); its extent is rounded up to a power of two.
    stage_pitch = _pow2_ceil(max(K, V))
    stage_size = max(4 * K, 2 * stage_pitch)

    # Commit-store reshape (see ``_commit_tile`` / ``_st_state``), enabled once the
    # grid holds enough workgroups per CU.
    store_tile = _commit_tile(K, V, nw)
    saturated = N * HV >= _STORE_RESHAPE_WG_PER_CU * _cu_count(x_q.device)
    reshape = store_tile is not None and saturated
    sv2, sk2, tv2, tk2 = store_tile if store_tile is not None else (1, 1, 1, 64)

    # V split: needs even V and an even per-lane V count in both layouts, because
    # ``_vhalves`` is ``reshape([V / 2, 2]) + gl.split``.
    vsplit = _V_SPLIT and V % 2 == 0 and sv % 2 == 0 and (not reshape or sv2 % 2 == 0)
    ns = 2 if vsplit else 1
    # LDS staging of the commit reshape; a property of the shapes only.
    lds_commit = reshape and _COMMIT_VIA_LDS and V * K * 4 <= _LDS_STAGE_BYTES
    # The short-prefill branch commits the whole [V, K] tile, but the staging
    # buffers are [V / NS, K] once the ordinary branch is split, so it falls back to
    # the register permutation there.
    lds_short = lds_commit and ns == 1
    lsv, lsk = (V // ns, K) if lds_commit else (1, 1)
    swv, swp, swm = _STAGE_SWIZZLE if lds_commit else (1, 1, 1)

    # |log_decay| = |lower_bound * sigmoid(.)| <= |lower_bound|, so the factored
    # state can run ``resc`` steps before 1 / D could leave the fp32 range.
    lb = abs(float(lower_bound))
    resc = (1 << 30) if lb == 0.0 else max(1, int(80.0 / lb))
    # exp(+|log_decay|) <= exp(|lower_bound|) must itself stay in the fp32 range,
    # otherwise even a rescale on every step cannot save the factored form; fall
    # back to the plain recurrence when that cannot be guaranteed.
    factor = lb <= 80.0 and _FACTORED_REPLAY
    # An ordinary row runs at most ``accepted + fresh <= 2 * num_spec + 1`` steps and
    # a short row at most T; the rescale code is only emitted when that can reach
    # ``resc``.
    spec = int(num_spec)
    ord_resc = factor and (spec + 1) > resc
    short_resc = factor and has_short and x_q.shape[1] > resc
    # ``fmax`` is the unrolled fresh-token count of the fold. It is rounded up to a
    # power of two to bound the number of specialisations (num_spec 1 / 3 / 7 ->
    # 2 / 4 / 8); every draft is guarded by ``j < fresh``, so rounding up is safe.
    # Above ``_FOLD_MAX_SPEC`` the runtime-loop fallback runs (as it would for the
    # out-of-contract ``num_spec = 0``).
    fmax = _pow2_ceil(spec + 1) if 1 <= spec <= _FOLD_MAX_SPEC else 0
    fold_lds = fmax != 0 and fmax <= _FOLD_LDS_MAX

    wq_ch, wq_tap = _weight_strides(w_q, transposed_weight)
    wk_ch, wk_tap = _weight_strides(w_k, transposed_weight)
    wv_ch, wv_tap = _weight_strides(w_v, transposed_weight)

    _kda_mtp_gluon_kernel[(HV, N)](
        x_q,
        x_k,
        x_v,
        w_q,
        w_k,
        w_v,
        bias_q if has_bias else one,
        bias_k if has_bias else one,
        bias_v if has_bias else one,
        cs_q,
        cs_k,
        cs_v,
        g,
        onorm_g if has_onorm else one,
        beta,
        A_log,
        dt_bias if has_dt else one,
        recurrent_state,
        conv_spec_cache_qk,
        conv_spec_cache_v,
        kg_cache,
        v_cache,
        beta_cache,
        ssm_state_indices,
        cu_seqlens,
        num_accepted_tokens,
        short_prefill_mask if has_short else one,
        num_pad_tokens if has_short else one,
        has_initial_state if has_short else one,
        ckpt_positions if has_ckpt else one,
        ckpt_slots if has_ckpt else one,
        cu_ckpt_num if has_ckpt else one,
        out,
        onorm_weight if has_w else one,
        float(lower_bound),
        float(onorm_eps),
        K**-0.5,
        spec,
        int(pad_slot_id),
        resc,
        recurrent_state.stride(0),
        recurrent_state.stride(1),
        recurrent_state.stride(2),
        cs_q.stride(0),
        cs_q.stride(2),
        cs_k.stride(0),
        cs_k.stride(2),
        cs_v.stride(0),
        cs_v.stride(2),
        x_q.stride(1),
        x_k.stride(1),
        x_v.stride(1),
        g.stride(1),
        beta.stride(1),
        onorm_g.stride(1) if has_onorm else 1,
        out.stride(1),
        wq_ch,
        wq_tap,
        wk_ch,
        wk_tap,
        wv_ch,
        wv_tap,
        HV=HV,
        K=K,
        V=V,
        GQ=HV // H,
        NW=nw,
        SV=sv,
        SK=sk,
        TV=tv,
        TK=tk,
        WV=wv,
        WK=wk,
        DK=dk,
        DV=dv,
        SV2=sv2,
        SK2=sk2,
        TV2=tv2,
        TK2=tk2,
        RESHAPE=int(reshape),
        LDSX=int(lds_commit),
        LDSS=int(lds_short),
        LSV=lsv,
        LSK=lsk,
        SWV=swv,
        SWP=swp,
        SWM=swm,
        VSPLIT=int(vsplit),
        HAS_BIAS=has_bias,
        HAS_DT=has_dt,
        HAS_ONORM=has_onorm,
        HAS_W=has_w,
        HAS_SHORT=has_short,
        HAS_CKPT=has_ckpt,
        BUF=int(_USE_BUFFER_OPS and buffer_ok),
        FASTSIG=int(_FAST_MATH),
        ORD_RESC=int(ord_resc),
        SHORT_RESC=int(short_resc),
        UNROLL=_LOOP_UNROLL,
        FACTOR=int(factor),
        HOIST=int(_HOIST_OUT_GATE),
        FMAX=fmax,
        PREPLDS=int(prep_lds),
        PLSZ=stage_size,
        PLM=stage_pitch,
        FOLDLDS=int(fold_lds),
        num_warps=nw,
    )
    return out, recurrent_state

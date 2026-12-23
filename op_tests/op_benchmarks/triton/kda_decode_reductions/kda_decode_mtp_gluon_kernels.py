# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""Gluon (gfx950 / CDNA4) kernel for KDA decode with input-side MTP.

One kernel serves ordinary decode rows (accepted-draft replay, bonus token and up
to ``num_spec`` draft tokens) and short-prefill rows (whole-prompt recurrence with
optional checkpoint commits). The launcher is ``kda_decode_mtp_gluon.py``.

Design:

* Grid ``(HV, N)``. A program owns the fp32 ``[V, K]`` state of one (request,
  head); the tile stays in registers through replay, the bonus token and the
  drafts, so the committed state crosses HBM once in and once out.
* All global traffic uses ``buffer_load`` / ``buffer_store`` with every runtime
  row / token / slot term folded into the scalar base, so each int32 offset tensor
  spans one page or one token. (Gluon does not run Triton's buffer-ops conversion,
  and ``gl.load(base + offs)`` would cost a 64-bit address per element.)
* Per-token feature math (conv, SiLU, Q/K L2 norm, gate, beta) runs in a dense 1-D
  layout, one element per lane; only the vectors the state update needs (key,
  exp(decay), query * scale, value) are converted into the state layout.
* Fold formulation: only the bonus token updates the committed state. Draft tokens
  read their outputs from that single state through a backward query fold (see the
  fold path in ``_kda_mtp_gluon_kernel``), so the serial state chain is
  ``accepted + 1`` steps instead of ``accepted + fresh``. The recurrent state, the
  conv history and the draft pools are written exactly as the recurrent formulation
  writes them; only draft ``out`` values differ, by <= 2.4e-4 against the 2e-2
  tolerance.
* Replay steps carry the state in the decay-factored form ``S~ = S diag(1 / D)`` so
  each step is a rank-1 accumulation. A rescale every ``80 / |lower_bound|`` steps
  keeps ``1 / D`` finite; the code is not emitted when the call cannot reach that
  many steps.
* The output RMSNorm is fused, and ``onorm_g`` is loaded ahead of the state update
  so its latency overlaps it. Sigmoids use ``1 / u = rsqrt(u)**2`` and ``exp2``.
* The commit reshape of the state tile is staged through a 32 KB LDS buffer
  (16 ``ds_write_b128`` + 16 ``ds_read_b128``) instead of ``ds_bpermute``, and the
  tile can be split into two V halves to cut register pressure and overlap the
  second half's load with the first half's reduction.
"""

import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _ld(base, offs, BUF: gl.constexpr):
    """Load ``base[offs]`` (scalar base pointer + int32 offset tensor)."""
    if BUF:
        return gl.amd.cdna3.buffer_load(ptr=base, offsets=offs.to(gl.int32))
    else:
        return gl.load(base + offs)


@gluon.jit
def _st(base, offs, val, BUF: gl.constexpr):
    """Store ``val`` to ``base[offs]`` (scalar base pointer + int32 offsets)."""
    if BUF:
        gl.amd.cdna3.buffer_store(stored_value=val, ptr=base, offsets=offs.to(gl.int32))
    else:
        gl.store(base + offs, val)


@gluon.jit
def _st_state(
    base,
    offs,
    val,
    state_v,
    state_stage,
    V: gl.constexpr,
    K: gl.constexpr,
    SV2: gl.constexpr,
    SK2: gl.constexpr,
    TV2: gl.constexpr,
    TK2: gl.constexpr,
    NW: gl.constexpr,
    NS: gl.constexpr,
    RESHAPE: gl.constexpr,
    LDSX: gl.constexpr,
    BUF: gl.constexpr,
):
    """Commit a ``[V / NS, K]`` fp32 state tile to HBM.

    With ``RESHAPE`` the tile is re-blocked into ``SL2`` before it is stored. The
    compute layout keeps ``SK = 8`` contiguous fp32 per lane, so one
    ``buffer_store_dwordx4`` covers only half of every 32-byte run; ``SK2 = 4``
    makes consecutive lanes contiguous. ``SL2`` keeps ``warpsPerCTA = [NW, 1]``,
    the same V split as the compute layout, so the exchange is intra-warp. A
    different warp split would turn it into a cross-warp exchange.

    With ``LDSX`` the re-blocking goes through a shared-memory buffer
    (16 ``ds_write_b128`` + 16 ``ds_read_b128``) instead of ``convert_layout``,
    which lowers to ``ds_bpermute_b32`` + ``v_cndmask_b32``. It is pure data
    movement: same values, same addresses. The buffer is warp-private (both
    layouts split V across warps identically), so reusing it for repeated commits
    needs no fence beyond the barrier the membar pass inserts.

    ``NS`` is the number of V slices the tile is split into. Slice ``i`` holds the
    global rows ``NS * r + i``; the caller folds ``i`` into the scalar ``base``.
    """
    if RESHAPE:
        SL2: gl.constexpr = gl.BlockedLayout(
            [SV2 // NS, SK2], [TV2, TK2], [NW, 1], [1, 0]
        )
        rows = NS * gl.arange(0, V // NS, gl.SliceLayout(1, SL2))
        cols = gl.arange(0, K, gl.SliceLayout(0, SL2))
        offs2 = rows[:, None] * state_v + cols[None, :]
        if LDSX:
            state_stage.store(val)
            _st(base, offs2, state_stage.load(SL2), BUF)
        else:
            _st(base, offs2, gl.convert_layout(val, SL2), BUF)
    else:
        _st(base, offs, val, BUF)


@gluon.jit
def _expf(x, FAST: gl.constexpr):
    """``exp(x)``; with ``FAST``, ``exp2(x * log2(e))`` (v_mul + v_exp_f32)."""
    if FAST:
        return gl.exp2(x * 1.4426950408889634)
    return gl.exp(x)


@gluon.jit
def _sigmoid(x, FAST: gl.constexpr):
    """``1 / (1 + exp(-x))``.

    With ``FAST``, ``u = 1 + exp2(-x * log2(e)) >= 1`` and ``1 / u = rsqrt(u)**2``:
    ``v_rsq_f32`` + ``v_mul_f32`` instead of the IEEE-rounded divide sequence. The
    relative error is ~2.4e-7, five orders of magnitude inside the 2e-2 tolerance.
    """
    if FAST:
        r = gl.rsqrt(1.0 + gl.exp2(x * -1.4426950408889634))
        return r * r
    return 1.0 / (1.0 + gl.exp(-x))


@gluon.jit
def _unfactor(state, d_cum, KS: gl.constexpr, FACTOR: gl.constexpr):
    """Fold the cumulative decay back into a decay-factored state ``S~ = S / D``."""
    if FACTOR:
        return state * gl.convert_layout(d_cum, KS)[None, :]
    else:
        return state


@gluon.jit
def _step_plain(state, key, value, edecay, beta):
    """One delta-rule step on an unfactored state.

    Replay reads log-decays from ``kg_cache``, which is caller-owned memory and may
    hold any float on a cold cache. The factored form needs ``1 / D``, which
    overflows for a stored log-decay as small as -40, whereas this form just
    evaluates ``exp(-40) = 0``. Only freshly computed decays are bounded
    (``|lower_bound * sigmoid(.)| <= |lower_bound|``), so only the fresh loop may
    use the factored form.

    ``(state * edecay) * key`` is evaluated as ``state * (edecay * key)`` so that no
    full ``[V, K]`` temporary stays live across the reduction.
    """
    coeff = gl.sum(state * (edecay * key)[None, :], axis=1)
    return state * edecay[None, :] + ((value - coeff) * beta)[:, None] * key[None, :]


@gluon.jit
def _fresh_step(
    state,
    d_cum,
    d_inv,
    kn,
    qn,
    decay,
    yv_s,
    bet,
    KS: gl.constexpr,
    FACTOR: gl.constexpr,
    FASTSIG: gl.constexpr,
):
    """One fresh token's state update and output read on the whole ``[V, K]`` tile.

    ``FACTOR`` selects the decay-factored form: the state is carried as
    ``S~ = S / D`` so every step is a rank-1 accumulation (three passes over the
    tile). It needs ``exp(+|log_decay|)`` to stay inside the fp32 range, which the
    launcher guarantees; otherwise the plain four-pass recurrence runs.
    """
    if FACTOR:
        d_cum = d_cum * _expf(decay, FASTSIG)
        d_inv = d_inv * _expf(-decay, FASTSIG)
        a_s = gl.convert_layout(d_cum * kn, KS)
        b_s = gl.convert_layout(kn * d_inv, KS)
        c_s = gl.convert_layout(d_cum * qn, KS)
        coeff = gl.sum(state * a_s[None, :], axis=1)
        state = state + ((yv_s - coeff) * bet)[:, None] * b_s[None, :]
        raw = gl.sum(state * c_s[None, :], axis=1)
    else:
        kn_s = gl.convert_layout(kn, KS)
        ed_s = gl.convert_layout(_expf(decay, FASTSIG), KS)
        qs_s = gl.convert_layout(qn, KS)
        state = _step_plain(state, kn_s, yv_s, ed_s, bet)
        raw = gl.sum(state * qs_s[None, :], axis=1)
    return state, d_cum, d_inv, raw


@gluon.jit
def _vhalves(x, VH: gl.constexpr, VSH: gl.constexpr):
    """Split a dense ``[V]`` vector (layout ``VS``) into two ``[V / 2]`` halves.

    Gluon has no 1-D slice, so the split is ``reshape([V / 2, 2])`` followed by
    ``gl.split``, which separates the even and the odd elements: half A holds the
    global rows ``2 * i`` and half B the rows ``2 * i + 1``. This is the pairing the
    layouts want: ``VS`` gives a lane eight consecutive elements, ``VSH`` gives the
    same lane the four even (or odd) ones, so both ``convert_layout`` calls are
    trivial. A contiguous split would need an LDS round trip and a barrier.
    """
    a, b = gl.split(gl.reshape(x, [VH, 2]))
    return gl.convert_layout(a, VSH), gl.convert_layout(b, VSH)


@gluon.jit
def _vjoin(a, b, V: gl.constexpr, VS: gl.constexpr):
    """Inverse of ``_vhalves``: interleave two ``[V / 2]`` halves into ``[V]``."""
    return gl.convert_layout(gl.reshape(gl.join(a, b), [V]), VS)


@gluon.jit
def _fresh_prep(
    d_cum,
    d_inv,
    kn,
    qn,
    decay,
    KS: gl.constexpr,
    FACTOR: gl.constexpr,
    FASTSIG: gl.constexpr,
):
    """The ``[K]``-shaped part of a fresh step, shared by both halves of a V-split tile.

    Returns ``(d_cum, d_inv, a, b, c, d)`` where ``a`` is the vector the coefficient
    is reduced against, ``b`` the rank-1 update key, ``c`` the output query and ``d``
    the per-step decay (unused when ``FACTOR``).
    """
    if FACTOR:
        d_cum = d_cum * _expf(decay, FASTSIG)
        d_inv = d_inv * _expf(-decay, FASTSIG)
        a_s = gl.convert_layout(d_cum * kn, KS)
        b_s = gl.convert_layout(kn * d_inv, KS)
        c_s = gl.convert_layout(d_cum * qn, KS)
        d_s = a_s
    else:
        kn_s = gl.convert_layout(kn, KS)
        d_s = gl.convert_layout(_expf(decay, FASTSIG), KS)
        a_s = d_s * kn_s
        b_s = kn_s
        c_s = gl.convert_layout(qn, KS)
    return d_cum, d_inv, a_s, b_s, c_s, d_s


@gluon.jit
def _fresh_prep_lds(
    feat_stage,
    kn,
    qn,
    decay,
    KSU: gl.constexpr,
    K: gl.constexpr,
    FASTSIG: gl.constexpr,
):
    """``_fresh_prep`` for ``FACTOR == 0`` with one LDS round trip instead of three.

    ``convert_layout`` of a dense ``[K]`` vector lowers to a shared-memory store and
    a re-blocked load, and the membar pass fences each conversion on its own. Staging
    the three vectors through one buffer needs the same ``ds_*`` traffic but only two
    barriers instead of six.

    This is not a cross-warp exchange: every warp already holds all ``K`` elements
    (the dense layout's CTA tile is larger than ``K``), so each warp reads back what
    it wrote and never waits on another warp's arithmetic. The floating-point
    operations are the same as ``_fresh_prep``.
    """
    feat_stage.slice(0 * K, K, 0).store(kn)
    feat_stage.slice(1 * K, K, 0).store(_expf(decay, FASTSIG))
    feat_stage.slice(2 * K, K, 0).store(qn)
    gl.barrier()
    kn_s = feat_stage.slice(0 * K, K, 0).load(KSU)
    d_s = feat_stage.slice(1 * K, K, 0).load(KSU)
    c_s = feat_stage.slice(2 * K, K, 0).load(KSU)
    return d_s * kn_s, kn_s, c_s, d_s


@gluon.jit
def _fold_land(
    feat_stage,
    q,
    e,
    KSU: gl.constexpr,
    VS: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    PLM: gl.constexpr,
):
    """Move a draft's two fold outputs into their layouts through one LDS buffer.

    The fold ends with ``convert_layout(q, KSU)`` and ``convert_layout(e, VS)``.
    Each is a shared-memory round trip fenced on its own (three barriers per draft
    for the pair); both values are ready at the same point, so one buffer and one
    fence carry both (two barriers). Neither conversion is a cross-warp exchange:
    ``[K]`` is held in full by every warp and ``VD`` / ``VS`` give every warp the
    same half of ``V``. No floating-point operation is involved.

    ``e`` sits at offset 0 and ``q`` at ``PLM``, a power of two >= max(K, V): a
    shared slice offset has to be tile-aligned, and a packed ``[0, V) + [V, V + K)``
    layout would not be aligned for the second slice.
    """
    feat_stage.slice(0, V, 0).store(e)
    feat_stage.slice(PLM, K, 0).store(q)
    gl.barrier()
    return feat_stage.slice(PLM, K, 0).load(KSU), feat_stage.slice(0, V, 0).load(VS)


@gluon.jit
def _fresh_half(state, a_s, b_s, c_s, d_s, yv_s, bet, FACTOR: gl.constexpr):
    """One fresh token's update and output read for one V half of the state tile.

    ``coeff[v]`` and ``raw[v]`` reduce over K only, so the two halves are independent
    and the arithmetic equals ``_fresh_step`` / ``_step_plain`` term by term.
    """
    coeff = gl.sum(state * a_s[None, :], axis=1)
    if FACTOR:
        state = state + ((yv_s - coeff) * bet)[:, None] * b_s[None, :]
    else:
        state = state * d_s[None, :] + ((yv_s - coeff) * bet)[:, None] * b_s[None, :]
    return state, gl.sum(state * c_s[None, :], axis=1)


@gluon.jit
def _step_half(state, ak, key, value, edecay, beta):
    """``_step_plain`` for one V half; ``ak = edecay * key`` is formed by the caller."""
    coeff = gl.sum(state * ak[None, :], axis=1)
    return state * edecay[None, :] + ((value - coeff) * beta)[:, None] * key[None, :]


@gluon.jit
def _rescale(
    state,
    d_cum,
    d_inv,
    cnt,
    resc,
    K: gl.constexpr,
    KD: gl.constexpr,
    KS: gl.constexpr,
):
    """Fold ``D`` back into the state every ``resc`` steps so ``1 / D`` stays finite."""
    cnt = cnt + 1
    if cnt == resc:
        cnt = 0
        state = state * gl.convert_layout(d_cum, KS)[None, :]
        d_cum = gl.full([K], 1.0, gl.float32, KD)
        d_inv = d_cum
    return state, d_cum, d_inv, cnt


@gluon.jit
def _load_out_gate(
    og_ptr,
    tok,
    og_tok,
    head,
    offs_v,
    V: gl.constexpr,
    VS: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    HOIST: gl.constexpr,
    BUF: gl.constexpr,
):
    """Issue the output-gate load early (``HOIST``) so it overlaps the state update."""
    gate = gl.zeros([V], gl.float32, VS)
    if HOIST and HAS_ONORM:
        gate = _ld(og_ptr + tok * og_tok + head * V, offs_v, BUF).to(gl.float32)
    return gate


@gluon.jit
def _emit(
    raw,
    out_ptr,
    og_ptr,
    onorm_w,
    tok,
    head,
    offs_v,
    out_tok,
    og_tok,
    eps,
    gate_pre,
    V: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    HAS_W: gl.constexpr,
    BUF: gl.constexpr,
    FASTSIG: gl.constexpr,
    HOIST: gl.constexpr,
):
    """Write one token's output: round to the output dtype, then RMSNorm and gate."""
    obase = out_ptr + tok * out_tok + head * V
    rounded = raw.to(out_ptr.dtype.element_ty)
    if HAS_ONORM:
        y = rounded.to(gl.float32)
        ss = gl.sum(y * y, axis=0)
        y = y * gl.rsqrt(ss / V + eps)
        if HAS_W:
            y = y * onorm_w
        if HOIST:
            gate = gate_pre
        else:
            gate = _ld(og_ptr + tok * og_tok + head * V, offs_v, BUF).to(gl.float32)
        _st(
            obase,
            offs_v,
            (y * _sigmoid(gate, FASTSIG)).to(out_ptr.dtype.element_ty),
            BUF,
        )
    else:
        _st(obase, offs_v, rounded, BUF)


@gluon.jit
def _feat(
    tok,
    xq_ptr,
    xk_ptr,
    xv_ptr,
    g_ptr,
    beta_ptr,
    xq_tok,
    xk_tok,
    xv_tok,
    g_tok,
    beta_tok,
    in_cd,
    vcd,
    kcd,
    head,
    wq0,
    wq1,
    wq2,
    wq3,
    wk0,
    wk1,
    wk2,
    wk3,
    wv0,
    wv1,
    wv2,
    wv3,
    hq0,
    hq1,
    hq2,
    hk0,
    hk1,
    hk2,
    hv0,
    hv1,
    hv2,
    bq,
    bk,
    bv,
    dt,
    a_exp,
    lower_bound,
    scale,
    HAS_BIAS: gl.constexpr,
    HAS_DT: gl.constexpr,
    BUF: gl.constexpr,
    FASTSIG: gl.constexpr,
):
    """One token's conv -> SiLU -> L2 norm -> gate pipeline, in the dense layouts.

    ``h*`` are the three previous raw inputs (conv history) and ``w*`` the four conv
    taps, oldest first. Returns the raw ``xq, xk, xv`` (the new history entries),
    the conv+SiLU value ``yv``, the normalised ``qn`` (already scaled) and ``kn``,
    the log-decay ``decay`` and the sigmoid-ed ``bet``.
    """
    xq = _ld(xq_ptr + tok * xq_tok, in_cd, BUF).to(gl.float32)
    xk = _ld(xk_ptr + tok * xk_tok, in_cd, BUF).to(gl.float32)
    xv = _ld(xv_ptr + tok * xv_tok, vcd, BUF).to(gl.float32)
    yq = hq0 * wq0 + hq1 * wq1 + hq2 * wq2 + xq * wq3
    yk = hk0 * wk0 + hk1 * wk1 + hk2 * wk2 + xk * wk3
    yv = hv0 * wv0 + hv1 * wv1 + hv2 * wv2 + xv * wv3
    if HAS_BIAS:
        yq = yq + bq
        yk = yk + bk
        yv = yv + bv
    yq = yq * _sigmoid(yq, FASTSIG)
    yk = yk * _sigmoid(yk, FASTSIG)
    yv = yv * _sigmoid(yv, FASTSIG)
    qn = yq * (gl.rsqrt(gl.sum(yq * yq, axis=0) + 1e-6) * scale)
    kn = yk * gl.rsqrt(gl.sum(yk * yk, axis=0) + 1e-6)
    gate = _ld(g_ptr + tok * g_tok, kcd, BUF).to(gl.float32)
    if HAS_DT:
        gate = gate + dt
    decay = lower_bound * _sigmoid(a_exp * gate, FASTSIG)
    bet = _sigmoid(gl.load(beta_ptr + tok * beta_tok + head).to(gl.float32), FASTSIG)
    return xq, xk, xv, yv, qn, kn, decay, bet


@gluon.jit
def _load_hist(
    base_q,
    base_k,
    base_v,
    tap_q,
    tap_k,
    tap_v,
    kcd,
    vcd,
    BUF: gl.constexpr,
):
    """Load the three live conv taps of one page (never taps 3..L-1) as fp32."""
    hq0 = _ld(base_q, kcd, BUF).to(gl.float32)
    hq1 = _ld(base_q, tap_q + kcd, BUF).to(gl.float32)
    hq2 = _ld(base_q, 2 * tap_q + kcd, BUF).to(gl.float32)
    hk0 = _ld(base_k, kcd, BUF).to(gl.float32)
    hk1 = _ld(base_k, tap_k + kcd, BUF).to(gl.float32)
    hk2 = _ld(base_k, 2 * tap_k + kcd, BUF).to(gl.float32)
    hv0 = _ld(base_v, vcd, BUF).to(gl.float32)
    hv1 = _ld(base_v, tap_v + vcd, BUF).to(gl.float32)
    hv2 = _ld(base_v, 2 * tap_v + vcd, BUF).to(gl.float32)
    return hq0, hq1, hq2, hk0, hk1, hk2, hv0, hv1, hv2


@gluon.jit
def _store_hist(
    base_q,
    base_k,
    base_v,
    tap_q,
    tap_k,
    tap_v,
    kcd,
    vcd,
    hq0,
    hq1,
    hq2,
    hk0,
    hk1,
    hk2,
    hv0,
    hv1,
    hv2,
    BUF: gl.constexpr,
):
    """Write the three live conv taps of one page (never taps 3..L-1)."""
    _st(base_q, kcd, hq0.to(base_q.dtype.element_ty), BUF)
    _st(base_q, tap_q + kcd, hq1.to(base_q.dtype.element_ty), BUF)
    _st(base_q, 2 * tap_q + kcd, hq2.to(base_q.dtype.element_ty), BUF)
    _st(base_k, kcd, hk0.to(base_k.dtype.element_ty), BUF)
    _st(base_k, tap_k + kcd, hk1.to(base_k.dtype.element_ty), BUF)
    _st(base_k, 2 * tap_k + kcd, hk2.to(base_k.dtype.element_ty), BUF)
    _st(base_v, vcd, hv0.to(base_v.dtype.element_ty), BUF)
    _st(base_v, tap_v + vcd, hv1.to(base_v.dtype.element_ty), BUF)
    _st(base_v, 2 * tap_v + vcd, hv2.to(base_v.dtype.element_ty), BUF)


@gluon.jit
def _store_draft(
    cqk_ptr,
    kg_ptr,
    bc_ptr,
    cv_ptr,
    vc_ptr,
    ent,
    kcd,
    vcd,
    head,
    xq,
    xk,
    xv,
    yv,
    kn,
    decay,
    bet,
    ENT_QK: gl.constexpr,
    ENT_V: gl.constexpr,
    HV: gl.constexpr,
    BUF: gl.constexpr,
):
    """Append one draft token to the pools at entry ``ent``.

    ``conv_spec_cache_qk`` takes the raw q / k, ``kg_cache`` the normalised k and the
    log-decay, ``beta_cache`` the sigmoid-ed beta, ``conv_spec_cache_v`` the raw v and
    ``v_cache`` the conv+SiLU v.
    """
    _st(cqk_ptr + (ent * 2) * ENT_QK, kcd, xq.to(cqk_ptr.dtype.element_ty), BUF)
    _st(cqk_ptr + (ent * 2 + 1) * ENT_QK, kcd, xk.to(cqk_ptr.dtype.element_ty), BUF)
    _st(kg_ptr + (ent * 2) * ENT_QK, kcd, kn.to(kg_ptr.dtype.element_ty), BUF)
    _st(kg_ptr + (ent * 2 + 1) * ENT_QK, kcd, decay.to(kg_ptr.dtype.element_ty), BUF)
    gl.store(bc_ptr + ent * HV + head, bet.to(bc_ptr.dtype.element_ty))
    _st(cv_ptr + ent * ENT_V, vcd, xv.to(cv_ptr.dtype.element_ty), BUF)
    _st(vc_ptr + ent * ENT_V, vcd, yv.to(vc_ptr.dtype.element_ty), BUF)


@gluon.jit
def _kda_mtp_gluon_kernel(
    # Inputs: raw q/k/v projections, conv weights and biases, conv history pools.
    xq_ptr,
    xk_ptr,
    xv_ptr,
    wq_ptr,
    wk_ptr,
    wv_ptr,
    bq_ptr,
    bk_ptr,
    bv_ptr,
    csq_ptr,
    csk_ptr,
    csv_ptr,
    # Gates and output-norm gate.
    g_ptr,
    og_ptr,
    beta_ptr,
    alog_ptr,
    dt_ptr,
    # Committed recurrent state and draft pools.
    state_ptr,
    cqk_ptr,
    cv_ptr,
    kg_ptr,
    vc_ptr,
    bc_ptr,
    # Per-request metadata.
    slot_ptr,
    cu_ptr,
    acc_ptr,
    short_ptr,
    pad_ptr,
    init_ptr,
    ckpt_pos_ptr,
    ckpt_slot_ptr,
    cu_ckpt_ptr,
    # Output and output-norm weight.
    out_ptr,
    w_ptr,
    # Scalars.
    lower_bound,
    eps,
    scale,
    num_spec,
    pad_slot_id,
    resc,
    # Strides (elements).
    state_slot,
    state_head,
    state_v,
    csq_slot,
    csq_tap,
    csk_slot,
    csk_tap,
    csv_slot,
    csv_tap,
    xq_tok,
    xk_tok,
    xv_tok,
    g_tok,
    beta_tok,
    og_tok,
    out_tok,
    wq_ch,
    wq_tap,
    wk_ch,
    wk_tap,
    wv_ch,
    wv_tap,
    # Shape.
    HV: gl.constexpr,
    K: gl.constexpr,
    V: gl.constexpr,
    GQ: gl.constexpr,
    # State-tile layout: per-lane size (S*), lanes per warp (T*), warps (W*) along V/K.
    NW: gl.constexpr,
    SV: gl.constexpr,
    SK: gl.constexpr,
    TV: gl.constexpr,
    TK: gl.constexpr,
    WV: gl.constexpr,
    WK: gl.constexpr,
    # Dense 1-D layouts: per-lane elements of a [K] / [V] vector.
    DK: gl.constexpr,
    DV: gl.constexpr,
    # Commit-store layout and LDS staging for the commit reshape.
    SV2: gl.constexpr,
    SK2: gl.constexpr,
    TV2: gl.constexpr,
    TK2: gl.constexpr,
    RESHAPE: gl.constexpr,
    LDSX: gl.constexpr,
    LDSS: gl.constexpr,
    LSV: gl.constexpr,
    LSK: gl.constexpr,
    SWV: gl.constexpr,
    SWP: gl.constexpr,
    SWM: gl.constexpr,
    VSPLIT: gl.constexpr,
    # Optional inputs.
    HAS_BIAS: gl.constexpr,
    HAS_DT: gl.constexpr,
    HAS_ONORM: gl.constexpr,
    HAS_W: gl.constexpr,
    HAS_SHORT: gl.constexpr,
    HAS_CKPT: gl.constexpr,
    # Code-generation switches.
    BUF: gl.constexpr,
    FASTSIG: gl.constexpr,
    ORD_RESC: gl.constexpr,
    SHORT_RESC: gl.constexpr,
    UNROLL: gl.constexpr,
    FACTOR: gl.constexpr,
    HOIST: gl.constexpr,
    PREPLDS: gl.constexpr,
    PLSZ: gl.constexpr,
    PLM: gl.constexpr,
    FOLDLDS: gl.constexpr,
    FMAX: gl.constexpr,
):
    """One program per (request, value head): ``grid = (HV, N)``.

    The program owns the fp32 ``[V, K]`` state of its (slot, head) and runs, in
    order, accepted-draft replay, the bonus token and the draft tokens (ordinary
    rows), or the whole short prefill (short rows).

    Naming: ``d_cum`` / ``d_inv`` are the cumulative decay ``D`` and ``1 / D`` of
    the decay-factored state ``S~ = S / D``; ``kn`` / ``qn`` are the L2-normalised
    key and (scaled) query; ``h{q,k,v}{0,1,2}`` are the three conv history taps
    and ``w{q,k,v}{0..3}`` the four conv weights, oldest first.

    ``FMAX`` is the unrolled fresh-token count (bonus + drafts) of the fold path,
    or 0 for the runtime-loop fallback. ``FOLDLDS`` / ``PREPLDS`` enable the LDS
    staging of the fold outputs / the per-token ``[K]`` vectors.
    """
    # ---- layouts ----
    SL: gl.constexpr = gl.BlockedLayout([SV, SK], [TV, TK], [WV, WK], [1, 0])
    KS: gl.constexpr = gl.SliceLayout(0, SL)
    VS: gl.constexpr = gl.SliceLayout(1, SL)
    KD: gl.constexpr = gl.BlockedLayout([DK], [64], [NW], [0])
    VD: gl.constexpr = gl.BlockedLayout([DV], [64], [NW], [0])

    # LDS staging buffer for the commit reshape (``_st_state``). It is allocated at
    # the top of the body, and is a degenerate [1, 1] when ``LDSX`` is 0 so that
    # programs without the reshape carry no LDS.
    SSL: gl.constexpr = gl.SwizzledSharedLayout(SWV, SWP, SWM, [1, 0])
    state_stage = gl.allocate_shared_memory(gl.float32, [LSV, LSK], SSL)
    if VSPLIT:
        stages = (
            state_stage,
            gl.allocate_shared_memory(gl.float32, [LSV, LSK], SSL),
        )
    else:
        stages = (state_stage,)

    # LDS staging for ``_fresh_prep_lds`` / ``_fold_land``: one 1-D buffer holding the
    # per-token ``[K]`` (and ``[V]``) vectors, so ``.slice`` yields a memdesc that takes
    # a dense tensor directly. Shared allocations must be power-of-two sized, which
    # is what ``PREPLDS`` gates on; off the gate the buffer is a single element.
    PLK: gl.constexpr = PLSZ if PREPLDS else 1
    PLL: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    feat_stage = gl.allocate_shared_memory(gl.float32, [PLK], PLL)

    # V split: on the ordinary branch the [V, K] state is carried as ``NS``
    # independent [V / NS, K] tiles. ``coeff[v]`` and ``raw[v]`` reduce over K only,
    # so the tiles never interact. With one tile, ``gl.sum(state * a, axis=1)``
    # consumes the whole load and cannot start before every load has landed; with
    # two, the first half reduces while the second is still in flight and its commit
    # stores issue while the second half reduces.
    NS: gl.constexpr = 2 if VSPLIT else 1
    VH: gl.constexpr = V // NS
    SLU: gl.constexpr = gl.BlockedLayout([SV // NS, SK], [TV, TK], [WV, WK], [1, 0])
    KSU: gl.constexpr = gl.SliceLayout(0, SLU)
    VSU: gl.constexpr = gl.SliceLayout(1, SLU)

    # The grid is (HV, N), not (N, HV): consecutive workgroups walk the head axis of
    # one ``recurrent_state`` page (stride ``state_head``) instead of jumping
    # ``state_slot`` between pages, so a request's page is streamed contiguously.
    head = gl.program_id(0)
    row = gl.program_id(1)

    slot = gl.load(slot_ptr + row).to(gl.int32)
    lo = gl.load(cu_ptr + row).to(gl.int32)
    hi = gl.load(cu_ptr + row + 1).to(gl.int32)
    if (slot == pad_slot_id) | (lo == hi):
        return

    short = False
    if HAS_SHORT:
        short = gl.load(short_ptr + row) != 0

    # ---- per-program offsets ----
    offs_kd = gl.arange(0, K, KD)
    offs_vd = gl.arange(0, V, VD)
    offs_ks = gl.arange(0, K, KS)
    offs_vs = gl.arange(0, V, VS)

    in_cd = (head // GQ) * K + offs_kd
    kcd = head * K + offs_kd
    vcd = head * V + offs_vd
    kcsu = head * K + gl.arange(0, K, KSU)
    vcs = head * V + offs_vs

    # ---- conv weights, biases, gate parameters ----
    wq0 = _ld(wq_ptr, kcd * wq_ch + 0 * wq_tap, BUF)
    wq1 = _ld(wq_ptr, kcd * wq_ch + 1 * wq_tap, BUF)
    wq2 = _ld(wq_ptr, kcd * wq_ch + 2 * wq_tap, BUF)
    wq3 = _ld(wq_ptr, kcd * wq_ch + 3 * wq_tap, BUF)
    wk0 = _ld(wk_ptr, kcd * wk_ch + 0 * wk_tap, BUF)
    wk1 = _ld(wk_ptr, kcd * wk_ch + 1 * wk_tap, BUF)
    wk2 = _ld(wk_ptr, kcd * wk_ch + 2 * wk_tap, BUF)
    wk3 = _ld(wk_ptr, kcd * wk_ch + 3 * wk_tap, BUF)
    wv0 = _ld(wv_ptr, vcd * wv_ch + 0 * wv_tap, BUF)
    wv1 = _ld(wv_ptr, vcd * wv_ch + 1 * wv_tap, BUF)
    wv2 = _ld(wv_ptr, vcd * wv_ch + 2 * wv_tap, BUF)
    wv3 = _ld(wv_ptr, vcd * wv_ch + 3 * wv_tap, BUF)

    bq = gl.zeros([K], gl.float32, KD)
    bk = bq
    bv = gl.zeros([V], gl.float32, VD)
    if HAS_BIAS:
        bq = _ld(bq_ptr, kcd, BUF).to(gl.float32)
        bk = _ld(bk_ptr, kcd, BUF).to(gl.float32)
        bv = _ld(bv_ptr, vcd, BUF).to(gl.float32)
    dt = gl.zeros([K], gl.float32, KD)
    if HAS_DT:
        dt = _ld(dt_ptr, kcd, BUF).to(gl.float32)
    a_exp = gl.exp(gl.load(alog_ptr + head).to(gl.float32))
    onorm_w = gl.zeros([V], gl.float32, VS)
    if HAS_ONORM and HAS_W:
        onorm_w = _ld(w_ptr, offs_vs, BUF).to(gl.float32)

    # Every runtime row / slot term is folded into a scalar base so that each int32
    # offset tensor spans one page or one token.
    state_base = state_ptr + slot * state_slot + head * state_head
    state_offs = offs_vs[:, None] * state_v + offs_ks[None, :]
    csq_base = csq_ptr + slot * csq_slot
    csk_base = csk_ptr + slot * csk_slot
    csv_base = csv_ptr + slot * csv_slot
    ENT_QK: gl.constexpr = HV * K  # elements per (draft entry, q/k half) in the pools
    ENT_V: gl.constexpr = HV * V  # elements per draft entry in the v pools

    if short:
        # ---- short prefill: every real token is a fresh step ----
        pad = gl.load(pad_ptr + row).to(gl.int32)
        real = hi - lo - pad
        zv = gl.zeros([V], out_ptr.dtype.element_ty, VS)
        for p in range(pad):
            tok = lo + real + p
            _st(out_ptr + tok * out_tok + head * V, offs_vs, zv, BUF)
        if real == 0:
            return
        initial = gl.load(init_ptr + row) != 0
        d_cum = gl.full([K], 1.0, gl.float32, KD)
        d_inv = d_cum
        cnt = 0
        state = gl.zeros([V, K], gl.float32, SL)
        hq0 = gl.zeros([K], gl.float32, KD)
        hq1 = hq0
        hq2 = hq0
        hk0 = hq0
        hk1 = hq0
        hk2 = hq0
        hv0 = gl.zeros([V], gl.float32, VD)
        hv1 = hv0
        hv2 = hv0
        if initial:
            state = _ld(state_base, state_offs, BUF)
            hq0, hq1, hq2, hk0, hk1, hk2, hv0, hv1, hv2 = _load_hist(
                csq_base, csk_base, csv_base, csq_tap, csk_tap, csv_tap, kcd, vcd, BUF
            )

        c0 = 0
        c1 = 0
        if HAS_CKPT:
            c0 = gl.load(cu_ckpt_ptr + row).to(gl.int32)
            c1 = gl.load(cu_ckpt_ptr + row + 1).to(gl.int32)

        for j in tl.range(0, real, loop_unroll_factor=UNROLL):
            tok = lo + j
            og_pre = _load_out_gate(
                og_ptr, tok, og_tok, head, offs_vs, V, VS, HAS_ONORM, HOIST, BUF
            )
            xq, xk, xv, yv, qn, kn, decay, bet = _feat(
                tok,
                xq_ptr,
                xk_ptr,
                xv_ptr,
                g_ptr,
                beta_ptr,
                xq_tok,
                xk_tok,
                xv_tok,
                g_tok,
                beta_tok,
                in_cd,
                vcd,
                kcd,
                head,
                wq0,
                wq1,
                wq2,
                wq3,
                wk0,
                wk1,
                wk2,
                wk3,
                wv0,
                wv1,
                wv2,
                wv3,
                hq0,
                hq1,
                hq2,
                hk0,
                hk1,
                hk2,
                hv0,
                hv1,
                hv2,
                bq,
                bk,
                bv,
                dt,
                a_exp,
                lower_bound,
                scale,
                HAS_BIAS,
                HAS_DT,
                BUF,
                FASTSIG,
            )
            hq0, hq1, hq2 = hq1, hq2, xq
            hk0, hk1, hk2 = hk1, hk2, xk
            hv0, hv1, hv2 = hv1, hv2, xv

            yv_s = gl.convert_layout(yv, VS)
            state, d_cum, d_inv, raw = _fresh_step(
                state, d_cum, d_inv, kn, qn, decay, yv_s, bet, KS, FACTOR, FASTSIG
            )
            _emit(
                raw,
                out_ptr,
                og_ptr,
                onorm_w,
                tok,
                head,
                offs_vs,
                out_tok,
                og_tok,
                eps,
                og_pre,
                V,
                HAS_ONORM,
                HAS_W,
                BUF,
                FASTSIG,
                HOIST,
            )
            if SHORT_RESC:
                state, d_cum, d_inv, cnt = _rescale(
                    state, d_cum, d_inv, cnt, resc, K, KD, KS
                )
            if HAS_CKPT:
                # Checkpoint: commit the state after token ``j`` into every slot that
                # requested position ``j + 1``.
                found = False
                dst = 0
                for r in range(c0, c1):
                    if gl.load(ckpt_pos_ptr + r).to(gl.int32) == j + 1:
                        dst = gl.load(ckpt_slot_ptr + r).to(gl.int32)
                        found = True
                if found:
                    _st_state(
                        state_ptr + dst * state_slot + head * state_head,
                        state_offs,
                        _unfactor(state, d_cum, KS, FACTOR),
                        state_v,
                        state_stage,
                        V,
                        K,
                        SV2,
                        SK2,
                        TV2,
                        TK2,
                        NW,
                        1,
                        RESHAPE,
                        LDSS,
                        BUF,
                    )
                    _store_hist(
                        csq_ptr + dst * csq_slot,
                        csk_ptr + dst * csk_slot,
                        csv_ptr + dst * csv_slot,
                        csq_tap,
                        csk_tap,
                        csv_tap,
                        kcd,
                        vcd,
                        hq0,
                        hq1,
                        hq2,
                        hk0,
                        hk1,
                        hk2,
                        hv0,
                        hv1,
                        hv2,
                        BUF,
                    )

        _st_state(
            state_base,
            state_offs,
            _unfactor(state, d_cum, KS, FACTOR),
            state_v,
            state_stage,
            V,
            K,
            SV2,
            SK2,
            TV2,
            TK2,
            NW,
            1,
            RESHAPE,
            LDSS,
            BUF,
        )
        _store_hist(
            csq_base,
            csk_base,
            csv_base,
            csq_tap,
            csk_tap,
            csv_tap,
            kcd,
            vcd,
            hq0,
            hq1,
            hq2,
            hk0,
            hk1,
            hk2,
            hv0,
            hv1,
            hv2,
            BUF,
        )
    else:
        # ---- ordinary row: replay accepted drafts, bonus token, drafts ----
        # Half ``i`` of the V-split state holds the global rows ``NS * r + i``;
        # ``i`` is folded into the scalar base so that one offset tensor serves
        # both halves.
        if VSPLIT:
            st_off = (NS * gl.arange(0, VH, VSU))[:, None] * state_v + gl.arange(
                0, K, KSU
            )[None, :]
            states = (
                _ld(state_base, st_off, BUF),
                _ld(state_base + state_v, st_off, BUF),
            )
        else:
            st_off = state_offs
            states = (_ld(state_base, st_off, BUF),)
        hq0, hq1, hq2, hk0, hk1, hk2, hv0, hv1, hv2 = _load_hist(
            csq_base, csk_base, csv_base, csq_tap, csk_tap, csv_tap, kcd, vcd, BUF
        )

        accepted = gl.load(acc_ptr + row).to(gl.int32)
        fresh = gl.minimum(hi - lo, num_spec + 1)
        d_cum = gl.full([K], 1.0, gl.float32, KD)
        d_inv = d_cum
        cnt = 0

        # Replay the accepted drafts from the pools. The decay is read back from
        # ``kg_cache`` and applied unfactored (see ``_step_plain``).
        for j in tl.range(0, accepted, loop_unroll_factor=UNROLL):
            ent = slot * num_spec + j
            kn_s = _ld(kg_ptr + (ent * 2) * ENT_QK, kcsu, BUF).to(gl.float32)
            ed_s = _expf(
                _ld(kg_ptr + (ent * 2 + 1) * ENT_QK, kcsu, BUF).to(gl.float32), FASTSIG
            )
            val_s = _ld(vc_ptr + ent * ENT_V, vcs, BUF).to(gl.float32)
            bet = gl.load(bc_ptr + ent * HV + head).to(gl.float32)
            ak = ed_s * kn_s
            if VSPLIT:
                val_halves = _vhalves(val_s, VH, VSU)
            else:
                val_halves = (val_s,)
            new_states = ()
            for i in gl.static_range(NS):
                new_states = new_states + (
                    _step_half(states[i], ak, kn_s, val_halves[i], ed_s, bet),
                )
            states = new_states
            hq0, hq1 = hq1, hq2
            hk0, hk1 = hk1, hk2
            hv0, hv1 = hv1, hv2
            hq2 = _ld(cqk_ptr + (ent * 2) * ENT_QK, kcd, BUF).to(gl.float32)
            hk2 = _ld(cqk_ptr + (ent * 2 + 1) * ENT_QK, kcd, BUF).to(gl.float32)
            hv2 = _ld(cv_ptr + ent * ENT_V, vcd, BUF).to(gl.float32)

        if FMAX:
            # ---- fold path ----
            # Only the bonus token (j = 0) updates the committed [V, K] state. Draft
            # j >= 1 reads its output from the committed state through the backward
            # query fold
            #
            #     S_j = S_c D_{1..j} + sum_{i<=j} r_i (k_i pi_{i,j})^T,
            #     o_j = S_c z_j + e_j,
            #
            # so a draft costs one pass over [V, K] and the serial chain through the
            # state is ``accepted + 1`` steps instead of ``accepted + fresh``. The
            # state, the conv history and the four draft pools are written exactly as
            # the recurrent formulation writes them; only draft ``out`` values move
            # (<= 2.4e-4 against the 2e-2 tolerance).
            #
            # The fold is division-free: it only multiplies by
            # ``alpha_i = exp(log_decay_i)`` with ``|log_decay_i| <= |lower_bound|``
            # (fresh decays only), so the ``1 / D`` underflow of the factored form
            # cannot occur.
            og_pre = _load_out_gate(
                og_ptr, lo, og_tok, head, offs_vs, V, VS, HAS_ONORM, HOIST, BUF
            )
            xq, xk, xv, yv, qn, kn, decay, bet = _feat(
                lo,
                xq_ptr,
                xk_ptr,
                xv_ptr,
                g_ptr,
                beta_ptr,
                xq_tok,
                xk_tok,
                xv_tok,
                g_tok,
                beta_tok,
                in_cd,
                vcd,
                kcd,
                head,
                wq0,
                wq1,
                wq2,
                wq3,
                wk0,
                wk1,
                wk2,
                wk3,
                wv0,
                wv1,
                wv2,
                wv3,
                hq0,
                hq1,
                hq2,
                hk0,
                hk1,
                hk2,
                hv0,
                hv1,
                hv2,
                bq,
                bk,
                bv,
                dt,
                a_exp,
                lower_bound,
                scale,
                HAS_BIAS,
                HAS_DT,
                BUF,
                FASTSIG,
            )
            hq0, hq1, hq2 = hq1, hq2, xq
            hk0, hk1, hk2 = hk1, hk2, xk
            hv0, hv1, hv2 = hv1, hv2, xv
            yv_s = gl.convert_layout(yv, VS)
            # The bonus token is the only fresh step that updates the state here, so
            # there is nothing to amortise the decay-factored form over. Starting
            # from ``d_cum = d_inv = 1`` the plain step equals the factored step
            # followed by ``_unfactor`` algebraically, and saves one pass over the
            # [V, K] tile and the registers it holds. ``FACTOR`` stays for the
            # short-prefill branch and the non-fold fallback, which run loops of
            # fresh steps.
            if VSPLIT:
                yv_halves = _vhalves(yv_s, VH, VSU)
            else:
                yv_halves = (yv_s,)
            if PREPLDS:
                a_s, b_s, c_s, d_s = _fresh_prep_lds(
                    feat_stage, kn, qn, decay, KSU, K, FASTSIG
                )
            else:
                d_cum, d_inv, a_s, b_s, c_s, d_s = _fresh_prep(
                    d_cum, d_inv, kn, qn, decay, KSU, 0, FASTSIG
                )
            # The commit of half ``i`` is issued inside this loop, before half
            # ``i + 1`` is reduced, so the stores overlap the remaining reduction.
            new_states = ()
            raws = ()
            for i in gl.static_range(NS):
                s_i, r_i = _fresh_half(
                    states[i], a_s, b_s, c_s, d_s, yv_halves[i], bet, 0
                )
                _st_state(
                    state_base + i * state_v,
                    st_off,
                    s_i,
                    state_v,
                    stages[i],
                    V,
                    K,
                    SV2,
                    SK2,
                    TV2,
                    TK2,
                    NW,
                    NS,
                    RESHAPE,
                    LDSX,
                    BUF,
                )
                new_states = new_states + (s_i,)
                raws = raws + (r_i,)
            states = new_states
            if VSPLIT:
                raw = _vjoin(raws[0], raws[1], V, VS)
            else:
                raw = raws[0]
            _store_hist(
                csq_base,
                csk_base,
                csv_base,
                csq_tap,
                csk_tap,
                csv_tap,
                kcd,
                vcd,
                hq0,
                hq1,
                hq2,
                hk0,
                hk1,
                hk2,
                hv0,
                hv1,
                hv2,
                BUF,
            )
            _emit(
                raw,
                out_ptr,
                og_ptr,
                onorm_w,
                lo,
                head,
                offs_vs,
                out_tok,
                og_tok,
                eps,
                og_pre,
                V,
                HAS_ONORM,
                HAS_W,
                BUF,
                FASTSIG,
                HOIST,
            )

            # Drafts: feature pipeline and pool writes. The fold inputs are stashed as
            # dense [K] / [V] tensors (one VGPR per thread at the shipped layouts).
            fold_k = ()
            fold_alpha = ()
            fold_v = ()
            fold_beta = ()
            fold_q = ()
            for j in gl.static_range(1, FMAX):
                knj = gl.zeros([K], gl.float32, KD)
                alj = knj
                qnj = knj
                yvj = gl.zeros([V], gl.float32, VD)
                betj = gl.sum(knj, axis=0)
                if j < fresh:
                    # ``fresh`` is uniform across the workgroup, so this is a scalar
                    # branch; it keeps every access in range when the row has fewer
                    # tokens than ``FMAX``.
                    xq, xk, xv, yv, qn, kn, decay, bet = _feat(
                        lo + j,
                        xq_ptr,
                        xk_ptr,
                        xv_ptr,
                        g_ptr,
                        beta_ptr,
                        xq_tok,
                        xk_tok,
                        xv_tok,
                        g_tok,
                        beta_tok,
                        in_cd,
                        vcd,
                        kcd,
                        head,
                        wq0,
                        wq1,
                        wq2,
                        wq3,
                        wk0,
                        wk1,
                        wk2,
                        wk3,
                        wv0,
                        wv1,
                        wv2,
                        wv3,
                        hq0,
                        hq1,
                        hq2,
                        hk0,
                        hk1,
                        hk2,
                        hv0,
                        hv1,
                        hv2,
                        bq,
                        bk,
                        bv,
                        dt,
                        a_exp,
                        lower_bound,
                        scale,
                        HAS_BIAS,
                        HAS_DT,
                        BUF,
                        FASTSIG,
                    )
                    hq0, hq1, hq2 = hq1, hq2, xq
                    hk0, hk1, hk2 = hk1, hk2, xk
                    hv0, hv1, hv2 = hv1, hv2, xv
                    ent = slot * num_spec + (j - 1)
                    _store_draft(
                        cqk_ptr,
                        kg_ptr,
                        bc_ptr,
                        cv_ptr,
                        vc_ptr,
                        ent,
                        kcd,
                        vcd,
                        head,
                        xq,
                        xk,
                        xv,
                        yv,
                        kn,
                        decay,
                        bet,
                        ENT_QK,
                        ENT_V,
                        HV,
                        BUF,
                    )
                    knj = kn
                    alj = _expf(decay, FASTSIG)
                    qnj = qn
                    yvj = yv
                    betj = bet
                fold_k = fold_k + (knj,)
                fold_alpha = fold_alpha + (alj,)
                fold_v = fold_v + (yvj,)
                fold_beta = fold_beta + (betj,)
                fold_q = fold_q + (qnj,)

            # Fold and output: one independent chain per draft. Draft ``t + 1`` sweeps
            # ``i = t + 1 .. 1`` downwards over its own copy of the query, so there is
            # no cross-token dependency and all ``FMAX - 1`` reductions read the same
            # loop-invariant committed state.
            for t in gl.static_range(0, FMAX - 1):
                if (t + 1) < fresh:
                    og_pre = _load_out_gate(
                        og_ptr,
                        lo + t + 1,
                        og_tok,
                        head,
                        offs_vs,
                        V,
                        VS,
                        HAS_ONORM,
                        HOIST,
                        BUF,
                    )
                    q = fold_q[t]
                    e = gl.zeros([V], gl.float32, VD)
                    for b in gl.static_range(0, t + 1):
                        c = fold_beta[t - b] * gl.sum(fold_k[t - b] * q, axis=0)
                        e = e + c * fold_v[t - b]
                        q = fold_alpha[t - b] * (q - c * fold_k[t - b])
                    if PREPLDS and FOLDLDS:
                        q_s, e_s = _fold_land(feat_stage, q, e, KSU, VS, K, V, PLM)
                    else:
                        q_s = gl.convert_layout(q, KSU)
                        e_s = gl.convert_layout(e, VS)
                    if VSPLIT:
                        raw = (
                            _vjoin(
                                gl.sum(states[0] * q_s[None, :], axis=1),
                                gl.sum(states[1] * q_s[None, :], axis=1),
                                V,
                                VS,
                            )
                            + e_s
                        )
                    else:
                        raw = gl.sum(states[0] * q_s[None, :], axis=1) + e_s
                    _emit(
                        raw,
                        out_ptr,
                        og_ptr,
                        onorm_w,
                        lo + t + 1,
                        head,
                        offs_vs,
                        out_tok,
                        og_tok,
                        eps,
                        og_pre,
                        V,
                        HAS_ONORM,
                        HAS_W,
                        BUF,
                        FASTSIG,
                        HOIST,
                    )
        else:
            # ---- fallback: runtime-trip-count loop over the fresh tokens ----
            # Used when ``num_spec`` is above the unrolled-fold limit; every fresh
            # token updates the state and only token 0 commits it.
            for j in tl.range(0, fresh, loop_unroll_factor=UNROLL):
                tok = lo + j
                og_pre = _load_out_gate(
                    og_ptr, tok, og_tok, head, offs_vs, V, VS, HAS_ONORM, HOIST, BUF
                )
                xq, xk, xv, yv, qn, kn, decay, bet = _feat(
                    tok,
                    xq_ptr,
                    xk_ptr,
                    xv_ptr,
                    g_ptr,
                    beta_ptr,
                    xq_tok,
                    xk_tok,
                    xv_tok,
                    g_tok,
                    beta_tok,
                    in_cd,
                    vcd,
                    kcd,
                    head,
                    wq0,
                    wq1,
                    wq2,
                    wq3,
                    wk0,
                    wk1,
                    wk2,
                    wk3,
                    wv0,
                    wv1,
                    wv2,
                    wv3,
                    hq0,
                    hq1,
                    hq2,
                    hk0,
                    hk1,
                    hk2,
                    hv0,
                    hv1,
                    hv2,
                    bq,
                    bk,
                    bv,
                    dt,
                    a_exp,
                    lower_bound,
                    scale,
                    HAS_BIAS,
                    HAS_DT,
                    BUF,
                    FASTSIG,
                )
                hq0, hq1, hq2 = hq1, hq2, xq
                hk0, hk1, hk2 = hk1, hk2, xk
                hv0, hv1, hv2 = hv1, hv2, xv

                yv_s = gl.convert_layout(yv, VS)
                if VSPLIT:
                    yv_halves = _vhalves(yv_s, VH, VSU)
                else:
                    yv_halves = (yv_s,)
                d_cum, d_inv, a_s, b_s, c_s, d_s = _fresh_prep(
                    d_cum, d_inv, kn, qn, decay, KSU, FACTOR, FASTSIG
                )
                new_states = ()
                raws = ()
                for i in gl.static_range(NS):
                    s_i, r_i = _fresh_half(
                        states[i], a_s, b_s, c_s, d_s, yv_halves[i], bet, FACTOR
                    )
                    new_states = new_states + (s_i,)
                    raws = raws + (r_i,)
                states = new_states
                if VSPLIT:
                    raw = _vjoin(raws[0], raws[1], V, VS)
                else:
                    raw = raws[0]
                _emit(
                    raw,
                    out_ptr,
                    og_ptr,
                    onorm_w,
                    tok,
                    head,
                    offs_vs,
                    out_tok,
                    og_tok,
                    eps,
                    og_pre,
                    V,
                    HAS_ONORM,
                    HAS_W,
                    BUF,
                    FASTSIG,
                    HOIST,
                )
                if ORD_RESC:
                    # One ``_rescale`` per half. Every half sees the same ``cnt`` and
                    # ``resc``, so all take the same branch. Each call must start from
                    # ``d_cum_in`` / ``d_inv_in``: ``_rescale`` resets ``d_cum`` /
                    # ``d_inv`` to 1 when it fires, and reading the running names
                    # would leave every half after the first unscaled.
                    cnt_in = cnt
                    d_cum_in = d_cum
                    d_inv_in = d_inv
                    new_states = ()
                    for i in gl.static_range(NS):
                        s_i, d_cum, d_inv, cnt = _rescale(
                            states[i], d_cum_in, d_inv_in, cnt_in, resc, K, KD, KSU
                        )
                        new_states = new_states + (s_i,)
                    states = new_states
                if j == 0:
                    # Commit token 0. ``_unfactor`` is applied to the stored value
                    # only: the loop carries on with the factored tile, and folding
                    # ``D`` back into ``states`` here would rescale it twice.
                    for i in gl.static_range(NS):
                        _st_state(
                            state_base + i * state_v,
                            st_off,
                            _unfactor(states[i], d_cum, KSU, FACTOR),
                            state_v,
                            stages[i],
                            V,
                            K,
                            SV2,
                            SK2,
                            TV2,
                            TK2,
                            NW,
                            NS,
                            RESHAPE,
                            LDSX,
                            BUF,
                        )
                    _store_hist(
                        csq_base,
                        csk_base,
                        csv_base,
                        csq_tap,
                        csk_tap,
                        csv_tap,
                        kcd,
                        vcd,
                        hq0,
                        hq1,
                        hq2,
                        hk0,
                        hk1,
                        hk2,
                        hv0,
                        hv1,
                        hv2,
                        BUF,
                    )
                else:
                    ent = slot * num_spec + (j - 1)
                    _store_draft(
                        cqk_ptr,
                        kg_ptr,
                        bc_ptr,
                        cv_ptr,
                        vc_ptr,
                        ent,
                        kcd,
                        vcd,
                        head,
                        xq,
                        xk,
                        xv,
                        yv,
                        kn,
                        decay,
                        bet,
                        ENT_QK,
                        ENT_V,
                        HV,
                        BUF,
                    )

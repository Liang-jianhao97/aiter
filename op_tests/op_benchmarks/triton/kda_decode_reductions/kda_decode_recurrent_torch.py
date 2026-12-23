# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""KDA decode with input-side MTP: per-token recurrent reference in plain PyTorch.

Function: ``fused_conv_recurrent_kda_mtp(...) -> tuple[torch.Tensor, torch.Tensor]``

Dimensions and general requirements:

    N: requests. P: capacity of the state / cache pools. T: capacity of the input
    token buffer. H: q/k heads. HV: value heads, ``HV % H == 0``. K, V: key / value
    dims, positive powers of two. ``S = num_spec``: draft cache capacity. ``W = 4``:
    conv width. ``L >= 3``: conv history capacity. Typical shape: ``H = HV``,
    ``K = 64``, ``V = 128``, ``S = 3`` or ``7``.

    The dtypes below are the input / storage convention, and related tensors must
    live on the same device. The last two dims of ``x_q / x_k / x_v / g / onorm_g``
    must be contiguous (``stride(-1) = 1``, ``stride(-2) =`` last-dim length); extra
    strides on the token dim and between pool pages are allowed. Dim 0 of every pool
    is ``P``; the running slots of valid requests are unique and in ``[0, P)``.
    "Required, may be None" means the argument must still be passed. The code
    assumes the conventions below and validates no shape, dtype or metadata range.

Args (in signature order):

    x_q (torch.Tensor):
        `[1, T, H, K]`, bf16; raw query projection before the conv.
    x_k (torch.Tensor):
        `[1, T, H, K]`, bf16; raw key projection, same shape as `x_q`.
    x_v (torch.Tensor):
        `[1, T, HV, V]`, bf16; raw value projection.
    w_q (torch.Tensor):
        `[HV*K, 4]`, fp32; query depthwise conv weight, oldest tap first. With
        `transposed_weight=True` the shape is `[4, HV*K]`.
    w_k (torch.Tensor):
        `[HV*K, 4]`, fp32; key conv weight, same layout as `w_q`.
    w_v (torch.Tensor):
        `[HV*V, 4]`, fp32; value conv weight; transposed layout `[4, HV*V]`.
    bias_q, bias_k, bias_v (torch.Tensor | None):
        required, may be None. fp32 conv biases of shape `[HV*K]` (`[HV*V]` for
        `bias_v`); None means no bias. The three are all given or all None.
    cs_q, cs_k (torch.Tensor):
        required, updated in place. `[P, HV*K, L]`, bf16, `stride(1) = 1`;
        committed raw query / key history. The first 3 columns run oldest to
        newest; extra columns keep their value.
    cs_v (torch.Tensor):
        required, updated in place. `[P, HV*V, L]`, bf16, `stride(1) = 1`;
        committed raw value history. All three histories share `L` and can be built
        as `[P, L, channels].transpose(1, 2)`.
    g (torch.Tensor):
        `[1, T, HV, K]`, bf16; pre-activation gate.
    onorm_g (torch.Tensor | None):
        required, may be None. `[1, T, HV, V]`, bf16; raw sigmoid gate of the output
        norm. None skips the whole output RMSNorm / gate step and writes the raw
        output.
    beta (torch.Tensor):
        `[1, T, HV]`, bf16, pre-sigmoid, `stride(-1) = 1`. A non-contiguous token
        dim and a non-zero `storage_offset` are allowed.
    A_log (torch.Tensor):
        `[HV]`, fp32; log parameter of `exp(A_log)` in the gate.
    dt_bias (torch.Tensor | None):
        required, may be None. `[HV*K]`, fp32, one-dimensional; added to the raw
        gate. None means zero bias.
    recurrent_state (torch.Tensor):
        required, updated in place. `[P, HV, V, K]`, fp32; committed state.
    conv_spec_cache_qk (torch.Tensor):
        required, updated in place. `[P, S, 2, HV*K]`, bf16; raw q/k of old drafts
        (index 0 is q, 1 is k).
    conv_spec_cache_v (torch.Tensor):
        required, updated in place. `[P, S, HV*V]`, bf16; raw v of old drafts.
    kg_cache (torch.Tensor):
        required, updated in place. `[P, S, 2, HV*K]`, fp16; index 0 is the
        normalised k, 1 the natural-log decay.
    v_cache (torch.Tensor):
        required, updated in place. `[P, S, HV*V]`, bf16; v of old drafts after
        conv + SiLU.
    beta_cache (torch.Tensor):
        required, updated in place. `[P, S, HV]`, fp16; beta of old drafts after
        sigmoid.
    ssm_state_indices (torch.Tensor):
        `[N]`, int32 / int64; pool slot of each request. Rows equal to
        `pad_slot_id` are skipped; their accepted, short and checkpoint values do
        not take part.
    cu_seqlens (torch.Tensor):
        `[N+1]`, int32 / int64; packed request boundaries, starting at 0,
        non-decreasing, last value `<= T`. Request `i` owns the physical window
        `[cu_seqlens[i], cu_seqlens[i+1])`; empty windows are allowed.
    num_spec (int):
        `S > 0`; draft capacity, not counting the bonus token. Pass 3 / 7 for MTP3 /
        MTP7.
    num_accepted_tokens (torch.Tensor):
        `[N]`, int32 / int64; number of old drafts accepted by an ordinary row, in
        `[0, S]`. It does not include this round's bonus token; short rows do not
        read it.
    short_prefill_mask (torch.Tensor | None):
        default None. `[N]`, bool; True marks short prefill, False ordinary decode.
        Must be given together with `num_pad_tokens` and `has_initial_state`, or all
        three None. Both row kinds may be mixed, and the mask may be all False.
    num_pad_tokens (torch.Tensor | None):
        default None. `[N]`, int32 / int64; physical padding at the end of a short
        row, `0 <= padding <= window length`. Ignored by ordinary rows.
    has_initial_state (torch.Tensor | None):
        default None. `[N]`, bool; whether a short row reads the existing recurrent
        / conv state. False starts from zero state and zero history. Ordinary rows
        ignore it and read the existing state.
    lower_bound (float | None):
        default None, but a non-None value (typically -5.0) is required. Safe
        log-decay: `lower_bound * sigmoid(exp(A_log) * (g + dt_bias))`.
    pad_slot_id (int):
        default -1. Slot marker of padding requests (may also be non-negative); the
        row updates no state / cache and its `out` entries keep their value.
    use_beta_sigmoid_in_kernel (bool):
        default False. Must be set to True explicitly; fresh beta is sigmoid-ed in
        fp32.
    onorm_weight (torch.Tensor | None):
        default None. `[V]`, fp32 / bf16; RMSNorm weight shared by all heads; None
        means unit weight. Used only when `onorm_g` is not None.
    onorm_eps (float):
        default 1e-5. Positive stabiliser of the RMSNorm denominator; used only
        when `onorm_g` is not None.
    transpose_state_layout (bool):
        default True. Must be True: the state layout is `[P, HV, V, K]`.
    out (torch.Tensor | None):
        default None; written in place when given. `[1, T, HV, V]`, usually bf16,
        last two dims contiguous. None allocates a zero buffer with the shape,
        dtype and device of `x_v`. When given, the same object is returned; short
        physical padding is written as positive zero and other unwritten positions
        keep their value.
    tile_barrier (torch.Tensor | None):
        default None. int32 workspace with `>= N*HV` elements whose first `N*HV`
        elements must be zero. This reference does no thread synchronisation and
        does not modify the workspace.
    transposed_weight (bool):
        default False. False uses `[channels, 4]` conv weights, True `[4, channels]`.
    use_pdl (bool):
        default True. Scheduling switch; accepted but PDL scheduling is not done.
    ckpt_positions (torch.Tensor | None):
        default None. `[C]`, int32 / int64; number of processed real tokens `p` at
        which a short row checkpoints. Requires `0 < p <= real_len`; at most one
        checkpoint per short row. Must be given together with `ckpt_slots` and
        `cu_ckpt_num` (or all None), and needs the three short arguments.
    ckpt_slots (torch.Tensor | None):
        default None. `[C]`, int32 / int64; destination pool slots, in `[0, P)`,
        unique and disjoint from this call's running slots. The recurrent state and
        the first 3 columns of `cs_q / cs_k / cs_v` are saved; no draft cache is
        written.
    cu_ckpt_num (torch.Tensor | None):
        default None. `[N+1]`, int32 / int64; CSR row pointer of the checkpoints,
        starting at 0, non-decreasing, last value `C`. Request `i` owns the records
        `[cu_ckpt_num[i], cu_ckpt_num[i+1])`. An empty checkpoint set may pass empty
        positions / slots and an all-zero row pointer; ordinary rows ignore the
        records.
    work_metadata (KDAMTPWorkMetadata | None):
        default None. Scheduling metadata with `work_order` (int32 `[N]`, a
        permutation of `[0, N)`) and `work_counter` (int32, 2 elements, all zero
        before the call). This reference computes in request order and does not
        modify either field; neither changes the mathematical result.

State, cache and return conventions:

    Every valid request first enters one of two independent branches according to
    ``short_prefill_mask[row]``.

    Ordinary: ``fresh = min(window length, S + 1)``. First replay ``accepted`` old
    cached tokens, then process fresh token 0 (the bonus token) and commit its state
    / history; fresh tokens ``1..S`` only produce outputs and new draft cache
    entries and do not commit a recurrent state. This file updates a temporary draft
    state token by token to compute those outputs.

    Short: ``real_len = window length - num_pad_tokens``; old caches are not
    replayed, all real tokens are processed in order, and the state / history of the
    last real token are committed; the draft caches are unchanged. With
    ``real_len = 0`` no pool is written; short padding outputs are always positive
    zero. A checkpoint position ``p`` counts real tokens from 1; ``p == real_len``
    is bitwise equal to the final committed value. An all-False short mask with an
    empty checkpoint CSR is still computed by the ordinary rule.

    Unwritten cache tails, unused pool pages and the extra history columns keep
    their value. Returns ``(out, recurrent_state)``; the second item is the state
    object that was passed in. The nine pool arguments are updated in place; input
    projections, weights and request metadata are not modified.

    Arithmetic is fp32; caches are rounded to their own dtype on write-back and
    replay reads the stored values. The Q/K L2 normalisation uses ``eps = 1e-6``.
    The output norm first rounds the raw output to ``out.dtype``, then computes
    RMSNorm, the weight multiply and ``sigmoid(onorm_g)`` in fp32, and finally
    writes back in ``out.dtype``.

    This reference reads metadata to the CPU, so it is not suitable for graph
    capture or performance measurement.
"""

import argparse
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class KDAMTPWorkMetadata:
    work_order: torch.Tensor
    work_counter: torch.Tensor


POOL_NAMES = (
    "recurrent_state",
    "cs_q",
    "cs_k",
    "cs_v",
    "conv_spec_cache_qk",
    "conv_spec_cache_v",
    "kg_cache",
    "v_cache",
    "beta_cache",
)


def recurrent_step(state, key, value, log_decay, beta):
    """``S' = S * alpha + [beta * (v - (S * alpha) @ k)] outer k`` for ``S`` of shape ``[H, V, K]``."""
    decayed = state * log_decay.exp().unsqueeze(-2)
    residual = beta.unsqueeze(-1) * (value - (decayed * key.unsqueeze(-2)).sum(-1))
    return decayed + residual.unsqueeze(-1) * key.unsqueeze(-2)


def _onorm(raw, gate, weight, eps, output_dtype):
    rounded = raw.to(output_dtype)
    if gate is None:
        return rounded
    y = rounded.float()
    y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        y = y * weight.float()
    return (y * gate.float().sigmoid()).to(output_dtype)


def draft_outputs_torch(q, k, v, log_decay, beta, committed_state, scale):
    """Outputs of tokens 1..S, updating a temporary state token by token after token 0.

    ``q`` / ``k`` / ``log_decay`` are ``[F, H, K]``, ``v`` is ``[F, H, V]`` and
    ``beta`` is ``[F, H]``, all including token 0. ``committed_state`` is
    ``[H, V, K]``. Returns the raw outputs ``[F, H, V]``, before the output norm.
    The temporary draft state is never written back to ``committed_state``.
    """
    state = committed_state.clone()
    outputs = [(state * (q[0] * scale).unsqueeze(-2)).sum(-1)]
    for j in range(1, len(q)):
        state = recurrent_step(state, k[j], v[j], log_decay[j], beta[j])
        outputs.append((state * (q[j] * scale).unsqueeze(-2)).sum(-1))
    return torch.stack(outputs)


def conv_gate_token_torch(
    token, history, inputs, weights, biases, g, beta, A_log, dt_bias, lower_bound
):
    """One token's conv / SiLU, Q/K normalisation and gate / beta.

    Advances the conv history only and takes no SSM state. Both branches share the
    same feature formulas. Returns ``(query, key, value, log_decay, beta, raw)``,
    where ``raw`` holds the raw Q/K/V that go into the draft cache; ``history`` is
    advanced by one token in place.
    """
    H = inputs["q"].shape[-2]
    HV, D = g.shape[-2:]
    raw, conv = {}, {}
    for name, previous in history.items():
        x = inputs[name][0, token].float()
        if name != "v":
            x = x.repeat_interleave(HV // H, dim=0)
        raw[name] = x.flatten()
        taps = torch.cat((previous, raw[name][:, None]), -1)
        x = (taps * weights[name]).sum(-1)
        if biases[name] is not None:
            x = x + biases[name].float()
        conv[name] = (x * x.sigmoid()).reshape(HV, -1)
        history[name] = taps[:, 1:]
    query = conv["q"] * torch.rsqrt(conv["q"].square().sum(-1, keepdim=True) + 1e-6)
    key = conv["k"] * torch.rsqrt(conv["k"].square().sum(-1, keepdim=True) + 1e-6)
    gate = g[0, token].float()
    if dt_bias is not None:
        gate = gate + dt_bias.float().reshape(HV, D)
    decay = lower_bound * (A_log.float().exp()[:, None] * gate).sigmoid()
    bet = beta[0, token].float().sigmoid()
    return query, key, conv["v"], decay, bet, raw


@torch.no_grad()
def fused_conv_recurrent_kda_mtp(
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
    onorm_eps: float = 1e-05,
    transpose_state_layout: bool = True,
    out: torch.Tensor | None = None,
    tile_barrier: torch.Tensor | None = None,
    transposed_weight: bool = False,
    use_pdl: bool = True,
    ckpt_positions: torch.Tensor | None = None,
    ckpt_slots: torch.Tensor | None = None,
    cu_ckpt_num: torch.Tensor | None = None,
    work_metadata: KDAMTPWorkMetadata | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Update ``out`` / state / caches in place and return ``(out, recurrent_state)``.

    Argument conventions are documented at the top of this module.
    """
    D = x_q.shape[-1]
    HV, Dv = x_v.shape[-2:]
    bounds = cu_seqlens.tolist()
    slots = ssm_state_indices.tolist()
    if out is None:
        out = torch.zeros_like(x_v)
    weights = {
        n: (w.T if transposed_weight else w).float()
        for n, w in zip(("q", "k", "v"), (w_q, w_k, w_v))
    }
    histories = {"q": cs_q, "k": cs_k, "v": cs_v}
    inputs = {"q": x_q, "k": x_k, "v": x_v}
    biases = {"q": bias_q, "k": bias_k, "v": bias_v}
    for row, (slot, lo, hi) in enumerate(zip(slots, bounds, bounds[1:])):
        # Guard before touching invalid per-row metadata, including positive padding slots.
        if slot == pad_slot_id or lo == hi:
            continue
        short = short_prefill_mask is not None and bool(short_prefill_mask[row])
        if short:
            # Short prefill: accepted is not read and the draft caches are neither replayed nor rewritten.
            real_len = hi - lo - int(num_pad_tokens[row])
            out[0, lo + real_len : hi].zero_()
            if real_len == 0:
                continue
            initial = bool(has_initial_state[row])
            state = (
                recurrent_state[slot].float().clone()
                if initial
                else torch.zeros_like(recurrent_state[slot], dtype=torch.float32)
            )
            history = {
                name: (
                    tensor[slot, :, :3].float().clone()
                    if initial
                    else torch.zeros_like(tensor[slot, :, :3], dtype=torch.float32)
                )
                for name, tensor in histories.items()
            }
            checkpoints = {}
            if ckpt_positions is not None:
                a, b = int(cu_ckpt_num[row]), int(cu_ckpt_num[row + 1])
                for j in range(a, b):
                    checkpoints[int(ckpt_positions[j])] = int(ckpt_slots[j])
            for j in range(real_len):
                token = lo + j
                query, key, value, decay, bet, _ = conv_gate_token_torch(
                    token,
                    history,
                    inputs,
                    weights,
                    biases,
                    g,
                    beta,
                    A_log,
                    dt_bias,
                    lower_bound,
                )
                state = recurrent_step(state, key, value, decay, bet)
                raw_output = (state * (query * D**-0.5)[:, None, :]).sum(-1)
                output_gate = None if onorm_g is None else onorm_g[0, token]
                out[0, token] = _onorm(
                    raw_output, output_gate, onorm_weight, onorm_eps, out.dtype
                )
                if j + 1 in checkpoints:
                    dst = checkpoints[j + 1]
                    recurrent_state[dst].copy_(state)
                    for name, window in history.items():
                        histories[name][dst, :, :3].copy_(window)
            # Commit the SSM state and conv history of the last real token.
            recurrent_state[slot].copy_(state)
            for name, window in history.items():
                histories[name][slot, :, :3].copy_(window)
        else:
            # Ordinary decode: the short-prefill padding / init / checkpoint metadata is ignored.
            fresh = min(hi - lo, num_spec + 1)
            accepted = int(num_accepted_tokens[row])
            history = {
                name: tensor[slot, :, :3].float().clone()
                for name, tensor in histories.items()
            }
            state = recurrent_state[slot].float().clone()
            # Replay the accepted old cache entries first, advancing the conv history.
            for j in range(accepted):
                key = kg_cache[slot, j, 0].reshape(HV, D).float()
                decay = kg_cache[slot, j, 1].reshape(HV, D).float()
                value = v_cache[slot, j].reshape(HV, Dv).float()
                state = recurrent_step(
                    state, key, value, decay, beta_cache[slot, j].float()
                )
                raw = {
                    "q": conv_spec_cache_qk[slot, j, 0],
                    "k": conv_spec_cache_qk[slot, j, 1],
                    "v": conv_spec_cache_v[slot, j],
                }
                for name in history:
                    history[name] = torch.cat(
                        (history[name][:, 1:], raw[name].float()[:, None]), -1
                    )
            # Every fresh token updates the local state; only the bonus token writes the pool.
            for j in range(fresh):
                token = lo + j
                query, key, value, decay, bet, raw = conv_gate_token_torch(
                    token,
                    history,
                    inputs,
                    weights,
                    biases,
                    g,
                    beta,
                    A_log,
                    dt_bias,
                    lower_bound,
                )
                state = recurrent_step(state, key, value, decay, bet)
                raw_output = (state * (query * D**-0.5)[:, None, :]).sum(-1)
                output_gate = None if onorm_g is None else onorm_g[0, token]
                out[0, token] = _onorm(
                    raw_output, output_gate, onorm_weight, onorm_eps, out.dtype
                )
                if j == 0:
                    recurrent_state[slot].copy_(state)
                    for name, window in history.items():
                        histories[name][slot, :, :3].copy_(window)
                else:
                    d = j - 1
                    conv_spec_cache_qk[slot, d, 0].copy_(raw["q"])
                    conv_spec_cache_qk[slot, d, 1].copy_(raw["k"])
                    conv_spec_cache_v[slot, d].copy_(raw["v"])
                    kg_cache[slot, d, 0].copy_(key.flatten())
                    kg_cache[slot, d, 1].copy_(decay.flatten())
                    v_cache[slot, d].copy_(value.flatten())
                    beta_cache[slot, d].copy_(bet)
    return out, recurrent_state


def make_example(
    num_spec=3, *, device="cpu", heads=2, kd=64, vd=128, dtype=torch.bfloat16
):
    """Example inputs: one request per accepted value, plus one padding slot."""
    torch.manual_seed(231 + num_spec)
    n, width = num_spec + 2, 4
    p, total = n + 2, n * (num_spec + 1)

    def rand(*shape, dt=dtype):
        return torch.randn(*shape, device=device, dtype=dt)

    state = rand(p, heads, vd, kd, dt=torch.float32) * 0.1
    kw = {
        "x_q": rand(1, total, heads, kd),
        "x_k": rand(1, total, heads, kd),
        "x_v": rand(1, total, heads, vd),
        "w_q": rand(heads * kd, width, dt=torch.float32) * 0.2,
        "w_k": rand(heads * kd, width, dt=torch.float32) * 0.2,
        "w_v": rand(heads * vd, width, dt=torch.float32) * 0.2,
        "cs_q": rand(p, width - 1, heads * kd).transpose(1, 2),
        "cs_k": rand(p, width - 1, heads * kd).transpose(1, 2),
        "cs_v": rand(p, width - 1, heads * vd).transpose(1, 2),
        "g": rand(1, total, heads, kd),
        "beta": rand(1, total, heads),
        "A_log": torch.zeros(heads, device=device),
        "dt_bias": torch.zeros(heads * kd, device=device),
        "recurrent_state": state,
        "ssm_state_indices": torch.tensor(
            list(range(num_spec + 1)) + [p - 1], device=device
        ),
        "cu_seqlens": torch.arange(n + 1, device=device) * (num_spec + 1),
        "num_spec": num_spec,
        "num_accepted_tokens": torch.tensor(
            list(range(num_spec + 1)) + [0], device=device
        ),
        "pad_slot_id": p - 1,
        "conv_spec_cache_qk": rand(p, num_spec, 2, heads * kd),
        "conv_spec_cache_v": rand(p, num_spec, heads * vd),
        "kg_cache": rand(p, num_spec, 2, heads * kd, dt=torch.float16),
        "v_cache": rand(p, num_spec, heads * vd),
        "beta_cache": rand(p, num_spec, heads, dt=torch.float16).sigmoid(),
        "onorm_g": rand(1, total, heads, vd),
        "onorm_weight": torch.ones(vd, device=device),
        "out": torch.zeros(1, total, heads, vd, dtype=dtype, device=device),
        "transposed_weight": False,
        "onorm_eps": 1e-5,
        "bias_q": None,
        "bias_k": None,
        "bias_v": None,
        "lower_bound": -5.0,
        "use_beta_sigmoid_in_kernel": True,
    }
    key = kw["kg_cache"][:, :, 0].reshape(p, num_spec, heads, kd).float()
    key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
    kw["kg_cache"][:, :, 0] = key.flatten(-2)
    kw["kg_cache"][:, :, 1] = -kw["kg_cache"][:, :, 1].abs()
    return kw


def make_mixed_example(num_spec=3, *, device="cpu", heads=2):
    """Example inputs mixing ordinary, cold short, warm short, all-padding and pad-slot rows."""
    kw = make_example(num_spec, device=device, heads=heads)
    n = len(kw["ssm_state_indices"])
    kw.update(
        short_prefill_mask=torch.zeros(n, device=device, dtype=torch.bool),
        num_pad_tokens=torch.zeros(n, device=device, dtype=torch.int32),
        has_initial_state=torch.ones(n, device=device, dtype=torch.bool),
        ckpt_positions=torch.tensor([2], device=device, dtype=torch.int32),
        ckpt_slots=torch.tensor([n], device=device, dtype=torch.int32),
        cu_ckpt_num=torch.tensor(
            [0, 0] + [1] * (n - 1), device=device, dtype=torch.int32
        ),
    )
    kw["short_prefill_mask"][1:4] = True
    kw["has_initial_state"][1] = False
    kw["num_pad_tokens"][1:3] = 1
    kw["num_pad_tokens"][3] = num_spec + 1
    kw["num_accepted_tokens"][1:4] = -999  # short rows must not consume accepted
    for name in ("recurrent_state", "cs_q", "cs_k", "cs_v"):
        kw[name][1].fill_(float("nan"))
    return kw


def _demo(device, specs):
    for spec in specs:
        for mixed in (False, True):
            kw = (make_mixed_example if mixed else make_example)(spec, device=device)
            returned = fused_conv_recurrent_kda_mtp(**kw)
            print(
                f"Example MTP={spec}, mixed_short={mixed}: output shape={tuple(returned[0].shape)}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-spec", type=int, choices=(3, 7), default=None)
    args = parser.parse_args()
    if args.device == "cpu":
        torch.set_num_threads(1)
    _demo(args.device, (3, 7) if args.num_spec is None else (args.num_spec,))

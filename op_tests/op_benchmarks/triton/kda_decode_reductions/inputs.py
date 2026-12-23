# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

import math
import statistics

import torch
from torch.autograd import DeviceType

from kda_decode_recurrent_torch import (
    POOL_NAMES,
    fused_conv_recurrent_kda_mtp,
)

ERR_LIMIT = 2e-2


# ------------------------------------------------------------------ inputs
def make_bench_inputs(batch, spec):
    fresh = 1 if spec == 0 else spec + 1
    accepted = 0 if spec == 0 else spec
    num_spec = max(spec, 1)
    window = fresh
    h = hv = 64
    k, v = 64, 128
    p = batch + 1
    total = batch * window
    dtype = torch.bfloat16
    device = "cuda"

    def rand(*shape, dt=dtype):
        return torch.randn(*shape, device=device, dtype=dt)

    state = rand(p, hv, v, k, dt=torch.float32) * 0.1
    kw = {
        "x_q": rand(1, total, h, k),
        "x_k": rand(1, total, h, k),
        "x_v": rand(1, total, hv, v),
        "w_q": rand(hv * k, 4, dt=torch.float32) * 0.2,
        "w_k": rand(hv * k, 4, dt=torch.float32) * 0.2,
        "w_v": rand(hv * v, 4, dt=torch.float32) * 0.2,
        "bias_q": None,
        "bias_k": None,
        "bias_v": None,
        "cs_q": rand(p, 3, hv * k).transpose(1, 2),
        "cs_k": rand(p, 3, hv * k).transpose(1, 2),
        "cs_v": rand(p, 3, hv * v).transpose(1, 2),
        "g": rand(1, total, hv, k),
        "beta": rand(1, total, hv),
        "A_log": torch.zeros(hv, device=device),
        "dt_bias": torch.zeros(hv * k, device=device),
        "recurrent_state": state,
        "ssm_state_indices": torch.arange(batch, device=device, dtype=torch.int32),
        "cu_seqlens": torch.arange(batch + 1, device=device, dtype=torch.int32)
        * window,
        "num_spec": num_spec,
        "num_accepted_tokens": torch.full(
            (batch,), accepted, device=device, dtype=torch.int32
        ),
        "pad_slot_id": p - 1,
        "conv_spec_cache_qk": rand(p, num_spec, 2, hv * k),
        "conv_spec_cache_v": rand(p, num_spec, hv * v),
        "kg_cache": rand(p, num_spec, 2, hv * k, dt=torch.float16),
        "v_cache": rand(p, num_spec, hv * v),
        "beta_cache": torch.rand(p, num_spec, hv, device=device, dtype=torch.float16),
        "onorm_g": rand(1, total, hv, v),
        "onorm_weight": torch.ones(v, device=device),
        "out": torch.zeros(1, total, hv, v, dtype=dtype, device=device),
        "lower_bound": -5.0,
        "use_beta_sigmoid_in_kernel": True,
        "onorm_eps": 1e-5,
        "transposed_weight": False,
    }
    key = kw["kg_cache"][:, :, 0].float()
    key = key * torch.rsqrt(key.square().sum(-1, keepdim=True) + 1e-6)
    kw["kg_cache"][:, :, 0] = key
    kw["kg_cache"][:, :, 1] = -kw["kg_cache"][:, :, 1].abs()
    return kw


def _clone(kw):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in kw.items()}


def _max_abs(a, b):
    d = (a.float() - b.float()).abs()
    return 0.0 if d.numel() == 0 else float(d.max())


def _set_bytes(kw):
    """Device bytes of one input set."""
    return sum(v.nbytes for v in kw.values() if torch.is_tensor(v))


def num_rotate_sets(kw, num_iters):
    """Number of input sets to rotate through, chosen as in aiter's `perftest`."""
    device = torch.cuda.current_device()
    l2 = getattr(torch.cuda.get_device_properties(device), "L2_cache_size", 4096 * 1024)
    free = torch.cuda.mem_get_info(device)[0]
    cache_size = max(min(l2 * 64 * 128, free * 0.9), 0)
    return max(1, min(math.ceil(cache_size / max(_set_bytes(kw), 1)), num_iters))


def _kernels_per_call(names, num_iters):
    """Length of the kernel sequence that one call launches."""
    if len(names) % num_iters == 0:
        return len(names) // num_iters
    for period in range(1, min(20, len(names) // 2 + 1)):
        usable = len(names) // period * period
        if all(names[i] == names[i % period] for i in range(usable)):
            return period
    raise RuntimeError("profiler trace has no repeating kernel pattern")


def trace_us(prof, num_iters):
    """Mean device time of one call, from a profiler trace of `num_iters` calls."""
    events = [e for e in prof.events() if e.device_type == DeviceType.CUDA]
    events.sort(key=lambda e: e.time_range.start)
    period = _kernels_per_call([e.name for e in events], num_iters)
    calls = len(events) // period
    per_call = [
        sum(e.self_device_time_total for e in events[c * period : (c + 1) * period])
        for c in range(calls)
    ]
    per_call = per_call[1:]  # the first call is a warm-up
    if len(per_call) > 30:
        q1, _, q3 = statistics.quantiles(per_call, n=4, method="inclusive")
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        per_call = [x for x in per_call if low <= x <= high]
    return statistics.fmean(per_call)

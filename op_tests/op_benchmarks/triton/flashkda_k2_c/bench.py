# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Reproduce the standalone FlashKDA K2_C comparison on ROCm/aiter 939889a."""

import hashlib
import importlib.util
import inspect
import math
import random
import sys
import tempfile
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx950.kimi_delta_attn import flash_kda_k2 as k2
from aiter.ops.triton._triton_kernels.kimi_delta_attn import flash_kda as fk
from aiter.test_common import run_iters_rotate


# Keep the complete original rotation, including the two extra controls.
CASES = (
    "Base A B AB Wave3 Wave3_AB Copy304 Copy304_A Copy304_B Copy304_AB "
    "Copy304_Wave3 Copy304_Wave3_AB NtStore"
).split()
SEED, COPIES, ROUNDS, WARMUP, REPEAT = 1800, 8, 26, 16, 64
IO_BYTES = 728 * 1024**2
SOURCE_SHA256 = "ca4efe6688453ffa25804fd8139f209c2f030b68cc484ece440ced6378f607aa"


def variant(source, name, folder):
    """Apply only the selected source changes in a temporary module."""
    if name == "Base":
        return k2.k2_c_gluon
    flags = name.split("_")
    fence = next((s for s in flags if s in ("A", "B", "AB")), "")
    second = "            _issue_chunk(*nxt, 0, H, V, C, True, 2)"
    if fence:
        imp = "from triton.experimental import gluon"
        hint = "from triton.experimental.gluon.language.amd.hint import sched_barrier"
        source = source.replace(imp, imp + "\n" + hint, 1)
        if "A" in fence:
            source = source.replace(second, "            sched_barrier()\n" + second)
        if "B" in fence:
            pos = source.rindex(
                "        kr_a = gl.amd.cdna4.async_copy.load_shared_relaxed("
            )
            source = source[:pos] + "        sched_barrier()\n" + source[pos:]
    if "Copy304" in flags:
        for old, new in ((1, 3), (2, 0)):
            call = "_issue_chunk(*nxt, 0, H, V, C, True, {})"
            source = source.replace(call.format(old), call.format(new))
    path = folder / f"src_{name}.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.k2_c_gluon


def capture(seed):
    """Use the inputs from bench_flash_kda._make_inputs and record the launch."""
    torch.manual_seed(seed)
    shape = (1, 8192, 64)
    q, k, v, g = (
        torch.randn(*shape, 128, device="cuda", dtype=torch.bfloat16) for _ in range(4)
    )
    kwargs = {}
    grid = (512,)

    class Capture:
        def __getitem__(self, actual_grid):
            if tuple(actual_grid) != grid:
                raise RuntimeError(f"Expected {grid}, got {actual_grid}")

            def launch(**args):
                kwargs.update(args)
                return k2.k2_c_gluon[grid](**args)

            return launch

    with patch.object(k2, "k2_c_fast", Capture()):
        fk.flash_kda_fwd(
            q=q,
            k=k,
            v=v,
            g=g * 0.1,
            beta=torch.randn(*shape, device="cuda", dtype=torch.float32),
            A_log=torch.randn(64, device="cuda", dtype=torch.float32).abs() * 0.5,
            dt_bias=torch.randn(64 * 128, device="cuda", dtype=torch.float32) * 0.1,
            scale=1.0 / math.sqrt(128),
            lower_bound=-5.0,
        )
    if not kwargs or kwargs["seg_nchunks"].tolist() != [64] * 4:
        raise RuntimeError("Expected Gluon K2_C with four 64-chunk segments")
    gold = [kwargs[key].clone() for key in ("out", "h_in")]
    data = {key: x.clone() if torch.is_tensor(x) else x for key, x in kwargs.items()}
    data["sflags"].zero_()
    return data, gold


def prepare(kernel, name, copies, epochs):
    options = dict(
        waves_per_eu=3 if "Wave3" in name else 2,
        CM_OUT=".cs" if name == "NtStore" else "",
    )
    first = dict(copies[0][0], **options, xepoch=next(epochs))
    compiled = kernel[(512,)](**first)
    run = compiled[(512, 1, 1)]
    pos = kernel.arg_names.index("xepoch")
    signature = inspect.signature(kernel.fn)

    def launch(args):
        # Scan and compute CTAs must never see a ready flag from an older launch.
        args[pos] = next(epochs)
        run(*args)

    rotation = []
    for data, gold in copies:
        params = dict(data, **options)
        inputs = {k: params[k] for k in kernel.arg_names if k in params}
        bound = signature.bind(**inputs)
        bound.apply_defaults()
        args = [bound.arguments[k] for k in kernel.arg_names]
        data["out"].fill_(float("nan"))
        data["h_in"].fill_(float("nan"))
        launch(args)
        for key, ref in zip(("out", "h_in"), gold):
            if not torch.equal(data[key].view(torch.uint8), ref.view(torch.uint8)):
                raise RuntimeError(f"{name}: {key} differs from the original kernel")
        rotation.append(((args,), {}))
    return launch, rotation, compiled.n_regs


def time_round(launch, rotation):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(REPEAT + 1)]
    run_iters_rotate(WARMUP, launch, rotation)
    torch.cuda.synchronize()
    pending = iter(events[1:])

    def timed(args):
        launch(args)
        next(pending).record()

    events[0].record()
    run_iters_rotate(REPEAT, timed, rotation)
    torch.cuda.synchronize()
    return median(a.elapsed_time(b) * 1000 for a, b in zip(events, events[1:]))


def main():
    source = Path(k2.__file__).read_text()
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        raise RuntimeError("Expected flash_kda_k2.py from ROCm/aiter commit 939889a")
    gluon = fk.AITER_FDA_USE_GLUON_K1 and fk.AITER_FDA_USE_GLUON_K2
    if fk.DEVICE_ARCH != "gfx950" or not gluon:
        raise RuntimeError("Expected gfx950 with both Gluon kernels enabled")
    print(f"gfx950 | torch {torch.__version__} | triton {triton.__version__}")
    # Keep all xepoch pointers 16-byte aligned without allocating in the timed loop.
    count = len(CASES) * (1 + COPIES + ROUNDS * (WARMUP + REPEAT))
    storage = torch.arange(4, 4 + 4 * count, device="cuda", dtype=torch.int32)
    epochs = iter(storage.view(-1, 4)[:, :1].unbind())
    copies = [capture(SEED + i) for i in range(COPIES)]
    with tempfile.TemporaryDirectory() as folder:
        jobs = {}
        for name in CASES:
            kernel = variant(source, name, Path(folder))
            jobs[name] = prepare(kernel, name, copies, epochs)
        order = CASES.copy()
        random.Random(SEED).shuffle(order)
        times = {name: [] for name in CASES}
        for r in range(ROUNDS):
            j = r // 2 % len(order)
            sequence = order[j:] + order[:j]
            if r % 2:
                sequence.reverse()
            for name in sequence:
                launch, rotation, _ = jobs[name]
                times[name].append(time_round(launch, rotation))

    print(
        f"{'K2_C':22} {'VGPR':>5} {'us':>10} {'TB/s':>8} "
        f"{'paired drop':>13} {'wins':>7}"
    )
    for name, samples in times.items():
        us = median(samples)
        ratios = [t / b for t, b in zip(samples, times["Base"])]
        drop = f"{1 - median(ratios):.2%}" if name != "Base" else "-"
        wins = f"{sum(x < 1 for x in ratios)}/{ROUNDS}" if name != "Base" else "-"
        bw = IO_BYTES / us / 1e6
        print(f"{name:22} {jobs[name][2]:5} {us:10.3f} {bw:8.3f} {drop:>13} {wins:>7}")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Time FlashKDA K2_C with and without Copy304, and show where its barriers end up.

usage: bench.py [VERSION ...]    (default: Base Copy304; the first one is the reference)

  Base     the upstream kernel
  Copy304  copy kr and inv together with gt and kd
  Drop3    Base without the third s_barrier of the main loop
  Move4    Base with the fourth s_barrier in front of the copy of v
Drop3 and Move4 only show where the time goes. "_" joins two of them: Move4_Drop3.
Every version must match the upstream output byte for byte before it is timed.
"""

import hashlib
import importlib.util
import inspect
import math
import random
import re
import sys
import tempfile
from itertools import pairwise
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch
import triton

from aiter.ops.triton._gluon_kernels.gfx950.kimi_delta_attn import flash_kda_k2 as k2
from aiter.ops.triton._triton_kernels.kimi_delta_attn import flash_kda as fk
from aiter.test_common import run_iters_rotate

SEED, COPIES, ROUNDS, WARMUP, REPEAT = 1800, 8, 26, 16, 64
IO_BYTES = 728 * 1024**2
SOURCE_SHA256 = "ca4efe6688453ffa25804fd8139f209c2f030b68cc484ece440ced6378f607aa"

COPY = "            _issue_chunk(*nxt, 0, H, V, C, True, {})\n"
EDITS = {
    "Copy304": (
        (COPY.format(1), COPY.format(3)),
        ("        if not NORM:\n" + COPY.format(2), ""),
    ),
    # Triton then adds none after v
    "Move4": ((COPY.format(12), "            gl.barrier()\n" + COPY.format(12)),),
}


def main_loop(lines, label, branch):
    """The smallest loop with 28 MFMAs, as line numbers of the LLVM IR or the assembly."""
    at = {m[1]: i for i, x in enumerate(lines) if (m := re.match(label, x))}
    jumps = ((at.get(t, i), i) for i, x in enumerate(lines) for t in branch.findall(x))
    loops = [r for r in jumps if sum("mfma" in x for x in lines[slice(*r)]) >= 28]
    return min(loops, key=lambda r: r[1] - r[0])


def drop_barrier(n):
    """A Triton compile hook that deletes the n-th s_barrier of the main loop."""

    def edit(ir):
        lines = ir.split("\n")
        a, b = main_loop(lines, r"([\w.]+):", re.compile(r"label %([\w.]+)"))
        at = [i for i in range(a, b) if "@llvm.amdgcn.s.barrier()" in lines[i]]
        if len(at) >= n:  # Tritons that add no barriers leave only the one at the head
            del lines[at[n - 1] - 1 : at[n - 1] + 2]  # with the fences around it
        return "\n".join(lines)

    def hook(backend=None, stages=None, *_):
        if stages is None:
            return f"drop{n}", f"drop{n}"  # goes into Triton's cache key
        compile_ir = stages["amdgcn"]
        stages["amdgcn"] = lambda ir, metadata: compile_ir(edit(ir), metadata)

    return hook


def variant(source, name, folder):
    """The kernel with the edits of one version, and the compile hook it needs."""
    hook = None
    head, define, body = source.partition("def k2_c_gluon(")
    for flag in name.split("_"):
        if flag.startswith("Drop"):
            hook = drop_barrier(int(flag[4:]))
        elif flag != "Base":
            for old, new in EDITS[flag]:
                if body.count(old) != 1:
                    raise RuntimeError(f"{flag}: K2_C no longer has the line {old!r}")
                body = body.replace(old, new)
    path = folder / f"src_{name}.py"
    path.write_text(head + define + body)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.k2_c_gluon, hook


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


def prepare(kernel, hook, name, copies, epochs):
    with patch.object(triton.knobs.runtime, "add_stages_inspection_hook", hook):
        compiled = kernel[(512,)](**dict(copies[0][0], xepoch=next(epochs)))
    run = compiled[(512, 1, 1)]
    pos = kernel.arg_names.index("xepoch")
    signature = inspect.signature(kernel.fn)

    def launch(args):
        # Scan and compute CTAs must never see a ready flag from an older launch.
        args[pos] = next(epochs)
        run(*args)

    rotation = []
    for data, gold in copies:
        inputs = {k: data[k] for k in kernel.arg_names if k in data}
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
    return launch, rotation, compiled


def time_us(launch, rotation):
    """Median of 64 launches in a row."""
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
    return median(a.elapsed_time(b) * 1000 for a, b in pairwise(events))


def measure(jobs):
    """All versions in every round, each round in another order."""
    order = list(jobs)
    random.Random(SEED).shuffle(order)
    times = {name: [] for name in jobs}
    for r in range(ROUNDS):
        j = r // 2 % len(order)
        sequence = order[j:] + order[:j]
        if r % 2:
            sequence.reverse()
        for name in sequence:
            launch, rotation, _ = jobs[name]
            times[name].append(time_us(launch, rotation))
    return times


def loop_order(asm):
    """One iteration of the compiled main loop, in one line."""
    lines = asm.split("\n")
    jump = re.compile(r"^\s+s_c?branch\w*\s+(\.LBB\w+)")
    a, b = main_loop(lines, r"(\.LBB\w+):", jump)
    # LLVM keeps the copies in source order.
    copies = iter(["gt", "kd", "kr", "inv", "v", "qd", "mqk"])
    order, reads, mfmas = [], 0, 0
    for op in (x.split()[0] for x in lines[a:b] if x.strip()):
        reads += op.startswith("ds_read")
        mfmas += op.startswith("v_mfma")
        if op == "s_barrier" or op.startswith("buffer_"):
            order += [f"{n}{c}" for n, c in ((reads, "r"), (mfmas, "M")) if n]
            reads = mfmas = 0
            if op == "s_barrier":
                order.append("|")
            else:
                order.append("W" if op.startswith("buffer_store") else next(copies))
    order += [f"{n}{c}" for n, c in ((reads, "r"), (mfmas, "M")) if n]
    return " ".join(order)


def main():
    cases = sys.argv[1:] or ["Base", "Copy304"]
    source = Path(k2.__file__).read_text()
    if hashlib.sha256(source.encode()).hexdigest() != SOURCE_SHA256:
        print("note: flash_kda_k2.py is not the one from ROCm/aiter 939889a")
    gluon = fk.AITER_FDA_USE_GLUON_K1 and fk.AITER_FDA_USE_GLUON_K2
    if fk.DEVICE_ARCH != "gfx950" or not gluon:
        raise RuntimeError("Expected gfx950 with both Gluon kernels enabled")
    print(f"gfx950 | torch {torch.__version__} | triton {triton.__version__}")
    # Keep all xepoch pointers 16-byte aligned without allocating in the timed loop.
    count = len(cases) * (1 + COPIES + ROUNDS * (WARMUP + REPEAT))
    storage = torch.arange(4, 4 + 4 * count, device="cuda", dtype=torch.int32)
    epochs = iter(storage.view(-1, 4)[:, :1].unbind())
    copies = [capture(SEED + i) for i in range(COPIES)]
    with tempfile.TemporaryDirectory() as folder:
        jobs = {}
        for name in cases:
            kernel, hook = variant(source, name, Path(folder))
            jobs[name] = prepare(kernel, hook, name, copies, epochs)
        times = measure(jobs)

    print(f"\n{'K2_C':12} {'us':>8} {'TB/s':>7} {'faster':>7} {'VGPR':>5}")
    for name in cases:
        us = median(times[name])
        gain = 1 - median(t / b for t, b in zip(times[name], times[cases[0]]))
        print(
            f"{name:12} {us:8.2f} {IO_BYTES / us / 1e6:7.3f} {gain:7.1%} "
            f"{jobs[name][2].n_regs:5}"
        )
    print("\nMain loop: | s_barrier, 5r five LDS reads, 5M five MFMAs, W output store")
    for name in cases:
        print(f"{name:12} {loop_order(jobs[name][2].asm['amdgcn'])}")


if __name__ == "__main__":
    main()

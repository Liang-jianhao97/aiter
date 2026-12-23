# SPDX-License-Identifier: MIT
"""Compare two compilations of the same Gluon output kernel on gfx950."""

import argparse
import copy
import math
import statistics
from collections import Counter
from pathlib import Path

import torch
import triton
from aiter.test_common import run_perftest
from triton.backends.amd.compiler import HIPBackend, HIPOptions

from kernel import chunk_gla_fwd_kernel_o_gluon

T, K, V, BT = 8192, 128, 128, 64
# Number of 64-token chunks per CTA for the four dispatch configurations.
CHUNKS = {32: 1, 64: 32, 96: 32, 128: 64}
MFMA = "call <4 x float> @llvm.amdgcn.mfma.f32.16x16x32.bf16("
BARRIER = "  call void @llvm.amdgcn.sched.barrier(i32 0)"


def wide_ir(llir, persistent):
    """Bracket the preparation between MFMA groups 2 and 3 in each static body."""
    lines = llir.splitlines()
    calls = [i for i, line in enumerate(lines) if MFMA in line]
    expected = 96 if persistent else 48
    if len(calls) != expected or "@llvm.amdgcn.sched.barrier" in llir:
        raise RuntimeError(
            f"Expected {expected} MFMA calls and no scheduling barriers. Check Triton version."
        )
    # Insert back to front to keep all original line indices valid.
    for offset in reversed(range(0, expected, 48)):
        start = calls[offset + 31] + 1
        end = calls[offset + 32]
        if not any("fmul " in line for line in lines[start:end]):
            raise RuntimeError("Missing scale operation between the two MFMA groups.")
        if persistent and offset == 0:
            region = "\n".join(lines[start:end])
            load = "@llvm.amdgcn.raw.ptr.buffer.load."
            if region.count(load + "v4f32") != 8 or region.count(load + "v4i32") != 2:
                raise RuntimeError(
                    "Expected the next eight g and two A loads in the preparation region."
                )
        lines.insert(end, BARRIER)
        lines.insert(start, BARRIER)
    smem = next(i for i, line in enumerate(lines) if line.startswith("@global_smem ="))
    lines.insert(smem + 1, "declare void @llvm.amdgcn.sched.barrier(i32 immarg)")
    return "\n".join(lines) + "\n"


def compile_wide(base, persistent):
    """Reuse Triton's launcher and ABI, but load a distinct HSACO and module."""
    ir = wide_ir(base.asm["llir"], persistent)
    options = HIPOptions(arch="gfx950")
    isa = HIPBackend.make_amdgcn(ir, {}, options)
    binary = HIPBackend.make_hsaco(isa, {}, options)
    wide = copy.copy(base)
    wide.module = wide.function = wide._module_pid = wide._run = None
    wide.kernel = binary
    wide.asm = dict(base.asm, llir=ir, amdgcn=isa, hsaco=binary)
    return wide


def describe(name, kernel, heads, dump_dir):
    asm = kernel.asm["amdgcn"]
    if dump_dir:
        dump_dir.mkdir(parents=True, exist_ok=True)
        for ext in ("llir", "amdgcn"):
            (dump_dir / f"h{heads}-{name}.{ext}").write_text(kernel.asm[ext])
    print(
        f"  {name}: VGPR={kernel.n_regs}, spills={kernel.n_spills}, LDS={kernel.metadata.shared} B"
    )
    if CHUNKS[heads] == 1:
        return
    # Count earlier MFMAs for each register load. Exclude direct-to-LDS copies.
    loop = asm.split(".LBB0_1:", 1)[-1].split("s_cbranch", 1)[0]
    count = 0
    positions = Counter()
    for line in loop.splitlines():
        op = line.strip()
        if op.startswith("v_mfma_"):
            count += 1
        if op.startswith("buffer_load_dwordx4 v[") and "lds" not in op:
            positions[count] += 1
    if count != 48 or sum(positions.values()) != 10:
        raise RuntimeError("Unexpected main loop. Inspect --dump-dir before using these results.")
    print(f"    next A/g loads by preceding MFMA count: {dict(positions)}")


def make_inputs(heads):
    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, dtype=dtype, device="cuda")

    q = rand(1, T, heads, K)
    v = rand(1, T, heads, V)
    g = rand(1, T, heads, K, dtype=torch.float32) * 0.2
    h = rand(1, T // BT, heads, K, V) * 0.1
    a = rand(1, T, heads, BT) * 0.1
    return q, v, g, h, torch.empty_like(v), a


def check(tensors, baseline, wide):
    q, v, g, h, out, a = tensors

    def chunks(x):
        return x.view(T // BT, BT, q.size(2), -1).transpose(1, 2)

    # Match the BF16 MFMA operands and the FP32 accumulator in the kernel.
    qg = chunks((q.float() * torch.exp2(g)).bfloat16())
    ref = (qg.float() @ h[0].float()) * (K**-0.5)
    ref += chunks(a).tril().float() @ chunks(v).float()
    ref = ref.transpose(1, 2).reshape_as(out).bfloat16()
    out.fill_(float("nan"))
    baseline(*tensors)
    torch.testing.assert_close(out, ref, atol=0.035, rtol=0.01)
    saved = out.clone()
    out.fill_(float("nan"))
    wide(*tensors)
    if not torch.equal(out.view(torch.int16), saved.view(torch.int16)):
        raise AssertionError("wideIR differs from the baseline at the bit level.")
    print("  PASS: PyTorch reference and bitwise baseline/wideIR comparison")


def benchmark(heads, args):
    torch.manual_seed(123)
    tensors = make_inputs(heads)
    nbytes = sum(t.nbytes for t in tensors)
    chunks = CHUNKS[heads]
    grid = (T // (BT * chunks), heads, 1)
    persistent = chunks > 1
    cache = ".cg" if persistent else ".cs"
    params = (
        K**-0.5,
        T,
        heads,
        heads,
        K,
        V,
        BT,
        chunks * BT,
        64,
        V,
        True,
        False,
        2 if persistent else 1,
        cache,
        cache,
    )
    print(f"H={heads}, grid={grid}, logical bytes={nbytes}")
    base = chunk_gla_fwd_kernel_o_gluon[grid](*tensors, *params, False, num_warps=4)
    wide = compile_wide(base, persistent)

    def launcher(kernel):
        run = kernel[grid]

        def launch(*buffers):
            run(*buffers, *params, False)

        return launch

    runners = {"base": launcher(base), "wideIR": launcher(wide)}
    for name, kernel in zip(runners, (base, wide)):
        describe(name, kernel, heads, args.dump_dir)
    check(tensors, runners["base"], runners["wideIR"])
    if args.check_source:
        # Only verify the source equivalent. The timed pair remains baseline vs LLIR.
        saved = tensors[4].clone()
        tensors[4].fill_(float("nan"))
        source = chunk_gla_fwd_kernel_o_gluon[grid](*tensors, *params, True, num_warps=4)
        describe("source", source, heads, args.dump_dir)
        expected = 4 if persistent else 2
        if source.asm["llir"].count("call void @llvm.amdgcn.sched.barrier(i32 0)") != expected:
            raise RuntimeError("Unexpected number of Gluon scheduling barriers.")
        if not torch.equal(saved.view(torch.int16), tensors[4].view(torch.int16)):
            raise AssertionError("Source barriers changed the output.")
        print(f"  PASS: source version, {expected} scheduling barriers, bitwise match")
        del saved
    torch.cuda.synchronize()
    samples = {name: [] for name in runners}
    for r in range(args.rounds):
        # Pass all six buffers positionally so AITER rotates inputs AND output.
        order = list(runners) if r % 2 == 0 else list(reversed(runners))
        for name in order:
            _, us = run_perftest(
                runners[name],
                *tensors,
                num_warmup=25,
                num_iters=101,
                num_rotate_args=8,
                testGraph=False,
            )
            if not math.isfinite(us) or us <= 0:
                raise RuntimeError("No valid GPU timing from the AITER profiler.")
            samples[name].append(float(us))
        print(
            f"  round {r + 1} ({order[0]} first): "
            + ", ".join(f"{name}={values[-1]:.4f} us" for name, values in samples.items())
        )
    b = statistics.median(samples["base"])
    w = statistics.median(samples["wideIR"])
    print(
        f"H={heads}: {b:.4f} -> {w:.4f} us, {nbytes / b / 1000:.2f} -> {nbytes / w / 1000:.2f} GB/s, "
        f"speedup={(b / w - 1) * 100:+.2f}%, latency reduction={(1 - w / b) * 100:+.2f}%"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", nargs="+", type=int, choices=CHUNKS, default=[64])
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument(
        "--check-source", action="store_true", help="Verify Gluon barriers outside the timed runs."
    )
    parser.add_argument(
        "--dump-dir", type=Path, help="Write LLIR and AMDGCN assembly for each variant."
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    device = torch.cuda.get_device_properties(0)
    if not getattr(device, "gcnArchName", "").startswith("gfx950:"):
        parser.error("This benchmark requires a gfx950 GPU.")
    print(
        f"{device.gcnArchName}, {device.multi_processor_count} CUs, torch {torch.__version__}, "
        f"Triton {triton.__version__}"
    )
    for heads in args.heads:
        benchmark(heads, args)

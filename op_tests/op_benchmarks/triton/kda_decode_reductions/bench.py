# SPDX-License-Identifier: MIT
"""Run the eight gfx950 LLIR variants in a single process, or one for ATT."""

import argparse
import copy
import hashlib
import json
import os
import re
import statistics
import tempfile
from pathlib import Path
from types import SimpleNamespace

from rewrite import TAGS, rewrite


def build(tags, directory, mtp=7):
    # Compile exactly once through Gluon, then reuse the LLVM input and options.
    from triton.backends.amd.compiler import HIPBackend
    import kda_decode_mtp_gluon as launcher

    raw = HIPBackend.make_amdgcn
    jit = launcher._kda_mtp_gluon_kernel
    artifact = {}

    def capture(src, metadata, options):
        artifact.update(src=src, metadata=metadata.copy(), options=options)
        return raw(src, metadata, options)

    class Record:
        def __getitem__(self, grid):
            def run(*args, **kwargs):
                artifact["compiled"] = jit[grid](*args, **kwargs)
                return artifact["compiled"]

            return run

    HIPBackend.make_amdgcn = staticmethod(capture)
    launcher._kda_mtp_gluon_kernel = Record()
    try:
        fn(**T.make_bench_inputs(256, mtp))
        torch.cuda.synchronize()
    finally:
        HIPBackend.make_amdgcn = staticmethod(raw)
        launcher._kda_mtp_gluon_kernel = jit

    original = artifact["compiled"]
    # JITFunction launches the cached CompiledKernel's function pointer.
    # Retain the module owners and restore the original pointer before exit.
    handles = {"base": SimpleNamespace(function=original.function)}
    stats = {}
    for tag in tags:
        src, matches = rewrite(artifact["src"], tag)
        (directory / f"{tag}.llir").write_text(src)
        meta = artifact["metadata"].copy()
        options = artifact["options"]
        if tag == "base":
            asm = original.asm["amdgcn"]
            binary = original.kernel
        else:
            asm = raw(src, meta, options)
            binary = HIPBackend.make_hsaco(asm, meta, options)
            variant = copy.copy(original)
            variant.module = variant.function = variant._run = None
            variant.kernel = binary
            variant._init_handles()
            handles[tag] = variant
        (directory / f"{tag}.s").write_text(asm)
        (directory / f"{tag}.hsaco").write_bytes(binary)
        values = {"matches": matches, "sha256": hashlib.sha256(binary).hexdigest()}
        for key in ("NumVgprs", "TotalNumSgprs", "ScratchSize", "Occupancy"):
            m = re.search(r"; " + key + r":\s*(\d+)", asm)
            values[key] = int(m[1]) if m else None
        ops = re.findall(r"^\s+([vs]_\w+)\s", asm, re.M)
        for op in ("v_mov_b32_dpp", "v_add_f32_dpp", "v_pk_add_f32"):
            values[op] = ops.count(op)
        print(tag, values)
        stats[tag] = values
    if len({v["sha256"] for v in stats.values()}) != len(tags):
        raise RuntimeError("duplicate binaries")
    return original, handles, stats


def differences(want, got):
    out, state, pools = want
    other_out, other_state, other = got
    errs = {"out": T._max_abs(out, other_out), "state": T._max_abs(state, other_state)}
    for key in T.POOL_NAMES:
        if key != "recurrent_state":
            errs[key] = T._max_abs(pools[key], other[key])
    return errs


def check(src, original, handles):
    ref = T._clone(src)
    want, state = T.fused_conv_recurrent_kda_mtp(**ref)
    results, vs_base = {}, {}
    baseline = None
    for tag, mod in handles.items():
        original.function = mod.function
        inp = T._clone(src)
        out, got = fn(**inp)
        actual = (out, got, inp)
        errs = differences((want, state, ref), actual)
        if tag == "base":
            baseline = actual
        else:
            vs_base[tag] = differences(baseline, actual)
        print(tag, "max_abs", errs)
        if not all(err < T.ERR_LIMIT for err in errs.values()):
            raise RuntimeError(f"{tag} failed torch comparison")
        results[tag] = errs
    return results, vs_base


def measure(src, original, handles, rounds, path, *, mtp=7):
    from torch.profiler import profile, ProfilerActivity

    iterations = 101
    torch.cuda.empty_cache()
    n = T.num_rotate_sets(src, iterations)
    sets = [T._clone(src) for _ in range(n)]
    times = {tag: [] for tag in TAGS}
    print("rotation sets", n)
    for i in range(128):
        fn(**sets[i % n])
    # Balanced order. Every variant occurs once at each position in 8 rounds.
    for r in range(rounds):
        for shift in (0, 1, 7, 2, 6, 3, 5, 4):
            tag = TAGS[(r + shift) % len(TAGS)]
            original.function = handles[tag].function
            for kw in sets:
                for key in (*T.POOL_NAMES, "out"):
                    kw[key].copy_(src[key])
            for _ in range(2):
                fn(**sets[-1])
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for i in range(iterations):
                    fn(**sets[i % n])
                torch.cuda.synchronize()
            if sum("_kda_mtp_gluon_kernel" in e.name and e.device_type == T.DeviceType.CUDA
                   for e in prof.events()) != iterations:
                raise RuntimeError("incomplete profiler trace")
            us = T.trace_us(prof, iterations)
            times[tag].append(us)
            print(r + 1, tag, round(us, 3))
        path.write_text(json.dumps({"sets": n, "us": times, "mtp": mtp}, indent=2) + "\n")
    for tag, vals in times.items():
        print(tag, "median us", statistics.median(vals))


def main(args):
    import triton

    prop = torch.cuda.get_device_properties(0)
    print(prop, torch.cuda.mem_get_info(), torch.__version__, triton.__version__)
    if "gfx950" not in prop.gcnArchName:
        raise RuntimeError("only reviewed for gfx950")
    torch.manual_seed(0)
    tags = [args.trace] if args.trace else TAGS
    args.output.mkdir(parents=True, exist_ok=True)
    original, handles, stats = build(tags, args.output, args.mtp)
    try:
        if args.trace:
            original.function = handles[args.trace].function
            sets = [T.make_bench_inputs(256, args.mtp) for _ in range(2)]
            for i in range(14):
                fn(**sets[i % 2])
            torch.cuda.synchronize()
            return
        # The logical MTP length can differ from the cache capacity (0 vs 1).
        results = {
            "batch": 256, "mtp": args.mtp,
            "gpu": prop.name, "torch": torch.__version__, "triton": triton.__version__,
            "isa": stats, "errors": {}, "vs_base": {},
            "arch": prop.gcnArchName, "cu": prop.multi_processor_count, "hip": torch.version.hip,
        }
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            src = T.make_bench_inputs(256, args.mtp)
            if not (src["num_spec"] == max(1, args.mtp)
                    and (src["cu_seqlens"].diff() == args.mtp + 1).all().item()
                    and (src["num_accepted_tokens"] == args.mtp).all().item()):
                raise ValueError("Unexpected decode window")
            results["errors"][seed], results["vs_base"][seed] = check(src, original, handles)
        (args.output / "check.json").write_text(json.dumps(results, indent=2) + "\n")
        measure(src, original, handles, args.rounds, args.output / "times.json", mtp=args.mtp)
    finally:
        original.function = handles["base"].function


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mtp", type=int, choices=(0, 3, 7), default=7)
    parser.add_argument("--trace", choices=TAGS)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("run"))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        import torch
        import inputs as T
        from kda_decode_mtp_gluon import fused_conv_recurrent_kda_mtp_gluon as fn

        main(args)

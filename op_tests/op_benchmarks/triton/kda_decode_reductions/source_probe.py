# SPDX-License-Identifier: MIT
"""Run Gluon source alternatives without any LLIR edits. Run from this directory."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TAGS = ("base", "src8", "src64", "both")


def render_source(tag):
    """Build the source without importing Triton or initializing a GPU."""
    code = (ROOT / "kda_decode_mtp_gluon_kernels.py").read_text(encoding="utf-8")
    edits = {}
    if tag in ("src64", "both"):
        for x in ("yq * yq", "yk * yk", "knj", "fold_k[t - b] * q"):
            edits[f"gl.sum({x}, axis=0)"] = f"_sum64({x})"
    if tag in ("src8", "both"):
        for x in ("state * a_s[None, :]", "state * c_s[None, :]", "state * ak[None, :]",
                  "states[0] * q_s[None, :]", "states[1] * q_s[None, :]"):
            edits[f"gl.sum({x}, axis=1)"] = f"_sum8({x})"
    # Only touch call sites on the specialized ordinary path.
    head, body = code.split("def _fresh_half(", 1)
    for before, after in edits.items():
        if body.count(before) != (2 if "states[0]" in before else 1):
            raise ValueError(f"unexpected source for {before}")
        body = body.replace(before, after, 1)
    return "from source_reductions import _sum64, _sum8\n" + head + "def _fresh_half(" + body


def generate(tag, directory):
    if tag == "base":
        return M._kda_mtp_gluon_kernel
    src = directory / f"{tag}.py"
    src.write_text(render_source(tag), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"probe_{tag}", src)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module._kda_mtp_gluon_kernel


class Kernel:
    def __init__(self, jit):
        self.jit = jit

    def __getitem__(self, grid):
        def run(*args, **kwargs):
            if (grid != (64, 256) or not kwargs["VSPLIT"] or kwargs["FMAX"] != 8
                    or tuple(kwargs[k] for k in ("K", "V", "NW", "DK", "SV", "SK", "TV", "TK", "WV", "WK"))
                    != (64, 128, 2, 1, 8, 8, 8, 8, 2, 1)):
                raise ValueError(f"Unexpected layout: {grid} {kwargs}")
            self.compiled = self.jit[grid](*args, **kwargs)
            return self.compiled
        return run


def measure(src, kernels, rounds):
    from torch.profiler import profile, ProfilerActivity

    torch.cuda.empty_cache()
    count = T.num_rotate_sets(src, 101)
    sets = [T._clone(src) for _ in range(count)]
    times = {tag: [] for tag in TAGS}
    for i in range(128):
        fn(**sets[i % count])
    for r in range(rounds):
        for offset in (0, 1, 3, 2):
            tag = TAGS[(r + offset) % 4]
            M._kda_mtp_gluon_kernel = kernels[tag]
            for kw in sets:
                for key in (*T.POOL_NAMES, "out"):
                    kw[key].copy_(src[key])
            for _ in range(2):
                fn(**sets[-1])
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for i in range(101):
                    fn(**sets[i % count])
                torch.cuda.synchronize()
            events = [e for e in prof.events() if e.device_type == T.DeviceType.CUDA]
            if len(events) != 101 or not all("_kda_mtp_gluon_kernel" in e.name for e in events):
                raise ValueError("Incomplete trace")
            times[tag].append(T.trace_us(prof, 101))
            print(r, tag, times[tag][-1])
    return count, times


def run(out, rounds):
    out.mkdir(parents=True, exist_ok=True)
    prop = torch.cuda.get_device_properties(0)
    if "gfx950" not in prop.gcnArchName or prop.multi_processor_count != 256:
        raise ValueError("This source prototype is specific to gfx950 with 256 CUs")
    print(prop, torch.cuda.mem_get_info())
    kernels = {tag: Kernel(generate(tag, out)) for tag in TAGS}
    res = {"arch": prop.gcnArchName, "static": {}, "errors": {}}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        src = T.make_bench_inputs(256, 7)
        ref = T._clone(src)
        expected, state = T.fused_conv_recurrent_kda_mtp(**ref)
        res["errors"][seed] = {}
        for tag, kernel in kernels.items():
            M._kda_mtp_gluon_kernel = kernel
            inp = T._clone(src)
            actual, got = fn(**inp)
            errors = {"out": T._max_abs(expected, actual), "state": T._max_abs(state, got)}
            for key in T.POOL_NAMES:
                if key != "recurrent_state":
                    errors[key] = T._max_abs(ref[key], inp[key])
            res["errors"][seed][tag] = errors
            print(seed, tag, errors)
            if seed == 0:
                asm = kernel.compiled.asm["amdgcn"]
                (out / f"{tag}.s").write_text(asm)
                ops = ("v_mov_b32_dpp", "v_add_f32_dpp", "v_pk_add_f32", "s_nop")
                counts = {op: len(re.findall(r"^\s*" + op + r"\s", asm, re.M)) for op in ops}
                for k in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
                    counts[k] = int(re.search(r"\." + k + r":\s*(\d+)", asm)[1])
                print(counts)
                res["static"][tag] = counts
            if not all(x < T.ERR_LIMIT for x in errors.values()):
                raise ValueError(f"Incorrect {tag}")
    if rounds:
        res["sets"], res["us"] = measure(src, kernels, rounds)
        print({k: statistics.median(v) for k, v in res["us"].items()})
    (out / "source.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("run/source"))
    parser.add_argument("--rounds", type=int, default=8)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        import torch
        import inputs as T
        import kda_decode_mtp_gluon as M

        fn = M.fused_conv_recurrent_kda_mtp_gluon
        original = M._kda_mtp_gluon_kernel
        try:
            run(args.output, args.rounds)
        finally:
            M._kda_mtp_gluon_kernel = original

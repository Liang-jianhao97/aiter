# SPDX-License-Identifier: MIT
"""B=256, MTP=7, ordinary decode on gfx950. Each variant uses its own JIT launcher."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from land import group_land, CAPACITY


def jit_module(path):
    spec = importlib.util.spec_from_file_location("probe_" + path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod._kda_mtp_gluon_kernel


def describe(k, path):
    c = k.compiled
    s = c.asm["amdgcn"]
    path.with_suffix(".s").write_text(s)
    path.with_suffix(".hsaco").write_bytes(c.kernel)
    d = dict(shared=c.metadata.shared, sha256=hashlib.sha256(c.kernel).hexdigest())
    for name in ("sgpr_count", "vgpr_count", "sgpr_spill_count", "vgpr_spill_count", "ScratchSize", "Occupancy"):
        d[name] = int(re.search(r"\b" + name + r":\s*(\d+)", s)[1])
    for op in ("s_barrier", "s_nop", "s_waitcnt", "v_writelane_b32"):
        d[op] = len(re.findall(r"^\s*" + op + r"\b", s, flags=re.M))
    return d


def inputs(kind, seed):
    torch.manual_seed(seed)
    x = T.make_bench_inputs(256, 7)
    if kind != "full":
        i = torch.arange(256, device="cuda", dtype=torch.int32)
        x["num_accepted_tokens"].copy_(i % 8)
        if kind == "variable":
            lengths = i // 8 % 8 + 1
            x["cu_seqlens"][1:] = lengths.cumsum(0)
            total = int(x["cu_seqlens"][-1])
            for key in ("x_q", "x_k", "x_v", "g", "beta", "onorm_g", "out"):
                x[key] = x[key][:, :total].clone()
    return x


def verify(kernels, kind, seed, turns):
    ref = inputs(kind, seed)
    data = {name: T._clone(ref) for name in kernels}
    results = []
    for turn in range(turns):
        if turn:
            for kw in [ref, *data.values()]:
                kw["num_accepted_tokens"].copy_(kw["cu_seqlens"].diff().sub(1).clamp(0, 7))
                kw["out"].zero_()
        y, state = T.fused_conv_recurrent_kda_mtp(**ref)
        errors = {}
        for name, kernel in kernels.items():
            M._kda_mtp_gluon_kernel = kernel
            arg = data[name]
            z, got = S.fn(**arg)
            err = {"out": T._max_abs(y, z), "state": T._max_abs(state, got)}
            for key in T.POOL_NAMES:
                err[key] = T._max_abs(ref[key], arg[key])
            if not all(v < T.ERR_LIMIT for v in err.values()):
                raise ValueError((name, kind, seed, turn, err))
            if name != "mix7":
                for key in ("out", *T.POOL_NAMES):
                    if not torch.equal(data["mix7"][key], arg[key]):
                        raise ValueError((name, kind, seed, turn, key, "differs from mix7"))
            errors[name] = err
        results.append(errors)
        print(kind, seed, turn, "match", max(errors["mix7"].values()))
    return results


def run(args):
    prop = torch.cuda.get_device_properties(0)
    if "gfx950" not in prop.gcnArchName or prop.multi_processor_count != 256:
        raise RuntimeError("Expected the reviewed gfx950 target")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    modules = out.parent / "modules"
    modules.mkdir(exist_ok=True)

    class Config(S.Kernel):
        def __init__(self, jit, tag):
            super().__init__(jit)
            self.tag = tag

        def __getitem__(self, grid):
            launch = super().__getitem__(grid)

            def call(*pargs, **kw):
                if kw["HAS_SHORT"] or not all(kw[n] for n in ("PREPLDS", "FOLDLDS", "LDSX", "HAS_ONORM", "HOIST")) or kw["PLM"] != 128:
                    raise ValueError("Unsupported decode layout")
                return launch(*pargs, **dict(kw, UNROLL=2, PLSZ=CAPACITY[self.tag]))

            return call

    from make_mix7 import make_mix7
    source = make_mix7()
    tags = [args.trace] if args.trace else args.tags
    if not args.trace and (len(set(tags)) != 4 or tags[0] != "mix7"):
        raise ValueError("Use four distinct tags with mix7 first")
    if (out / "static.json").exists() or (out / "binary.json").exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    kernels = {}
    for tag in tags:
        path = modules / (tag + ".py")
        path.write_text(group_land(source, tag))
        kernels[tag] = Config(jit_module(path), tag)
    original = M._kda_mtp_gluon_kernel
    try:
        if args.trace:
            M._kda_mtp_gluon_kernel = kernels[args.trace]
            x = inputs("full", 0)
            sets = [T._clone(x) for _ in range(14)]
            torch.cuda.synchronize()
            for sample in sets:
                S.fn(**sample)
            torch.cuda.synchronize()
            d = describe(kernels[args.trace], out / args.trace)
            (out / "binary.json").write_text(json.dumps(d, indent=2))
            return
        results = {}
        stats = None
        for kind in args.kinds:
            results[kind] = {}
            for seed in ((0, 1, 2) if kind == "full" else (214,)):
                results[kind][seed] = verify(kernels, kind, seed, 1 if kind == "full" else 2)
                if stats is None:
                    stats = {tag: describe(k, out / tag) for tag, k in kernels.items()}
                    for tag, d in stats.items():
                        print(tag, d)
                    (out / "static.json").write_text(json.dumps(stats, indent=2))
            (out / "check.json").write_text(json.dumps(results, indent=2))
            if args.rounds:
                S.TAGS = tuple(reversed(tags)) if args.reverse else tuple(tags)
                n, times = S.measure(inputs(kind, 2 if kind == "full" else 214), kernels, args.rounds)
                print(kind, n, {k: statistics.median(x) for k, x in times.items()})
                (out / (kind + ".json")).write_text(json.dumps({"sets": n, "us": times}, indent=2))
    finally:
        M._kda_mtp_gluon_kernel = original


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--trace", choices=CAPACITY)
    p.add_argument("--tags", nargs=4, choices=CAPACITY, default=["mix7", "group3", "wave3", "wavegate"])
    p.add_argument("--rounds", type=int, default=16)
    p.add_argument("--kinds", nargs="+", choices=["full", "mixed", "variable"], default=["full"])
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.rounds < 0 or args.rounds % 4:
        p.error("--rounds must be zero or a positive multiple of four")
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["TRITON_CACHE_DIR"] = tmp
        import torch
        import inputs as T
        import source_probe as S
        import kda_decode_mtp_gluon as M

        S.M, S.T, S.torch, S.fn = M, T, torch, M.fused_conv_recurrent_kda_mtp_gluon
        run(args)

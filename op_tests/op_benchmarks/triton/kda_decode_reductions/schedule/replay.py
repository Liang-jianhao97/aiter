# SPDX-License-Identifier: MIT
"""Rebuild the first round of KDA scheduling experiments on gfx950."""
import argparse
import json
import os
from pathlib import Path
import tempfile

from make_mix7 import interleave, make_mix7, prefetch, render_source
from trial import describe, jit_module

MAIN = ("base", "UBX", "both", "a2", "p7b", "qkfold3", "mix7", "qk7")
SUITES = {
    "main": MAIN,
    "ra": ("both", "tracker", "iterreg", "a2"),
    "lds": ("a2", "direct", "implicit", "nofold"),
    "unroll": ("a1", "a2", "a4", "a7"),
}
OVERRIDES = {
    "direct": dict(RESHAPE=0, LDSX=0, LSV=1, LSK=1),
    "implicit": dict(LDSX=0, LSV=1, LSK=1),
    "nofold": dict(FOLDLDS=0),
    "tracker": dict(llvm_cl_opts="amdgpu-use-amdgpu-trackers=1"),
    "iterreg": dict(llvm_fn_attrs="amdgpu-sched-strategy=iterative-minreg"),
}


def sources():
    both = render_source("both")
    return {
        "both": both,
        "p7b": prefetch(both),
        "qkfold3": interleave(both),
        "mix7": make_mix7(),
        "qk7": prefetch(interleave(both, fold=False)),
    }


def run(args):
    import torch
    import inputs as T
    import kda_decode_mtp_gluon as M
    import source_probe as S
    import bench as B

    class Config(S.Kernel):
        def __init__(self, fn, tag):
            super().__init__(fn)
            self.tag = tag

        def __getitem__(self, grid):
            launch = super().__getitem__(grid)

            def call(*pargs, **kw):
                if kw["HAS_SHORT"] or not all(kw[k] for k in ("PREPLDS", "FOLDLDS", "LDSX")):
                    raise ValueError("Expected the ordinary decode configuration")
                u = 3 if self.tag in ("both", "tracker", "iterreg") else 2
                if self.tag in ("a1", "a4", "a7"):
                    u = int(self.tag[1:])
                return launch(*pargs, **dict(kw, UNROLL=u, **OVERRIDES.get(self.tag, {})))

            return call

    prop = torch.cuda.get_device_properties(0)
    if "gfx950" not in prop.gcnArchName or prop.multi_processor_count != 256:
        raise ValueError("Expected gfx950 with 256 CUs")
    S.M, S.T, S.torch, S.fn = M, T, torch, M.fused_conv_recurrent_kda_mtp_gluon
    B.T, B.torch, B.fn = T, torch, S.fn
    tags = SUITES[args.suite]
    if args.reverse:
        tags = (tags[0], *reversed(tags[1:]))
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    modules = {}
    for name, text in sources().items():
        path = out / (name + ".py")
        path.write_text(text, encoding="utf-8")
        modules[name] = jit_module(path)
    original = M._kda_mtp_gluon_kernel
    torch.manual_seed(0)
    src = T.make_bench_inputs(256, 7)
    kernels, stats = {}, {}
    if args.suite == "main":
        base, handles, stats = B.build(("base", "UBX"), out)
    try:
        for tag in tags:
            if tag in ("base", "UBX"):
                continue
            k = Config(modules.get(tag, modules["both"]), tag)
            kernels[tag] = k
            M._kda_mtp_gluon_kernel = k
            S.fn(**T._clone(src))
            torch.cuda.synchronize()
            stats[tag] = describe(k, out / tag)
            print(tag, stats[tag])
            if args.suite == "main":
                # Only these variants share the original launch ABI and LDS allocation.
                if k.compiled.metadata.shared != base.metadata.shared:
                    raise ValueError("Changed LDS size for " + tag)
                handles[tag] = k.compiled
        (out / "static.json").write_text(json.dumps(stats, indent=2))
        M._kda_mtp_gluon_kernel = original
        errors = {}
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            src = T.make_bench_inputs(256, 7)
            if args.suite == "main":
                errors[seed], _ = B.check(src, base, handles)
                continue
            ref = T._clone(src)
            want = (*T.fused_conv_recurrent_kda_mtp(**ref), ref)
            errors[seed] = {}
            for tag, k in kernels.items():
                M._kda_mtp_gluon_kernel = k
                x = T._clone(src)
                diff = B.differences(want, (*S.fn(**x), x))
                if not all(v < T.ERR_LIMIT for v in diff.values()):
                    raise ValueError((tag, seed, diff))
                errors[seed][tag] = diff
        (out / "check.json").write_text(json.dumps(errors, indent=2))
        if args.rounds:
            if args.suite == "main":
                B.TAGS = tags
                B.measure(src, base, handles, args.rounds, out / "timing.json")
            else:
                S.TAGS = tags
                n, us = S.measure(src, kernels, args.rounds)
                (out / "timing.json").write_text(json.dumps(dict(sets=n, us=us), indent=2))
    finally:
        M._kda_mtp_gluon_kernel = original
        if args.suite == "main":
            base.function = handles["base"].function


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=SUITES, default="main")
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--rounds", type=int, default=16)
    args = p.parse_args()
    if args.rounds < 0 or args.rounds % len(SUITES[args.suite]):
        p.error("Use zero or a multiple of the number of tags")
    with tempfile.TemporaryDirectory() as cache:
        os.environ["TRITON_CACHE_DIR"] = cache
        run(args)

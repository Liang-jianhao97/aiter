# SPDX-License-Identifier: MIT
"""Three narrowly scoped LLIR ablations for reviewed gfx950 Gluon specializations."""

import hashlib
import re
from pathlib import Path

TAGS = ("base", "B", "X", "BX", "U", "UB", "UX", "UBX")

FADD = re.compile(r"^(\s*)(%[\w.]+) = fadd((?: [a-z]+)*) <2 x float> (%[\w.]+), (%[\w.]+)(.*)$")
REF = re.compile(r"%[\w.]+")


def unpack(src):
    lines = src.split("\n")
    defs = {}
    for ln in lines:
        m = re.match(r"\s*(%[\w.]+) = (.*)", ln)
        if m:
            defs[m.group(1)] = m.group(2)

    def from_dpp(op, depth=0):
        d = defs.get(op, "")
        if "llvm.amdgcn.update.dpp" in d or "llvm.amdgcn.mov.dpp" in d:
            return True
        if depth < 6 and d.startswith(("insertelement", "shufflevector", "bitcast")):
            return any(from_dpp(o, depth + 1) for o in REF.findall(d))
        return False

    out, n = [], 0
    for ln in lines:
        m = FADD.match(ln)
        if not m or not (from_dpp(m.group(4)) or from_dpp(m.group(5))):
            out.append(ln)
            continue
        ind, res, flags, a, b, tail = m.groups()
        dbg = tail if tail.startswith(", !") else ""
        t = "u" + re.sub(r"\W", "_", res[1:])
        out += [
            f"{ind}%{t}_a0 = extractelement <2 x float> {a}, i64 0{dbg}",
            f"{ind}%{t}_a1 = extractelement <2 x float> {a}, i64 1{dbg}",
            f"{ind}%{t}_b0 = extractelement <2 x float> {b}, i64 0{dbg}",
            f"{ind}%{t}_b1 = extractelement <2 x float> {b}, i64 1{dbg}",
            f"{ind}%{t}_s0 = fadd{flags} float %{t}_a0, %{t}_b0{dbg}",
            f"{ind}%{t}_s1 = fadd{flags} float %{t}_a1, %{t}_b1{dbg}",
            f"{ind}%{t}_v = insertelement <2 x float> poison, float %{t}_s0, i64 0{dbg}",
            f"{ind}{res} = insertelement <2 x float> %{t}_v, float %{t}_s1, i64 1{dbg}",
        ]
        n += 1
    return "\n".join(out), n


# Only the row_bcast:15 of the 64-lane reduction ending at readlane(63).
ROW = re.compile(
    r"(@llvm\.amdgcn\.update\.dpp\.f32\()float (%[\w.]+), float \2,"
    r" i32 322, i32 10, i32 15, i1 true\)"
)
# Keep the numbered SSA definition. An integer OR with zero is free in codegen.
HALF = re.compile(
    r"((%[\w.]+) = tail call i32 @llvm\.amdgcn\.update\.dpp\.i32"
    r"\(i32 poison, i32 %[\w.]+, i32 321, i32 15, i32 15, i1 true\)[^\n]*\n"
    r"\s*%[\w.]+ = )tail call i32 @llvm\.amdgcn\.update\.dpp\.i32"
    r"\(i32 poison, i32 \2, i32 27, i32 15, i32 15, i1 true\)"
)


# Reject new dataflows even if the number of DPP instructions stays the same.
# Ignore source paths, debug locations and other trailing instruction metadata.
REVIEWED = {
    # MTP=7
    "dbd59b7a1748a0db13e67eaccaa3dabc2e32a215dfd7a3f11efd97c0b1df45f6": dict(U=181, B=45, X=104),  # ROCm Triton 3.8, 7cb7b059
    "d1590b1e2f9e2e2b808eefbc946bdd9cb36525efa9008b43779b6aad98a1a415": dict(U=205, B=45, X=104),  # ROCm Triton 3.9, 24d5394c
    # MTP=3, ROCm Triton 3.9, 24d5394c
    "f3c4378e7e970c9d8ab38afc4e21b4ad39803494d1303b0f4ca2b595449eb5d8": dict(U=131, B=15, X=72),
    # MTP=0 (one fresh token, num_spec=1), ROCm Triton 3.9, 24d5394c
    "ef1d27f8fb53f42dfb71a6deb598324681e2a0f4493585498e8ddd6719caa3e8": dict(U=93, B=5, X=56),
}


def fingerprint(src):
    body = "\n".join(
        line.split(", !")[0]
        for line in src.splitlines()
        if line.startswith("  ") and not line.strip().startswith(("#", ";"))
    )
    return hashlib.sha256(body.encode()).hexdigest()


def rewrite(src, tag):
    """Apply U before X so its DPP reachability test sees the original graph."""
    if tag not in TAGS or "define amdgpu_kernel void @_kda_mtp_gluon_kernel(" not in src:
        raise ValueError("unexpected variant or kernel")
    digest = fingerprint(src)
    if tag != "base" and digest not in REVIEWED:
        raise RuntimeError(f"Unreviewed LLIR {fingerprint(src)}. Inspect the new reduction trees first.")
    counts = {}
    if "U" in tag:
        src, counts["U"] = unpack(src)
    if "B" in tag:
        src, counts["B"] = ROW.subn(
            r"\1float poison, float \2, i32 322, i32 15, i32 15, i1 true)", src
        )
    if "X" in tag:
        src, counts["X"] = HALF.subn(lambda m: m[1] + "or i32 " + m[2] + ", 0", src)
    for key, n in counts.items():
        if n != REVIEWED[digest][key]:
            raise RuntimeError(f"Review changed IR before experimenting: {key} matched {n}")
    return src, counts


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("tag", choices=TAGS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result, matches = rewrite(args.source.read_text(), args.tag)
    args.output.write_text(result)
    print(matches)

# SPDX-License-Identifier: MIT
"""Follow inlinedAt metadata to count the Gluon call sites behind DPPs."""

import argparse
from collections import Counter
from pathlib import Path
import re

from rewrite import REVIEWED, fingerprint


def count_sites(src):
    if fingerprint(src) not in REVIEWED:
        raise ValueError("Expected the reviewed, unmodified base.llir")
    nodes = dict(re.findall(r"^!(\d+) = (.*)$", src, re.M))
    result = Counter()
    for line in src.splitlines():
        if "@llvm.amdgcn.update.dpp" not in line:
            continue
        match = re.search(r", i32 (321|322), i32 \d+, i32 15, i1 true\), !dbg !(\d+)", line)
        if not match:
            continue
        control, location = match.groups()
        chain = []
        seen = set()
        while location not in seen:
            seen.add(location)
            node = nodes[location]
            chain.append(re.search(r"line: (\d+)", node)[1])
            parent = re.search(r"inlinedAt: !(\d+)", node)
            if not parent:
                break
            location = parent[1]
        result[control, " -> ".join(chain)] += 1
    if sum(result.values()) != 149:
        raise ValueError("Incomplete debug metadata")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    for (control, chain), n in sorted(count_sites(args.base.read_text()).items()):
        print(f"ctrl {control}  {n:2d} sites  {chain}")

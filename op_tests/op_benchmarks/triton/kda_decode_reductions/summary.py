# SPDX-License-Identifier: MIT
"""Recompute the paired comparisons from saved CSVs. No GPU dependency."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from rewrite import TAGS


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate(directory):
    info = json.loads((directory / "check.json").read_text())
    if len(set(s["sha256"] for s in info["isa"].values())) != len(TAGS):
        raise ValueError("Missing or duplicate binary")
    for seed, errors in info["errors"].items():
        for tag in TAGS:
            if not all(0 <= e < 0.02 for e in errors[tag].values()):
                raise ValueError(f"Failed reference check for {seed}/{tag}")
    att = {r["tag"]: r for r in read(directory / "att.csv")}
    ops = read(directory / "opcodes.csv")
    for tag in TAGS:
        row = att[tag]
        count = sum(float(r[tag]) for r in ops)
        valu = sum(float(r[tag]) for r in ops if r["op"].startswith("v_"))
        if not (math.isclose(count, float(row["all"])) and math.isclose(valu, float(row["VALU"]))):
            raise ValueError(f"ATT count mismatch for {tag}")
    return att


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--extra", type=Path, action="append", default=[], help="another timing.csv")
    args = parser.parse_args()
    att = validate(args.directory)
    rows = read(args.directory / "timing.csv")
    for file in args.extra:
        rows.extend(read(file))
    us = {tag: [float(r[tag]) for r in rows] for tag in TAGS}
    if not rows or not all(math.isfinite(t) and t > 0 for v in us.values() for t in v):
        raise ValueError("Invalid timing values")
    mid = {tag: median(v) for tag, v in us.items()}
    print(f"{len(rows)} rounds, microseconds per call. Positive percentages mean lower latency.")
    print("tag      p50       min       max   vs base     vs U     VALU/wave")
    for tag in TAGS:
        v = us[tag]
        t = mid[tag]
        print(f"{tag:4} {t:9.3f} {min(v):9.3f} {max(v):9.3f} {1-t/mid['base']:9.2%}"
              f" {1-t/mid['U']:8.2%} {float(att[tag]['VALU']):12.1f}")
    for a, b in [("base", "B"), ("base", "X"), ("U", "UB"), ("U", "UX"),
                 ("UB", "UBX"), ("UX", "UBX"), ("U", "UBX"), ("base", "UBX")]:
        wins = sum(x > y for x, y in zip(us[a], us[b]))
        print(f"{a:4} -> {b:4} {mid[a]-mid[b]:7.3f} us saved, {1-mid[b]/mid[a]:.2%}, "
              f"faster in {wins}/{len(rows)} rounds")


if __name__ == "__main__":
    main()

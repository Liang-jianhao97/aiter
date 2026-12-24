# SPDX-License-Identifier: MIT
"""Recompute the paired comparisons from saved CSVs. No GPU dependency."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

from rewrite import TAGS


# Algorithmic bytes as counted by the decode benchmark, not measured HBM bytes.
def model_bytes(batch=256, spec=7):
    fresh = spec + 1
    per_request = (
        4_194_304 + 262_144 + 196_608  # State R/W, convolution weights, history R/W
        + fresh * 73_856              # fresh inputs and outputs
        + 2 * spec * 65_664           # accepted drafts read and new drafts written
    )
    return batch * per_request


def effective_gbs(us, spec=7):
    return model_bytes(spec=spec) / (us * 1e3)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate(directory):
    info = json.loads((directory / "check.json").read_text())
    spec = info.get("mtp", 7)  # Original MTP=7 reports predate the shape field.
    if spec not in (0, 3, 7) or info.get("batch", 256) != 256:
        raise ValueError("Expected B=256, MTP=0, 3 or 7")
    timing = directory / "times.json"
    if timing.exists() and json.loads(timing.read_text()).get("mtp", 7) != spec:
        raise ValueError("Timing and reference MTP lengths differ")
    if set(info["errors"]) != {"0", "1", "2"}:
        raise ValueError("Missing reference checks")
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
    return att, spec


def source_table(path):
    data = json.loads(path.read_text())
    mid = {k: median(v) for k, v in data["us"].items()}
    print(f"\nGluon source experiment, {data['sets']} rotating sets. Counts below are static.")
    print("tag        p50      GB/s   vs base    DPP mov  DPP add  SGPR spills")
    for tag in ("base", "src8", "src64", "both"):
        t = mid[tag]
        stats = data["static"][tag]
        for seed, errors in data["errors"].items():
            if not all(0 <= e < 0.02 for e in errors[tag].values()):
                raise ValueError(f"Failed source check for {seed}/{tag}")
        print(f"{tag:6} {t:8.3f} {effective_gbs(t):9.2f} {1-t/mid['base']:9.2%}"
              f" {stats['v_mov_b32_dpp']:10} {stats['v_add_f32_dpp']:8} {stats['sgpr_spill_count']:12}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path, nargs="?", default=Path("results"))
    parser.add_argument("--extra", type=Path, action="append", default=[], help="another timing.csv")
    parser.add_argument("--source", type=Path, help="optional source_probe.py JSON, timed independently")
    args = parser.parse_args()
    att, spec = validate(args.directory)
    rows = read(args.directory / "timing.csv")
    for file in args.extra:
        other = file.parent / "check.json"
        if other.exists() and json.loads(other.read_text()).get("mtp", 7) != spec:
            raise ValueError("Do not combine timings for different MTP lengths")
        rows.extend(read(file))
    us = {tag: [float(r[tag]) for r in rows] for tag in TAGS}
    if not rows or not all(math.isfinite(t) and t > 0 for v in us.values() for t in v):
        raise ValueError("Invalid timing values")
    mid = {tag: median(v) for tag, v in us.items()}
    print(f"{len(rows)} rounds, microseconds per call. Positive percentages mean lower latency.")
    print(f"B=256, MTP=accepted={spec}, {model_bytes(spec=spec):,} logical bytes per call. GB/s uses decimal units.")
    print("tag      p50       min       max   vs base     vs U     VALU/wave      GB/s   BW gain")
    for tag in TAGS:
        v = us[tag]
        t = mid[tag]
        print(f"{tag:4} {t:9.3f} {min(v):9.3f} {max(v):9.3f} {1-t/mid['base']:9.2%}"
              f" {1-t/mid['U']:8.2%} {float(att[tag]['VALU']):12.1f}"
              f" {effective_gbs(t, spec):9.2f} {mid['base']/t-1:9.2%}")
    for a, b in [("base", "U"), ("base", "B"), ("base", "X"), ("base", "BX"),
                 ("U", "UB"), ("U", "UX"), ("BX", "UBX"),
                 ("UB", "UBX"), ("UX", "UBX"), ("U", "UBX"), ("base", "UBX")]:
        wins = sum(x > y for x, y in zip(us[a], us[b]))
        print(f"{a:4} -> {b:4} {mid[a]-mid[b]:7.3f} us saved, {1-mid[b]/mid[a]:.2%}, "
              f"faster in {wins}/{len(rows)} rounds")
    if args.source:
        if spec != 7:
            parser.error("--source is only supported for MTP=7")
        source_table(args.source)


if __name__ == "__main__":
    main()

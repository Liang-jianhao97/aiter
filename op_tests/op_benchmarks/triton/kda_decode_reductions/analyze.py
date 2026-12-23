# SPDX-License-Identifier: MIT
"""Reduce raw rocprofv3 ui_output wave events to per-wave instruction counts."""

import argparse
import csv
import hashlib
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

from rewrite import TAGS


def analyze(root, bench, tag, expected):
    trace = root / tag
    (ui,) = trace.glob("ui_output_*")
    binary = (trace / "compiled" / f"{tag}.hsaco").read_bytes()
    if hashlib.sha256(binary).hexdigest() != expected["sha256"]:
        raise ValueError(f"{tag}: traced binary differs from timed binary")
    code = json.loads((ui / "code.json").read_text())["code"]
    inst = {r[2]: r[0].strip() for r in code}
    hits = Counter()
    spans, wait, stalls = [], [], []
    for file in sorted(ui.glob("se*_wv*.json")):
        wave = json.loads(file.read_text())["wave"]
        events = wave["instructions"]
        if not events or not inst.get(events[-1][4], "").startswith("s_endpgm"):
            raise ValueError(f"Incomplete wave in {file}")
        spans.append(wave["end"] - wave["begin"])
        wait.append(sum(d for state, d in wave["timeline"] if state == 3))
        stalls.append(sum(d for state, d in wave["timeline"] if state == 4))
        hits.update(i for _, _, _, _, i in events)
    n = len(spans)
    if not n:
        raise ValueError(f"No decoded waves in {ui}")
    dynamic = Counter()
    extra = Counter()
    for i, h in hits.items():
        text = inst[i]
        op = text.split()[0]
        dynamic[op] += h
        if "row_bcast:15 " in text:
            extra["bcast15_mov" if op == "v_mov_b32_dpp" else "bcast15_other"] += h
        if "row_half_mirror" in text:
            extra["mirror_mov" if op == "v_mov_b32_dpp" else "mirror_other"] += h
        if "quad_perm:[3,2,1,0]" in text:
            extra["quad_reverse"] += h
        if re.fullmatch(r"v_mov_b32_e32 v\d+, v\d+", text):
            extra["vgpr_copy"] += h
    asm = (bench / f"{tag}.s").read_text()
    result = {
        "tag": tag, "waves": n, "all": sum(hits.values()) / n,
        "VALU": sum(h for op, h in dynamic.items() if op.startswith("v_")) / n,
    }
    for op in ("v_mov_b32_dpp", "v_add_f32_dpp", "v_pk_add_f32", "v_add_f32_e32",
               "v_add_f32_e64", "s_nop", "s_waitcnt", "s_barrier", "s_endpgm"):
        result[op] = dynamic[op] / n
    for key in ("bcast15_mov", "bcast15_other", "mirror_mov", "mirror_other", "quad_reverse", "vgpr_copy"):
        result[key] = extra[key] / n
    for key in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"):
        result[key] = int(re.search(r"\." + key + r":\s+(\d+)", asm)[1])
    result.update(span_median=st.median(spans), wait_median=st.median(wait), stall_median=st.median(stalls))
    return result, {op: h / n for op, h in dynamic.items()}


def table(file, rows):
    with file.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, default=Path("traces"))
    parser.add_argument("--bench", type=Path, default=Path("run"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    stats = json.loads((args.bench / "check.json").read_text())["isa"]
    times = json.loads((args.bench / "times.json").read_text())["us"]
    rows, ops = [], {}
    for tag in TAGS:
        row, ops[tag] = analyze(args.traces, args.bench, tag, stats[tag])
        print(tag, row["waves"], row["all"], row["VALU"])
        rows.append(row)
    table(args.results / "att.csv", rows)
    table(args.results / "opcodes.csv", [
        {"op": op, **{tag: ops[tag].get(op, 0) for tag in TAGS}}
        for op in sorted(set().union(*ops.values()))
    ])
    table(args.results / "timing.csv", [
        {"round": i, **{tag: round(t, 6) for tag, t in zip(TAGS, ts)}}
        for i, ts in enumerate(zip(*(times[t] for t in TAGS), strict=True), 1)
    ])
    for tag in TAGS:
        us = st.median(times[tag])
        print(f"{tag:5} {us:.3f} us  vs base {1-us/st.median(times['base']):.2%}"
              f"  vs U {1-us/st.median(times['U']):.2%}")
    for name in ("times.json", "check.json"):
        dest = args.results / name
        if dest.resolve() != (args.bench / name).resolve():
            dest.write_bytes((args.bench / name).read_bytes())


if __name__ == "__main__":
    main()

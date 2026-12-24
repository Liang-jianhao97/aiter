# SPDX-License-Identifier: MIT
"""Analyze two matched ATT passes. Requires only the Python standard library."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median, mean

TAGS = ("mix7", "group3", "wave3", "wavegate")


def read(p):
    return json.loads(p.read_text())


def require(condition, label):
    if not condition:
        raise ValueError(label)


def trace(folder, tag, expected):
    binary = folder / (tag + ".hsaco")
    require(read(folder / "binary.json") == expected, f"Resource or SHA mismatch: {folder}")
    require(hashlib.sha256(binary.read_bytes()).hexdigest() == expected["sha256"], str(binary))
    ui, = folder.glob("ui_output_*")
    ids = {r[2]: (r[0].strip(), r[3]) for r in read(ui / "code.json")["code"]}
    counts, waits, sites, arrivals = Counter(), Counter(), Counter(), Counter()
    span, stalls = [], []
    for f in sorted(ui.glob("se*_wv*.json")):
        w = read(f)["wave"]
        events = w["instructions"]
        require(events and ids[events[-1][4]][0].startswith("s_endpgm"), f"Incomplete {f}")
        span.append(w["end"] - w["begin"])
        stalls.append(sum(c for state, c in w["timeline"] if state == 4))
        cycles = 0
        for _, typ, delay, _, pc in events:
            asm, src = ids[pc]
            op = asm.split()[0]
            if op == "s_barrier":
                # gfx950 decoder emits an issue event (11) and a wait record (9).
                require(typ in (9, 11), (pc, typ))
                if typ == 11:
                    arrivals[pc] += 1
                else:
                    sites[pc] += delay
            if op != "s_barrier" or typ == 11:
                counts[op] += 1
            if typ == 9:
                key = ("barrier" if op == "s_barrier" else "vmcnt" if "vmcnt" in asm
                       else "lgkm" if "lgkmcnt" in asm else op)
                waits[key] += delay
                cycles += delay
        require(cycles == sum(c for state, c in w["timeline"] if state == 3), f"Wait timeline: {f}")
    n = len(span)
    require(n and sum(arrivals.values()) == (10 if tag == "guard3" else expected["s_barrier"]) * n, f"Barrier counts: {folder}")
    require(all(h == n for h in arrivals.values()), f"Expected each full-window site once per wave: {folder}")
    return {
        "sha256": expected["sha256"], "waves": n, "span_median": median(span),
        "other_stall_median": median(stalls),
        "wait_cycles_per_wave": {k: v / n for k, v in sorted(waits.items())},
        "op_per_wave": {k: v / n for k, v in sorted(counts.items()) if
                        k.startswith("ds_") or k in ("s_barrier", "s_waitcnt", "s_nop", "v_writelane_b32")},
        "barrier_sites": [{"id": pc, "source": Path(ids[pc][1]).name, "cycles": sites[pc] / n}
                          for pc in sorted(arrivals)],
    }


def gather(root):
    stats = read(root / "first/static.json")
    checks = {}
    for label in ("first", "second", "held", "guard", "guard_rev"):
        group = read(root / label / "static.json")
        tags = ("mix7", "wave3", "guard3", "late3") if label.startswith("guard") else TAGS
        require(set(group) == set(tags), f"Tag mismatch: {label}")
        for tag in tags:
            require(stats.setdefault(tag, group[tag]) == group[tag], f"Recompile mismatch: {label}/{tag}")
            data = (root / label / (tag + ".hsaco")).read_bytes()
            require(hashlib.sha256(data).hexdigest() == stats[tag]["sha256"], f"Binary mismatch: {label}/{tag}")
        checks[label] = read(root / label / "check.json")
        kinds = ("full", "mixed", "variable") if label.startswith("guard") else (
            ("mixed", "variable") if label == "held" else ("full",))
        require(set(checks[label]) == set(kinds), f"Missing checks for {label}")
        for kind in kinds:
            rows = checks[label][kind]
            seeds = {"0", "1", "2"} if kind == "full" else {"214"}
            turns = 1 if kind == "full" else 2
            require(set(rows) == seeds and all(len(v) == turns for v in rows.values()), (label, kind))
            require(all(set(row) == set(tags) for runs in rows.values() for row in runs), label)
            times = read(root / label / (kind + ".json"))["us"]
            rounds = 16 if label in ("first", "second") else 8
            require(set(times) == set(tags) and all(len(v) == rounds for v in times.values()), label)
    verify = {}
    for label, check in checks.items():
        for kind, seeds in check.items():
            errors = [row[tag] for runs in seeds.values() for row in runs for tag in row]
            worst = {k: max(e[k] for e in errors) for k in errors[0]}
            require(all(x < 0.02 for x in worst.values()), f"Error limit: {label}")
            verify[label + "/" + kind] = worst
    return {
        "static": stats,
        "verify_max_abs": verify,
        "timing": {name: read(root / (name + ".json")) for name in
                   ("first/full", "second/full", "held/mixed", "held/variable",
                    "guard/full", "guard/mixed", "guard/variable",
                    "guard_rev/full", "guard_rev/mixed", "guard_rev/variable")},
        "att": {tag: [trace(root / f"trace{run}-{tag}", tag, stats[tag]) for run in (1, 2)] for tag in (*TAGS, "guard3")},
    }


def summarize(d):
    times = d["timing"]
    for name, errors in d["verify_max_abs"].items():
        require(all(v < 0.02 for v in errors.values()), name)
    for files in [("first/full", "second/full"), ("held/mixed",), ("held/variable",),
                  ("guard/full", "guard_rev/full"), ("guard/mixed", "guard_rev/mixed"),
                  ("guard/variable", "guard_rev/variable")]:
        name = "full" if files[0] == "first/full" else files[0]
        series = {tag: [t for f in files for t in times[f]["us"][tag]] for tag in times[files[0]]["us"]}
        base = series["mix7"]
        for tag, values in series.items():
            require(len(values) == len(base) and len(base) > 0, name)
            t = median(values)
            wins = sum(x < y for x, y in zip(values, base))
            bw = f"{1577779.2 / t:.2f} GB/s" if name.endswith("full") else ""
            print(f"{name} {tag} {t:.3f} us {bw} {(1-t/median(base))*100:+.3f}% {wins}/{len(base)}")
    for tag, rows in d["att"].items():
        for row in rows:
            require(d["static"][tag]["sha256"] == row["sha256"], f"Unmatched trace: {tag}")
        print(tag, "waves", [row["waves"] for row in rows],
              "barriers", rows[0]["op_per_wave"]["s_barrier"],
              "D2-D7 wait", round(mean(sum(s["cycles"] for s in row["barrier_sites"][6:]) for row in rows), 2),
              {k: round(mean(row["wait_cycles_per_wave"][k] for row in rows), 2)
               for k in ("barrier", "vmcnt", "lgkm", "s_nop")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="raw run directory, or a previously saved JSON report")
    arg = parser.parse_args()
    if arg.path.is_dir():
        doc = gather(arg.path)
        (arg.path / "land.json").write_text(json.dumps(doc, indent=2) + "\n")
    else:
        doc = read(arg.path)
    summarize(doc)

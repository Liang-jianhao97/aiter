# SPDX-License-Identifier: MIT
"""Recompute section 5 and check all generated sources with standard Python."""
import json
from pathlib import Path
from statistics import median

from land import CAPACITY, group_land
from replay import sources


def check_sources():
    code = sources()
    for name, src in code.items():
        compile(src, name + ".py", "exec")
    for tag in CAPACITY:
        src = group_land(code["mix7"], tag)
        compile(src, tag + ".py", "exec")
        # D1 stays on _fold_land. The other six drafts can share two barriers.
        if tag in ("group3", "wave3", "wavegate", "late3"):
            if src.count("= _fold_land(") != 1 or src.count("feat_stage.slice(0 * PLM, V, 0).store(") != 2:
                raise ValueError("Unexpected grouping in " + tag)
        if tag in ("wave3", "wavegate", "guard3") and src.count("= _wave_sums(") != 2:
            raise ValueError("Unexpected reduction count in " + tag)


def summarize(doc):
    times = doc["timing"]
    series = {tag: times["confirm"]["us"][tag] + times["repeat"]["us"][tag]
              for tag in times["confirm"]["us"]}
    print("tag     us     GB/s     wins vs both / UBX    SGPR VGPR spills")
    for name, row in series.items():
        if len(row) != 32:
            raise ValueError(name)
        t = median(row)
        wins = [sum(a < b for a, b in zip(row, series[tag])) for tag in ("both", "UBX")]
        stats = doc["static"][name]
        print(f"{name:9} {t:.3f} {1577779.2/t:.2f}", *wins,
              *(stats[k] for k in ("sgpr_count", "vgpr_count", "sgpr_spill_count")))
    for name, group in times.items():
        if name not in ("confirm", "repeat"):
            print(name, {k: round(median(row), 3) for k, row in group["us"].items()})
    for name, trace in doc["att"].items():
        print(name, "NOPs", trace["op_per_wave"]["s_nop"], trace["waitByKind"])
    for label, data in doc["verify_max_abs"].items():
        if not all(x < 0.02 for row in data.values() for x in row.values()):
            raise ValueError("Torch check failed: " + label)


if __name__ == "__main__":
    check_sources()
    data = Path(__file__).resolve().parents[1] / "results/schedule.json"
    summarize(json.loads(data.read_text(encoding="utf-8")))

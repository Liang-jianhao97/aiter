#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Run from kda_decode_reductions, on a free gfx950 GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-run/land}
export HIP_VISIBLE_DEVICES=${HIP_VISIBLE_DEVICES:-0}
: "${ATT_LIBRARY_PATH:?Set ATT_LIBRARY_PATH to the ROCm trace decoder directory}"
mkdir -p "$out"
python3 -u schedule/trial.py --output "$out/first" --rounds 16
python3 -u schedule/trial.py --output "$out/second" --rounds 16 --reverse
python3 -u schedule/trial.py --output "$out/held" --rounds 8 --kinds mixed variable
python3 -u schedule/trial.py --output "$out/guard" --rounds 8 \
    --tags mix7 wave3 guard3 late3 --kinds full variable mixed
python3 -u schedule/trial.py --output "$out/guard_rev" --rounds 8 --reverse \
    --tags mix7 wave3 guard3 late3 --kinds full variable mixed
for pass in 1 2; do
    tags=(mix7 group3 wave3 wavegate guard3)
    if [[ $pass == 2 ]]; then
        tags=(guard3 wavegate wave3 group3 mix7)
    fi
    for tag in "${tags[@]}"; do
        dest="$out/trace${pass}-$tag"
        mkdir "$dest"
        echo "Tracing $tag pass $pass"
        rocprofv3 --att --att-library-path "$ATT_LIBRARY_PATH" \
            --kernel-include-regex _kda_mtp_gluon_kernel --kernel-iteration-range 10-10 \
            --att-target-cu 1 --att-shader-engine-mask 0x1 -d "$dest" \
            -- python3 -u schedule/trial.py --trace "$tag" --output "$dest" >"$dest/rocprof.log" 2>&1
    done
done
python3 schedule/analyze_land.py "$out"

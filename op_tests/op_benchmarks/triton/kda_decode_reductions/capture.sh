#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail
: "${ATT_LIBRARY_PATH:?Set ATT_LIBRARY_PATH to the directory containing librocprof-trace-decoder.so}"
out=${ATT_DIR:-traces}
if (( $# == 0 )); then
    set -- base B X BX U UB UX UBX
fi
for tag in "$@"; do
    dest="$out/$tag"
    if [[ -e "$dest" ]]; then
        echo "Choose a fresh ATT_DIR to avoid mixing captures: $dest" >&2
        exit 1
    fi
    mkdir -p "$dest"
    echo "Tracing $tag"
    rocprofv3 --att --att-library-path "$ATT_LIBRARY_PATH" \
        --kernel-include-regex _kda_mtp_gluon_kernel --kernel-iteration-range 10-10 \
        --att-target-cu 1 --att-shader-engine-mask 0x1 -d "$dest" \
        -- python3 -u bench.py --mtp "${MTP:-7}" --trace "$tag" --output "$dest/compiled" \
        2>&1 | tee "$dest/rocprof.log"
done

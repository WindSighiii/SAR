#!/usr/bin/env bash
set -euo pipefail

RUN_ROOT="${1:-/data/WindSigh/qilin/SAR/swanlog}"
SWANLAB="/data/WindSigh/conda_envs/trl/bin/swanlab"

shopt -s nullglob
found=0
for run_dir in "$RUN_ROOT"/run-*; do
    run_file=("$run_dir"/run-*.swanlab)
    [[ -d "$run_dir" ]] || continue
    [[ ${#run_file[@]} -eq 1 ]] || continue
    [[ -s "${run_file[0]}" ]] || {
        echo "skip incomplete run: $run_dir"
        continue
    }
    [[ -e "$run_dir/.synced" ]] && continue

    found=1
    echo "syncing: $run_dir"
    if "$SWANLAB" sync --workspace WindSigh --project qilin "$run_dir"; then
        touch "$run_dir/.synced"
        echo "synced: $run_dir"
    else
        echo "sync failed, will retry later: $run_dir" >&2
    fi
done

if [[ "$found" -eq 0 ]]; then
    echo "no completed unsynced SwanLab runs found"
fi

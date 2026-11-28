#!/usr/bin/env bash
set -u

REPO_ROOT=/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs
PYTHON=/home/ywj/miniconda3/envs/src/bin/python
WORK_ROOT="$REPO_ROOT/work_dirs"
SUPERVISOR="$WORK_ROOT/axis_balance_comparison_gpu123_20261024"
mkdir -p "$SUPERVISOR"
cd "$REPO_ROOT" || exit 90

run_one() {
    local exp="$1"
    local gpu="$2"
    local work="$WORK_ROOT/$exp"
    local code
    [[ -f "$work/config.py" ]] || return 91
    if [[ -f "$work/exit_code.txt" ]]; then
        printf 'Refusing to overwrite exit code for %s\n' "$exp" >&2
        return 90
    fi
    date -Is > "$work/started_at.txt"
    printf 'running\n' > "$work/status.txt"
    if PYTHONPATH="$REPO_ROOT:$REPO_ROOT/transport_migration:$REPO_ROOT/tools" \
        CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        PYTHONUNBUFFERED=1 "$PYTHON" -u transport_migration/run_train.py \
        "$work/config.py" --work-dir "$work" --gpu-id 0 --seed 3407 \
        --deterministic > "$work/train.log" 2>&1; then
        code=0
    else
        code=$?
    fi
    printf '%s\n' "$code" > "$work/exit_code.txt"
    date -Is > "$work/finished_at.txt"
    if [[ "$code" -eq 0 ]]; then
        printf 'completed\n' > "$work/status.txt"
    else
        printf 'failed\n' > "$work/status.txt"
    fi
    return "$code"
}

date -Is > "$SUPERVISOR/started_at.txt"
run_one axisfix_filtered_originalintraorth_gpu1_20261024 1 & p1=$!
run_one axisfix_filtered_existingqueue_gpu2_20261024 2 & p2=$!
run_one axisfix_filtered_equalquota_gpu3_20261024 3 & p3=$!
wait "$p1"; c1=$?
wait "$p2"; c2=$?
wait "$p3"; c3=$?
"$PYTHON" transport_migration/report_axis_balance_20261024.py \
    > "$SUPERVISOR/report.log" 2>&1
date -Is > "$SUPERVISOR/finished_at.txt"
printf 'GPU1=%s\nGPU2=%s\nGPU3=%s\n' "$c1" "$c2" "$c3" \
    > "$SUPERVISOR/result.txt"
[[ "$c1" -eq 0 && "$c2" -eq 0 && "$c3" -eq 0 ]]

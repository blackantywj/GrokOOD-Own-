#!/usr/bin/env bash
set -u

REPO_ROOT=/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs
PYTHON=/home/ywj/miniconda3/envs/src/bin/python
B_WORK="$REPO_ROOT/work_dirs/transport_intraorth_balancedqueue_fulltrain_test5_20261024"
C_WORK="$REPO_ROOT/work_dirs/transport_intraorth_balancedqueue_semantic_filtered_test5_20261024"
B_CONFIG="$B_WORK/config.py"
C_CONFIG="$C_WORK/config.py"
SUPERVISOR="$REPO_ROOT/work_dirs/transport_intraorth_balancedqueue_B_then_C_20261024"

mkdir -p "$SUPERVISOR"
cd "$REPO_ROOT" || exit 90

run_one() {
    local label="$1"
    local work="$2"
    local config="$3"
    local code

    if [[ -f "$work/exit_code.txt" ]]; then
        printf 'Refusing to overwrite existing exit code for %s\n' "$label" >&2
        return 90
    fi
    date -Is > "$work/started_at.txt"
    printf 'running\n' > "$work/status.txt"
    printf '%s started at %s\n' "$label" "$(cat "$work/started_at.txt")"

    if PYTHONPATH="$REPO_ROOT:$REPO_ROOT/transport_migration:$REPO_ROOT/tools" \
        CUDA_VISIBLE_DEVICES=4 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
        "$PYTHON" -u transport_migration/run_train.py "$config" \
        --work-dir "$work" --gpu-id 0 --seed 3407 --deterministic \
        > "$work/train.log" 2>&1; then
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
    printf '%s finished at %s with exit code %s\n' \
        "$label" "$(cat "$work/finished_at.txt")" "$code"
    return "$code"
}

date -Is > "$SUPERVISOR/started_at.txt"
printf 'B_then_C_on_physical_GPU_4\n' > "$SUPERVISOR/plan.txt"

if run_one B "$B_WORK" "$B_CONFIG"; then
    :
else
    b_code=$?
    printf 'not_started_B_failed_%s\n' "$b_code" > "$C_WORK/exit_code.txt"
    printf 'not_started\n' > "$C_WORK/status.txt"
    date -Is > "$SUPERVISOR/finished_at.txt"
    printf 'B failed with exit code %s; C was not started.\n' "$b_code" \
        > "$SUPERVISOR/result.txt"
    exit "$b_code"
fi

if run_one C "$C_WORK" "$C_CONFIG"; then
    c_code=0
else
    c_code=$?
fi

date -Is > "$SUPERVISOR/finished_at.txt"
printf 'B exit code: %s\nC exit code: %s\n' \
    "$(cat "$B_WORK/exit_code.txt")" "$c_code" > "$SUPERVISOR/result.txt"
exit "$c_code"

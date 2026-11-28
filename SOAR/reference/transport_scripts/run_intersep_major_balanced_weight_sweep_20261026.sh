#!/usr/bin/env bash
set -u

REPO=/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs
PYTHON=/home/ywj/miniconda3/envs/src/bin/python
ROOT="$REPO/work_dirs/transport_intersep_20261026/major_balanced_weight_sweep"
mkdir -p "$ROOT"
cd "$REPO" || exit 90

run_one() {
    local weight="$1"
    local gpu="$2"
    local tag="weight_${weight//./p}_gpu${gpu}"
    local work="$ROOT/$tag"
    local config="$work/intersep_major_balanced_config.py"
    mkdir -p "$work"
    date -Is > "$work/started_at.txt"
    printf 'running\n' > "$work/status.txt"
    if PYTHONPATH="$work:$REPO:$REPO/tools:$REPO/transport_migration" \
        CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$PYTHON" -u transport_migration/run_train.py \
        "$config" --work-dir "$work" --gpu-id 0 --seed 3407 --deterministic \
        > "$work/train.log" 2>&1; then
        code=0
    else
        code=$?
    fi
    printf '%s\n' "$code" > "$work/exit_code.txt"
    date -Is > "$work/finished_at.txt"
    if [[ "$code" -eq 0 ]]; then printf 'completed\n' > "$work/status.txt"; else printf 'failed\n' > "$work/status.txt"; fi
    return "$code"
}

run_one 0.05 1 & p1=$!
run_one 0.1 2 & p2=$!
run_one 0.2 3 & p3=$!
wait "$p1"; c1=$?
wait "$p2"; c2=$?
wait "$p3"; c3=$?
printf 'weight_0.05_gpu1=%s\nweight_0.1_gpu2=%s\nweight_0.2_gpu3=%s\n' "$c1" "$c2" "$c3" > "$ROOT/result.txt"
[[ "$c1" -eq 0 && "$c2" -eq 0 && "$c3" -eq 0 ]]

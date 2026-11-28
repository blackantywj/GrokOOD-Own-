#!/usr/bin/env bash
set -u
REPO=/storage/disk1/ywj/SLIP-RS/mmdetection_sliprs
PY=/home/ywj/miniconda3/envs/src/bin/python
WORK=$REPO/work_dirs/transport_intersep_20261026/major_balanced_weight_sweep/weight_0p05_gpu1
cd "$REPO" || exit 90
printf 'waiting_for_gpu1\n' > "$WORK/status.txt"
while true; do
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i 1 2>/dev/null | sed '/^[[:space:]]*$/d' | wc -l)
    mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d '[:space:]')
    if [[ "$apps" -eq 0 && "${mem:-99999}" -lt 1000 ]]; then
        break
    fi
    sleep 60
done
printf 'running\n' > "$WORK/status.txt"
env PYTHONPATH="$WORK:$REPO:$REPO/tools:$REPO/transport_migration" \
    CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 "$PY" -u transport_migration/run_train.py \
    "$WORK/intersep_major_balanced_config.py" --work-dir "$WORK" --gpu-id 0 \
    --seed 3407 --deterministic >> "$WORK/train.log" 2>&1
code=$?
printf '%s\n' "$code" > "$WORK/exit_code.txt"
if [[ "$code" -eq 0 ]]; then printf 'completed\n' > "$WORK/status.txt"; else printf 'failed\n' > "$WORK/status.txt"; fi
exit "$code"

#!/usr/bin/env bash
set -euo pipefail

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime=$(cd -- "${EXPERIMENT_ROOT:-$root}" && pwd)
config=${CONFIG:-$runtime/config.py}
work_dir=${WORK_DIR:-$root/work_dirs/soar}

export PYTHONPATH="$runtime/source_snapshot:$runtime/source_snapshot/CLIP:$runtime/source_snapshot/tools:$runtime/code"
exec "${PYTHON:-python}" -u -m torch.distributed.run \
  --standalone --nnodes=1 --nproc_per_node="${NPROC_PER_NODE:-2}" --max_restarts=0 \
  "$runtime/source_snapshot/transport_migration/run_train_periodic_ddp.py" \
  "$config" --work-dir "$work_dir" --launcher pytorch --seed "${SEED:-3407}" --deterministic "$@"

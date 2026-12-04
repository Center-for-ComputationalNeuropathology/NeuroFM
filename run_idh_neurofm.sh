#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: bash run_idh_neurofm.sh MANIFEST OUTPUT_DIR" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec python "$script_dir/train_multiclass_balanced.py" \
  --manifest "$1" --output "$2" \
  --data tcga_idh_prediction --encoder neuroFM \
  --mccv 1 --n_classes 2 --lr 0.0001 --warmup_epochs 5 --nepochs 50

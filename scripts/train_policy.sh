#!/bin/bash
# train_policy.sh -- train the flow-matching policy (CUDA only)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}

echo "=== stage 1: behaviour cloning ==="
$PY src/train_policy.py \
    --data data/train_mixed.npz \
    --out models/policy_flat_bc.pt \
    --epochs 1200

echo
echo "=== stage 2: fine-tune with lateral and combined data ==="
$PY src/train_policy.py \
    --data data/train_mixed.npz data/train_lateral.npz data/train_turning.npz data/train_combined.npz \
    --init models/policy_flat_bc.pt \
    --out models/policy_flat.pt \
    --epochs 700 --lr 4e-5

echo
echo "done: models/policy_flat.pt"

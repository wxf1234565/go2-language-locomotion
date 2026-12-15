#!/bin/bash
# collect_data.sh -- collect expert demonstrations (MuJoCo only)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}

echo "=== mixed data: forward / turn / lateral mixture ==="
$PY src/collect.py --episodes 200 --mode mixed --out data/train_mixed.npz

echo
echo "=== pure lateral (command region absent from mixed data) ==="
$PY src/collect.py --episodes 80 --mode lateral --out data/train_lateral.npz

echo
echo "=== pure turning and three-axis combinations ==="
$PY src/collect.py --episodes 100 --mode turning --out data/train_turning.npz
$PY src/collect.py --episodes 100 --mode combined --out data/train_combined.npz

echo
echo "done: data/*.npz"

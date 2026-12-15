#!/bin/bash
# evaluate.sh -- evaluate text-to-command module, policy and end-to-end pipeline
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}

echo "=== text-to-command module ==="
$PY src/evaluate.py --mode text_command \
    --text-model models/text_command.pt \
    --out results/metrics/text_command.json

echo
echo "=== policy ==="
$PY src/evaluate.py --mode policy \
    --policy models/policy_flat.pt \
    --out results/metrics/policy.json

echo
echo "=== end-to-end ==="
$PY src/evaluate.py --mode e2e \
    --policy models/policy_flat.pt \
    --text-model models/text_command.pt \
    --out results/metrics/e2e.json

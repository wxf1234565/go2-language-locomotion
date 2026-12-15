#!/bin/bash
# train_text_command.sh -- train the text-to-command module (CUDA only)
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python}

# The encoder must be downloaded first:
#   export HF_ENDPOINT=https://hf-mirror.com
#   python -c "from huggingface_hub import snapshot_download; \
#     snapshot_download('BAAI/bge-base-zh-v1.5', local_dir='models/bge-base-zh')"

echo "=== train the default checkpoint ==="
$PY src/train_text_command.py \
    --data data/train.json \
    --bge models/bge-base-zh \
    --out models/text_command.pt \
    --epochs 2500 --seed 0

echo
echo "=== train two extra seeds (variance check) ==="
for s in 1 2; do
  $PY src/train_text_command.py \
      --data data/train.json \
      --bge models/bge-base-zh \
      --out models/text_command_seed${s}.pt \
      --epochs 2500 --seed $s
done

echo
echo "=== evaluate the default checkpoint ==="
$PY src/evaluate.py --mode text_command --text-model models/text_command.pt

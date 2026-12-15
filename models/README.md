# Models

## Checkpoints

| File | Size | Description |
|---|---|---|
| `text_command.pt` | 0.8 MB | Text-to-command module: BGE-base encoder (frozen) + projection MLP |
| `policy_flat.pt` | 3.5 MB | Flow-matching policy, flat ground |
| `policy_slope.pt` | 3.5 MB | Flow-matching policy, cross slope |
| `policy_stairs.pt` | 3.5 MB | Flow-matching policy, steep crossed stairs |

## Usage

```python
from src.text_command import TextToCmd
from src.policy import load_policy

text_to_cmd = TextToCmd("models/text_command.pt")
policy = load_policy("models/policy_flat.pt")

cmd = text_to_cmd("以0.8米每秒向前走")   # [0.80, 0.00, 0.01]
```

## Sizes

| Component | Parameters |
|---|---|
| bge-base-zh-v1.5 (frozen) | 102 M |
| Projection MLP (768→256→3) | 0.20 M |
| Flow policy | 0.887 M |

## External assets

Not redistributed by this repository:

- **Expert teacher** (CTS MoE) — from [wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab).
  Clone into `third_party/go2_rl_gym`; checkpoints live in `deploy/pre_train/go2/`.
- **Text encoder** `bge-base-zh-v1.5` — download with:

```bash
export HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('BAAI/bge-base-zh-v1.5', local_dir='models/bge-base-zh')"
```

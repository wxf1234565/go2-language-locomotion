# Go2-Loco: Text-Conditioned Quadruped Locomotion via Flow-Matching Imitation Learning

[Videos](./results/videos)    [Architecture](./docs/architecture.md)

## Introduction
We present Go2-Loco, a text-conditioned locomotion pipeline for the Unitree Go2 quadruped, trained and evaluated entirely in MuJoCo. A Chinese text instruction is encoded by a BGE model and a small MLP into a velocity command `(vx, vy, wz)`; a flow-matching policy then maps the command together with a 10-frame proprioceptive history to joint targets at 50 Hz, which a PD controller tracks at 500 Hz. The policy is distilled from a pre-trained mixture-of-experts expert (CTS-MoE) and fine-tuned for terrain: a cross slope and steep crossed stairs. The text-to-command module and the policy are trained independently, so either can be replaced without retraining the other.

![](./docs/frame.png)

## Install
```bash
git clone https://github.com/xufeng-wang/go2-loco.git && cd go2-loco
conda create -n go2loco python=3.10 && conda activate go2loco
pip install -r requirements.txt
```

The expert teacher and the text encoder are not redistributed:

```bash
# expert teacher (CTS-MoE)
git clone --depth 1 -b gym https://github.com/wty-yy/go2_rl_lab.git third_party/go2_rl_gym

# text encoder
export HF_ENDPOINT=https://hf-mirror.com
python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('BAAI/bge-base-zh-v1.5', local_dir='models/bge-base-zh')"
```

## Usage
```bash
# text-driven locomotion
python src/demo.py --text "以0.8米每秒向前走"

# record a video: flat / cross slope / steep crossed stairs
python src/demo.py --text "以1.0米每秒向前走" --terrain cross_slope.xml --video slope.mp4
python src/demo.py --text "以1.0米每秒向前走" --terrain cross_stairs.xml --video stairs.mp4

# streaming commands: forward -> turn -> sidestep
python src/streaming.py --script scripts/flat_three_commands.json

# evaluation
python src/evaluate.py --mode text_command
python src/evaluate.py --mode policy

# training
bash scripts/collect_data.sh        # collect expert demonstrations
bash scripts/train_policy.sh        # train the flow-matching policy
bash scripts/train_text_command.sh  # train the text-to-command module
bash scripts/record_video.sh        # record demo videos
```

Datasets and checkpoints are released in `data/` and `models/`.

## Results

### Demo videos
Demo videos are in [`results/videos`](./results/videos); they are imitation-learning demonstration results produced by the flow-matching student policy distilled from the expert teacher. The release covers three tasks:

- **Flat ground** — forward, turning, lateral, combined and sequential commands, stopping, and streaming instruction switching.
- **Cross slope** — climbing and descending the slope.
- **Steep stairs** — climbing and descending the crossed stairs.

### Numbers

All numbers are measured in MuJoCo. Terrain results: 50 trials × 20 s at `vx = 1.0` from `x = −0.5`.

| Terrain | Expert | Expert distance | Student | Student distance |
|---|---|---|---|---|
| `flat.xml` (flat ground) | 50/50 (100%) | 18.5 m | **50/50 (100%)** | 18.8 m |
| `cross_slope.xml` (smooth slope) | 50/50 (100%) | 16.98 m | **50/50 (100%)** | 16.36 m |
| `cross_stairs.xml` (20 cm steps) | 50/50 (100%) | 15.28 m | **36/50 (72%)** | 15.19 m |

**Crossed stairs — BC only vs. + DAgger** (50 trials each):

| Checkpoint | Parameters | Success | Mean survival |
|---|---|---|---|
| Expert teacher (reference) | 1.29 M | 50/50 (100%) | 20 s |
| BC only | 0.887 M | 23/50 (46%) | 10.2 s |
| + DAgger | 0.887 M | 36/50 (72%) | 14.7 s |


## Acknowledgement
[wty-yy/go2_rl_lab](https://github.com/wty-yy/go2_rl_lab): expert teacher (CTS MoE)

[DMLoco](https://github.com/queenxy/DMLoco): text-to-command alignment design

[π0](https://www.physicalintelligence.company/blog/pi0): flow-matching action head

## License
MIT. Third-party weights retain their original licenses.

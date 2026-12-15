"""
train_policy.py -- train the flow-matching policy (CUDA only).

Must not import mujoco.

Usage:
    python src/train_policy.py --data data/train_mixed.npz --out models/policy.pt
    python src/train_policy.py --data a.npz b.npz --init models/policy.pt
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src.policy import FlowMLP, flow_loss


def load_npz(paths):
    """加载并合并多个 npz"""
    O, A = [], []
    for p in paths:
        d = np.load(p)
        O.append(d["obs_hist"].reshape(-1, C.COND_DIM))
        A.append(d["action"])
    return np.concatenate(O, 0), np.concatenate(A, 0)


def train(data_paths, out, epochs=600, lr=1e-3, batch=256, init=None,
          seed=0, steps_eval=4, verbose=True):
    O, A = load_npz(data_paths)
    if verbose:
        print(f"  数据 {len(O)} 帧  (来自 {len(data_paths)} 个文件)")

    Ot = torch.tensor(O)
    At = torch.tensor(A, dtype=torch.float32)
    idx = np.random.default_rng(seed).permutation(len(Ot))
    n_val = max(200, len(Ot) // 10)
    va, tr = idx[:n_val], idx[n_val:]
    Ova, Ava = Ot[va].to(C.DEVICE), At[va].to(C.DEVICE)

    model = FlowMLP().to(C.DEVICE)
    if init and Path(init).exists():
        ck = torch.load(init, map_location=C.DEVICE)
        model.load_state_dict(ck["model"])
        if verbose:
            print(f"  从 {init} 热启动")
    elif verbose:
        print("  从零开始训练")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(Ot[tr], At[tr]),
        batch_size=batch, shuffle=True)

    for ep in range(epochs):
        model.train()
        tot = 0.0
        for xb, ab in dl:
            xb, ab = xb.to(C.DEVICE), ab.to(C.DEVICE)
            loss = flow_loss(model, ab, xb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item()
        sch.step()
        if verbose and (ep + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                pred = model.sample(Ova[:512], steps=steps_eval)
                mae = (pred - Ava[:512]).abs().mean().item()
            print(f"  ep {ep+1:>4}/{epochs}  loss={tot/len(dl):.4f}  "
                  f"val_MAE={mae:.4f}", flush=True)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cond_dim": C.COND_DIM,
                "hist": C.HISTORY_LEN, "steps": steps_eval}, out)
    print(f"  保存 → {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", default="models/policy.pt")
    ap.add_argument("--epochs", type=int, default=600)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--init", default=None, help="热启动权重")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("=" * 70)
    print("训练 Flow Matching 策略")
    print("=" * 70)
    train(a.data, a.out, a.epochs, a.lr, a.batch, a.init, a.seed)


if __name__ == "__main__":
    main()

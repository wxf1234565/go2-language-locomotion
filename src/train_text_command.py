"""
train_text_command.py -- train the text-to-command module (CUDA only).

The BGE encoder is frozen; only the 2-layer projection is trained with
MSE(pred, cmd).

Usage:
    python src/train_text_command.py --data data/train.json --out models/text_command.pt
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src.text_command import CmdMLP, TextEncoder


def train(data_path, out, epochs=2500, lr=1e-3, batch=128,
          bge=None, seed=0, verbose=True):
    data = json.load(open(data_path, encoding="utf-8"))
    if verbose:
        print(f"  训练数据 {len(data)} 条")

    enc = TextEncoder(bge or C.BGE_BASE)
    if verbose:
        print(f"  编码器 {enc.model.config.hidden_size} 维（冻结）")
    E = enc.encode([d["text"] for d in data])
    Cmd = torch.tensor([d["cmd"] for d in data], dtype=torch.float32)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(E))
    n_val = max(40, len(E) // 10)
    va, tr = idx[:n_val], idx[n_val:]
    A, B = E[tr].to(C.DEVICE), Cmd[tr].to(C.DEVICE)
    Av, Bv = E[va].to(C.DEVICE), Cmd[va].to(C.DEVICE)

    torch.manual_seed(seed)
    net = CmdMLP(in_dim=E.shape[1]).to(C.DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    dl = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(A, B),
                                     batch_size=batch, shuffle=True)

    for ep in range(epochs):
        net.train()
        tot = 0.0
        for eb, cb in dl:
            loss = F.mse_loss(net(eb), cb)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        sch.step()
        if verbose and (ep + 1) % 500 == 0:
            net.eval()
            with torch.no_grad():
                mae = (net(Av) - Bv).abs().mean().item()
            print(f"  ep {ep+1:>4}/{epochs}  loss={tot/len(dl):.5f}  "
                  f"val_MAE={mae:.4f}", flush=True)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "in_dim": int(E.shape[1]),
                "bge": bge or C.BGE_BASE, "seed": seed}, out)
    print(f"  保存 → {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/train.json")
    ap.add_argument("--out", default="models/text_command.pt")
    ap.add_argument("--epochs", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--bge", default=None, help="编码器路径，默认 bge-base")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("=" * 70)
    print("训练语言模块")
    print("=" * 70)
    train(a.data, a.out, a.epochs, a.lr, a.batch, a.bge, a.seed)


if __name__ == "__main__":
    main()

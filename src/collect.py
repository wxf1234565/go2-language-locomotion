"""
collect.py -- collect demonstrations from the expert teacher (MuJoCo only).

This module must not be imported by a CUDA training process; simulation and
training always run in separate processes.

Usage:
    python src/collect.py --episodes 200 --out data/train_mixed.npz
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src import env as E


def load_teacher(path: str = None, device: str = "cpu"):
    """Load the TorchScript expert policy."""
    import torch
    path = path or C.TEACHER_PT
    if not Path(path).exists():
        raise FileNotFoundError(
            f"expert checkpoint not found: {path}\n"
            f"clone go2_rl_gym and set GO2_TEACHER, or place the checkpoint "
            f"at the default location")
    model = torch.jit.load(path, map_location=device)
    model.eval()
    return model


def sample_cmd(rng, mode: str = "mixed"):
    """Sample a command for the requested behaviour region.

    mixed   : mostly forward locomotion
    lateral : pure lateral motion (vx = 0)
    turning : pure in-place turning
    combined: all three axes active
    """
    if mode == "mixed":
        return np.array([rng.uniform(0.3, 1.2),
                         rng.choice([-1, 1]) * rng.uniform(0, 0.4),
                         rng.choice([-1, 1]) * rng.uniform(0, 0.8)],
                        np.float32)
    if mode == "lateral":
        return np.array([0.0, rng.choice([-1, 1]) * rng.uniform(0.2, 0.5),
                         0.0], np.float32)
    if mode == "turning":
        return np.array([0.0, 0.0,
                         rng.choice([-1, 1]) * rng.uniform(0.2, 1.0)],
                        np.float32)
    if mode == "combined":
        return np.array([rng.uniform(0.3, 1.0),
                         rng.choice([-1, 1]) * rng.uniform(0.15, 0.5),
                         rng.choice([-1, 1]) * rng.uniform(0.2, 1.0)],
                        np.float32)
    raise ValueError(mode)


def collect(n_episodes=200, steps=190, mode="standard", sigma=0.05,
            seed=0, out="data/train_mixed.npz", verbose=True):
    """Collect (observation history, action) pairs from the expert.

    sigma: additive Gaussian noise on expert actions. A deterministic expert
    yields a unimodal target distribution, which degenerates a generative
    policy into a regressor; the noise restores multi-modality.
    """
    import mujoco
    import torch
    rng = np.random.default_rng(seed)
    teacher = load_teacher()
    m, d = E.make_env("flat.xml")

    obs_hist, actions, cmds = [], [], []
    falls = 0
    for ep in range(n_episodes):
        cmd = sample_cmd(rng, mode)
        E.reset_pose(m, d)
        last = np.zeros(C.ACTION_DIM, np.float32)
        hist = []
        for t in range(steps):
            obs45 = E.build_obs45(d, cmd, last)
            hist.append(obs45.copy())
            if len(hist) > C.HISTORY_LEN:
                hist.pop(0)
            with torch.no_grad():
                a = teacher(torch.from_numpy(obs45).unsqueeze(0))
            if isinstance(a, tuple):
                a = a[0]
            a = a.detach().numpy().squeeze().astype(np.float32)
            a = a + rng.normal(0, sigma, C.ACTION_DIM).astype(np.float32)
            last = a
            if t >= C.HISTORY_LEN:
                obs_hist.append(np.stack(hist))
                actions.append(a)
                cmds.append(cmd.copy())
            E.step_pd(m, d, a)
            if E.is_fallen(m, d):
                falls += 1
                break
        if verbose and (ep + 1) % 50 == 0:
            print(f"  episode {ep+1}/{n_episodes}  frames {len(actions)}  "
                  f"falls {falls}", flush=True)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, obs_hist=np.array(obs_hist, np.float32),
                        action=np.array(actions, np.float32),
                        cmd=np.array(cmds, np.float32))
    print(f"  collected {len(actions)} frames, {falls}/{n_episodes} episodes "
          f"ended in a fall")
    print(f"  saved -> {out}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--steps", type=int, default=190)
    ap.add_argument("--mode", default="standard",
                    choices=["standard", "lateral", "turn", "combo"])
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/train_mixed.npz")
    a = ap.parse_args()
    print("=" * 70)
    print(f"Collecting demonstrations (mode={a.mode}, {a.episodes} episodes)")
    print("=" * 70)
    collect(a.episodes, a.steps, a.mode, a.sigma, a.seed, a.out)


if __name__ == "__main__":
    main()

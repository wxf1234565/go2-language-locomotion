"""
streaming.py -- streaming command control.

Unlike demo.py, which executes a single instruction, this controller accepts a
new instruction at any time while the robot is moving.

Three properties:
  1. hot switching: update_instruction() may be called at any timestep
  2. smooth command: the active command moves toward the target by at most
     `ramp` per step, avoiding a discontinuity the policy was never trained on
  3. low latency: parsing is ~10 ms and action generation ~2 ms, both well
     below the 20 ms control period

Usage:
    python src/streaming.py --script scripts/stream_demo.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src import env as E
from src.text_command import TextToCmd
from src.policy import load_policy


class StreamingController:
    """Holds the active and target command; smooths the transition."""

    def __init__(self, policy, text_to_cmd, ramp: float = 0.15,
                 steps: int = C.FLOW_STEPS, device: str = None):
        self.policy = policy
        self.t2c = text_to_cmd
        self.ramp = ramp
        self.steps = steps
        self.device = device or C.DEVICE
        self.cmd = np.zeros(3, np.float32)      # command currently applied
        self.target = np.zeros(3, np.float32)   # command of latest instruction
        self.last_text = ""
        self.last_latency_ms = 0.0

    def update_instruction(self, text: str):
        """Parse a new instruction; callable at any timestep."""
        t0 = time.perf_counter()
        c = self.t2c(text)
        self.last_latency_ms = (time.perf_counter() - t0) * 1000
        self.target = np.asarray(c, np.float32)
        self.last_text = text
        return self.target

    def step(self, hist45):
        """Advance 20 ms: smooth the command, then generate the action."""
        self.cmd = self.cmd + np.clip(self.target - self.cmd,
                                      -self.ramp, self.ramp)
        h = hist45.copy()
        # NOTE: overwrite the command channels with the smoothed command,
        # otherwise the policy sees an inconsistent command history.
        for i in range(h.shape[0]):
            h[i, 6:9] = self.cmd * np.array(C.CMD_SCALE, np.float32)
        x = torch.tensor(h.reshape(1, -1), dtype=torch.float32,
                         device=self.device)
        with torch.no_grad():
            return self.policy.sample(x, steps=self.steps)[0].cpu().numpy()


def run_stream(script, policy, t2c, ramp=0.15, steps=C.FLOW_STEPS,
               duration=None, video=None, verbose=True):
    """Execute a script of (time_s, instruction) pairs."""
    ctrl = StreamingController(policy, t2c, ramp, steps)
    m, d = E.make_env("flat.xml")
    E.reset_pose(m, d)

    rend = None
    if video:
        from src.demo import Renderer
        rend = Renderer(m)

    duration = duration or (script[-1][0] + 3.0 if script else 10.0)
    n = int(duration / C.CTRL_DT)
    last = np.zeros(C.ACTION_DIM, np.float32)
    hist = []
    log = []
    si = 0
    latencies = []
    fell = False
    t = 0

    for t in range(n):
        now = t * C.CTRL_DT
        if si < len(script) and now >= script[si][0] - 1e-6:
            c = ctrl.update_instruction(script[si][1])
            latencies.append(ctrl.last_latency_ms)
            if verbose:
                print(f"  t={now:>5.2f}s  \"{script[si][1]}\" -> "
                      f"[{c[0]:>5.2f},{c[1]:>5.2f},{c[2]:>5.2f}] "
                      f"({ctrl.last_latency_ms:.1f} ms)")
            si += 1

        obs45 = E.build_obs45(d, ctrl.cmd, last)
        hist.append(obs45.copy())
        if len(hist) > C.HISTORY_LEN:
            hist.pop(0)
        a = ctrl.step(np.stack(hist)) if len(hist) == C.HISTORY_LEN \
            else np.zeros(C.ACTION_DIM, np.float32)
        last = a
        E.step_pd(m, d, a)
        v, w = E.body_velocity(d)
        log.append({"t": now, "vx": float(v[0]), "vy": float(v[1]),
                    "wz": float(w[2]),
                    "cmd_vx": float(ctrl.cmd[0]),
                    "cmd_vy": float(ctrl.cmd[1]),
                    "cmd_wz": float(ctrl.cmd[2]),
                    "z": float(d.qpos[2])})
        if rend:
            rend.add(d)
        if E.is_fallen(m, d):
            fell = True
            if verbose:
                print(f"  FALL at {now:.2f}s")
            break

    dur = (t + 1) * C.CTRL_DT
    if rend:
        rend.save(video)

    cmds = np.array([[x["cmd_vx"], x["cmd_vy"], x["cmd_wz"]] for x in log])
    smooth = float(np.abs(np.diff(cmds, axis=0)).mean()) if len(cmds) > 1 else 0

    out = {"log": log, "script": [list(x) for x in script],
           "fell": fell, "duration": dur,
           "latency_ms_avg": float(np.mean(latencies)) if latencies else 0,
           "latency_ms_list": latencies,
           "cmd_smooth": smooth}
    if verbose:
        print(f"\n  ran {dur:.1f}s  fall: {'yes' if fell else 'no'}")
        if latencies:
            print(f"  parse latency: mean {out['latency_ms_avg']:.1f} ms, "
                  f"first {latencies[0]:.0f} ms")
        print(f"  command step change: {smooth:.4f} (limit {ramp})")
    return out


def main():
    ap = argparse.ArgumentParser(description="Streaming command control")
    ap.add_argument("--script", default=None,
                    help="JSON: [[time_s, instruction], ...]")
    ap.add_argument("--policy", default=str(C.MODEL_DIR / "policy_flat.pt"))
    ap.add_argument("--text-model", default=str(C.MODEL_DIR / "text_command.pt"))
    ap.add_argument("--ramp", type=float, default=0.15)
    ap.add_argument("--steps", type=int, default=C.FLOW_STEPS)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--video", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.script and Path(args.script).exists():
        raw = json.load(open(args.script, encoding="utf-8"))
        script = [(float(x[0]), str(x[1])) for x in raw]
    else:
        script = [
            (0.0, "以0.6米每秒向前走"),
            (3.0, "向左转0.5弧度每秒"),
            (6.0, "以0.8米每秒向前走"),
            (9.0, "向左横移0.4米每秒"),
            (12.0, "停下"),
        ]

    print("=" * 78)
    print("Streaming command control")
    print("=" * 78)
    policy = load_policy(args.policy)
    t2c = TextToCmd(args.text_model)
    out = run_stream(script, policy, t2c, args.ramp, args.steps,
                     args.duration, args.video)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(args.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  results -> {args.out}")


if __name__ == "__main__":
    main()

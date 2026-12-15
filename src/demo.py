"""
demo.py -- drive the robot from a text instruction, optionally recording video.

Usage:
  python src/demo.py --text "以0.8米每秒向前走"
  python src/demo.py --text "向左横移0.3米每秒" --video out.mp4
  python src/demo.py --text "以1.0米每秒向前走" --terrain cross_slope.xml
"""
import argparse
import json
import os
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


class Renderer:
    """Offscreen MuJoCo renderer (osmesa, no window)."""

    def __init__(self, m, width=640, height=480, fps=50):
        import mujoco
        self.m, self.fps = m, fps
        self.renderer = mujoco.Renderer(m, height=height, width=width)
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.camera.distance = 2.2
        self.camera.elevation = -18
        self.camera.azimuth = 135
        self.camera.lookat[:] = [0, 0, 0.35]
        self.frames = []

    def add(self, d):
        if not self.frames:
            self.camera.lookat[:] = d.qpos[:3]
        else:
            self.camera.lookat[:] = (
                0.85 * np.array(self.camera.lookat) + 0.15 * d.qpos[:3])
        self.renderer.update_scene(d, camera=self.camera)
        self.frames.append(self.renderer.render().copy())

    def save(self, path, stride=2):
        if not self.frames:
            print("  no frames to save")
            return
        import imageio.v2 as imageio
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(path, fps=self.fps / stride,
                                    codec="libx264", quality=8,
                                    macro_block_size=1)
        for i in range(0, len(self.frames), stride):
            writer.append_data(self.frames[i])
        writer.close()
        print(f"  video: {path} ({len(self.frames)//stride} frames)")


def run_text(text, policy, t2c, duration=8.0, video=None, steps=4,
             verbose=True, terrain="flat.xml", camera=None):
    """Execute one instruction and return statistics.

    terrain: XML file name under resources/robots/go2
    camera : optional (distance, elevation, azimuth) for rendering
    """
    m, d = E.make_env(terrain)
    E.reset_pose(m, d)
    rend = Renderer(m) if video else None
    if rend and camera:
        (rend.camera.distance,
         rend.camera.elevation,
         rend.camera.azimuth) = camera

    cmd = t2c(text)
    last = np.zeros(C.ACTION_DIM, np.float32)
    hist = []
    vxs, vys, wzs = [], [], []
    zmax = z0 = d.qpos[2]
    fell = False
    n = int(duration / C.CTRL_DT)

    for t in range(n):
        obs45 = E.build_obs45(d, cmd, last)
        hist.append(obs45.copy())
        if len(hist) > C.HISTORY_LEN:
            hist.pop(0)
        if len(hist) == C.HISTORY_LEN:
            x = torch.tensor(np.stack(hist).reshape(1, -1),
                             dtype=torch.float32, device=C.DEVICE)
            with torch.no_grad():
                a = policy.sample(x, steps=steps)[0].cpu().numpy()
        else:
            a = np.zeros(C.ACTION_DIM, np.float32)
        last = a
        E.step_pd(m, d, a)
        v, w = E.body_velocity(d)
        vxs.append(v[0]); vys.append(v[1]); wzs.append(w[2])
        zmax = max(zmax, d.qpos[2])
        if rend:
            rend.add(d)
        if E.is_fallen(m, d):
            fell = True
            break

    k = max(1, int(3.0 / C.CTRL_DT))
    out = {
        "text": text,
        "terrain": terrain,
        "cmd": [float(x) for x in cmd],
        "vx": float(np.mean(vxs[-k:])),
        "vy": float(np.mean(vys[-k:])),
        "wz": float(np.mean(wzs[-k:])),
        "distance": float(np.linalg.norm(d.qpos[:2] - np.array([0.0, 0.0]))),
        "climb": float(zmax - z0),
        "fell": fell,
        "duration": (t + 1) * C.CTRL_DT,
    }
    if verbose:
        print(f"  {text[:28]:<30} cmd[{cmd[0]:>5.2f},{cmd[1]:>5.2f},"
              f"{cmd[2]:>5.2f}] -> vx{out['vx']:>5.2f} vy{out['vy']:>5.2f} "
              f"wz{out['wz']:>5.2f}  dist{out['distance']:>5.2f}m "
              f"climb{out['climb']:>5.2f}m"
              f"{'  FALL' if fell else ''}")
    if rend:
        if video is None:
            video = f"results/videos/demo_{int(time.time())}.mp4"
        rend.save(video)
        out["video"] = video
    return out


def main():
    ap = argparse.ArgumentParser(description="Text-driven quadruped locomotion")
    ap.add_argument("--text", type=str, default=None)
    ap.add_argument("--texts", nargs="*", default=None)
    ap.add_argument("--policy", default=None,
                    help="checkpoint (default: chosen from --terrain)")
    ap.add_argument("--text-model", default=str(C.MODEL_DIR / "text_command.pt"))
    ap.add_argument("--terrain", default="flat.xml",
                    help="flat.xml | cross_slope.xml | cross_stairs.xml")
    ap.add_argument("--duration", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=C.FLOW_STEPS)
    ap.add_argument("--video", default=None)
    ap.add_argument("--json", default=None)
    ap.add_argument("--cam-dist", type=float, default=None,
                    help="camera distance (default 2.2)")
    ap.add_argument("--cam-elev", type=float, default=None,
                    help="camera elevation in degrees (default -18)")
    ap.add_argument("--cam-azim", type=float, default=None,
                    help="camera azimuth in degrees (default 135)")
    args = ap.parse_args()

    terrain_policy = {
        "flat.xml": "policy_flat.pt",
        "cross_slope.xml": "policy_slope.pt",
        "cross_stairs.xml": "policy_stairs.pt",
    }
    policy_path = args.policy or str(
        C.MODEL_DIR / terrain_policy.get(args.terrain, "policy_flat.pt"))

    print("=" * 78)
    print("Text-driven quadruped locomotion")
    print("=" * 78)
    print(f"  policy : {policy_path}")
    print(f"  text model: {args.text_model}")
    print(f"  terrain: {args.terrain}")
    print()

    policy = load_policy(policy_path)
    t2c = TextToCmd(args.text_model)

    texts = args.texts or ([args.text] if args.text else [
        "以0.8米每秒向前走", "慢慢往前走", "向左转0.5弧度每秒",
        "向左横移0.3米每秒", "以0.5米每秒前进，同时向左转0.5弧度每秒", "停下",
    ])

    cam = None
    if args.cam_dist is not None or args.cam_elev is not None \
            or args.cam_azim is not None:
        cam = (args.cam_dist if args.cam_dist is not None else 2.2,
               args.cam_elev if args.cam_elev is not None else -18.0,
               args.cam_azim if args.cam_azim is not None else 135.0)

    results = []
    for i, t in enumerate(texts):
        v = args.video
        if v and len(texts) > 1:
            stem, suf = os.path.splitext(v)
            v = f"{stem}_{i}{suf}"
        results.append(run_text(t, policy, t2c, args.duration, v, args.steps,
                                terrain=args.terrain, camera=cam))

    n_fall = sum(r["fell"] for r in results)
    print(f"\n  {len(results)} instructions, {n_fall} fall(s)")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(args.json, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"  results -> {args.json}")


if __name__ == "__main__":
    main()

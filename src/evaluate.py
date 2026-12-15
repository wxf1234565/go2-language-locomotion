"""
evaluate.py -- evaluation entry point.

Three modes:
  1. text_command: text -> cmd, reports ID/OOD accuracy on the 202-instruction set
  2. policy:   fixed cmd in MuJoCo, reports tracking error and falls
  3. e2e:      text -> cmd -> policy -> action

Usage:
  python src/evaluate.py --mode text_command
  python src/evaluate.py --mode policy
  python src/evaluate.py --mode e2e
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config as C
from src import env as E

PASS_THRESHOLD = 0.15      # mean absolute error per instruction


# ----------------------------------------------------------------------
# 1. text-to-command module
# ----------------------------------------------------------------------
def eval_text_command(ckpt=None, test_path=None, verbose=True):
    from src.text_command import TextToCmd
    ckpt = ckpt or str(C.MODEL_DIR / "text_command.pt")
    test_path = test_path or str(C.DATA_DIR / "test.json")
    test = json.load(open(test_path, encoding="utf-8"))
    t2c = TextToCmd(ckpt)

    gold = np.array([x["cmd"] for x in test], np.float32)
    pred = np.stack([t2c(x["text"]) for x in test])
    err = np.abs(pred - gold).mean(1)
    ty = np.array([x["type"] for x in test])
    grp = np.array([x["group"] for x in test])

    res = {}
    for t in ("id", "ood", None):
        m = np.ones(len(err), bool) if t is None else (ty == t)
        res[t or "all"] = {"n": int(m.sum()),
                           "pass": int((err[m] < PASS_THRESHOLD).sum()),
                           "mae": float(err[m].mean())}
    if verbose:
        print("=" * 70)
        print("Text-to-command module evaluation")
        print("=" * 70)
        print(f"  {'group':<18}{'n':>5}{'MAE':>9}{'pass':>11}")
        print("  " + "-" * 45)
        for g in dict.fromkeys(grp):
            m = grp == g
            print(f"  {g:<18}{m.sum():>5}{err[m].mean():>9.4f}"
                  f"{(err[m] < PASS_THRESHOLD).sum():>7}/{m.sum()}")
        print("  " + "-" * 45)
        for t in ("id", "ood"):
            r = res[t]
            print(f"  {t.upper():<18}{r['n']:>5}{r['mae']:>9.4f}"
                  f"{r['pass']:>7}/{r['n']}  ({r['pass']/r['n']:.0%})")
        r = res["all"]
        print(f"  {'all':<18}{r['n']:>5}{r['mae']:>9.4f}"
              f"{r['pass']:>7}/{r['n']}  ({r['pass']/r['n']:.0%})")

        print(f"\n  failures (error > {PASS_THRESHOLD}):")
        k = 0
        for i in np.argsort(-err):
            if err[i] < PASS_THRESHOLD:
                break
            x = test[i]
            print(f"    {x['text'][:32]:<34} pred"
                  f"[{pred[i][0]:>5.2f},{pred[i][1]:>5.2f},"
                  f"{pred[i][2]:>5.2f}] gold{x['cmd']} err={err[i]:.2f}")
            k += 1
            if k >= 12:
                break
    return res


# ----------------------------------------------------------------------
# 2. policy
# ----------------------------------------------------------------------
CAP_CASES = [
    ((0.0, 0.0, 0.3), "turn left 0.3"), ((0.0, 0.0, -0.3), "turn right 0.3"),
    ((0.0, 0.0, 0.8), "turn left 0.8"), ((0.0, 0.0, -0.8), "turn right 0.8"),
    ((0.0, 0.3, 0.0), "sidestep left 0.3"),
    ((0.0, -0.3, 0.0), "sidestep right 0.3"),
    ((0.3, 0.0, 0.0), "forward 0.3"), ((0.8, 0.0, 0.0), "forward 0.8"),
    ((1.2, 0.0, 0.0), "forward 1.2"),
    ((0.5, 0.0, 0.5), "forward + turn left"),
    ((0.5, 0.0, -0.5), "forward + turn right"),
    ((0.5, 0.3, 0.0), "forward + sidestep left"),
    ((0.5, -0.3, 0.0), "forward + sidestep right"),
    ((0.5, 0.3, 0.5), "combined left"),
    ((0.5, -0.3, -0.5), "combined right"),
]


def run_cmd(policy, cmd, duration=8.0, steps=None, terrain="flat.xml"):
    """Run one fixed command, return measured velocity and fall flag."""
    steps = steps or C.FLOW_STEPS
    m, d = E.make_env(terrain)
    E.reset_pose(m, d)
    last = np.zeros(C.ACTION_DIM, np.float32)
    hist = []
    vxs, vys, wzs = [], [], []
    fell = False
    t = 0
    for t in range(int(duration / C.CTRL_DT)):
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
        if E.is_fallen(m, d):
            fell = True
            break
    k = max(1, int(3.0 / C.CTRL_DT))
    return (float(np.mean(vxs[-k:])), float(np.mean(vys[-k:])),
            float(np.mean(wzs[-k:])), fell)


def eval_policy(ckpt=None, reps=3, steps=None, verbose=True):
    from src.policy import load_policy
    ckpt = ckpt or str(C.MODEL_DIR / "policy_flat.pt")
    policy = load_policy(ckpt)
    steps = steps or C.FLOW_STEPS
    if verbose:
        print("=" * 70)
        print(f"Policy evaluation: {Path(ckpt).name} "
              f"({len(CAP_CASES)} skills x {reps})")
        print("=" * 70)
        print(f"  {'skill':<24}{'command':>22}{'measured':>22}{'err':>7}{'fall':>7}")
        print("  " + "-" * 74)
    rows, falls, errs = [], 0, []
    for c, name in CAP_CASES:
        cmd = np.array(c, np.float32)
        rs = [run_cmd(policy, cmd, steps=steps) for _ in range(reps)]
        got = np.array([np.mean([r[i] for r in rs]) for i in range(3)])
        f = sum(r[3] for r in rs)
        falls += f
        e = float(np.abs(got - cmd).mean())
        errs.append(e)
        rows.append({"skill": name, "cmd": list(c),
                     "vx": float(got[0]), "vy": float(got[1]),
                     "wz": float(got[2]), "err": e, "falls": f})
        if verbose:
            print(f"  {name:<24}"
                  f"[{cmd[0]:>5.1f},{cmd[1]:>5.1f},{cmd[2]:>5.1f}]"
                  f"[{got[0]:>6.2f},{got[1]:>6.2f},{got[2]:>6.2f}]"
                  f"{e:>7.2f}{f:>5}/{reps}")
    res = {"falls": falls, "n": len(CAP_CASES) * reps,
           "mae": float(np.mean(errs)), "rows": rows}
    if verbose:
        print(f"\n  falls {falls}/{res['n']}  "
              f"mean tracking error {res['mae']:.3f}")
    return res


# ----------------------------------------------------------------------
# 3. end-to-end
# ----------------------------------------------------------------------
E2E_TEXTS = [
    "慢慢往前走", "以0.8米每秒向前走", "快步向前",
    "以0.5米每秒前进，同时向左转0.5弧度每秒",
    "一边往前走一边往右拐", "向左横移0.3米每秒",
    "中速前进并向左平移", "停下",
    "以最快的速度跑", "前进速度0.35米每秒",
]


def eval_e2e(policy_ckpt=None, text_model_ckpt=None, texts=None, verbose=True):
    from src.text_command import TextToCmd
    from src.policy import load_policy
    policy = load_policy(policy_ckpt or str(
        C.MODEL_DIR / "policy_flat.pt"))
    t2c = TextToCmd(text_model_ckpt or str(C.MODEL_DIR / "text_command.pt"))
    texts = texts or E2E_TEXTS
    if verbose:
        print("=" * 70)
        print("End-to-end: text -> cmd -> action")
        print("=" * 70)
    out = []
    for txt in texts:
        cmd = t2c(txt)
        vx, vy, wz, fell = run_cmd(policy, cmd)
        out.append({"text": txt, "cmd": [float(x) for x in cmd],
                    "vx": vx, "vy": vy, "wz": wz, "fell": fell})
        if verbose:
            print(f"  {txt[:26]:<28} cmd[{cmd[0]:>5.2f},{cmd[1]:>5.2f},"
                  f"{cmd[2]:>5.2f}] -> vx{vx:>5.2f} vy{vy:>5.2f} "
                  f"wz{wz:>5.2f}{'  FALL' if fell else ''}")
    n_fall = sum(r["fell"] for r in out)
    if verbose:
        print(f"\n  {len(out)} instructions, {n_fall} fall(s)")
    return {"rows": out, "falls": n_fall, "n": len(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True,
                    choices=["text_command", "policy", "e2e", "all"])
    ap.add_argument("--policy", default=None)
    ap.add_argument("--text-model", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = {}
    if a.mode in ("text_command", "all"):
        res["text_command"] = eval_text_command(a.text_model)
    if a.mode in ("policy", "all"):
        res["policy"] = eval_policy(a.policy, a.reps, a.steps)
    if a.mode in ("e2e", "all"):
        res["e2e"] = eval_e2e(a.policy, a.text_model)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.out, "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(f"\n  results -> {a.out}")


if __name__ == "__main__":
    main()

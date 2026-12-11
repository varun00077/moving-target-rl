"""Side-by-side GIFs: static-trained baseline vs a fix, on the SAME test episode.

The arm is drawn from MuJoCo's real body positions at every step. Episodes are
the first test episode of each mode (seed 100000), not hand-picked; policies are
seed 0 of each setting.

usage: python animate.py [--fix b_vel] [--ep 0]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from evaluate import SEED0
from mtrl.wrapper import make_env

LABEL = {"baseline": "baseline (static-trained)", "a_moving": "(a) moving-trained",
         "b_vel": "(b) + target velocity", "c_gru": "(c) + GRU prediction"}


def rollout(variant, mode, ep, seed=0):
    run = f"runs/{variant}_s{seed}"
    extra = json.load(open(f"{run}/config.json"))["extra"]
    model = PPO.load(f"{run}/model", device="cpu")
    vn = VecNormalize.load(f"{run}/vecnorm.pkl", DummyVecEnv([lambda: make_env("static", extra)]))
    vn.training = False
    env = make_env(mode, extra)
    obs, _ = env.reset(seed=SEED0 + ep)
    u = env.unwrapped
    bid = [u.model.body(n).id for n in ("body0", "body1", "fingertip")]
    frames = []

    def snap(d):
        frames.append(dict(arm=u.data.xpos[bid, :2].copy(), target=u.data.qpos[2:4].copy(), dist=d))

    snap(np.linalg.norm(u.data.xpos[bid[2], :2] - u.data.qpos[2:4]))
    for _ in range(50):
        obs, _, _, _, info = env.step(model.predict(vn.normalize_obs(obs), deterministic=True)[0])
        snap(info["dist"])
    return frames


def animate(mode, fix, ep, out):
    runs = {v: rollout(v, mode, ep) for v in ("baseline", fix)}
    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
    art = {}
    for ax, v in zip(axes, runs):
        ax.set_xlim(-0.24, 0.24); ax.set_ylim(-0.24, 0.24); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(plt.Circle((0, 0), 0.21, fill=False, ls=":", color="#bbb"))
        ax.set_title(LABEL[v], fontsize=10)
        art[v] = dict(
            trail=ax.plot([], [], color="#e8a0a0", lw=1.5)[0],
            arm=ax.plot([], [], "-o", color="#257de0", lw=4, ms=5, mfc="#1757ac")[0],
            tip=ax.plot([], [], "o", color="#0e3d7e", ms=7)[0],
            ring=ax.add_patch(plt.Circle((0, 0), 0.02, fill=False, color="#d62f2f", lw=1, ls="--")),
            hand=ax.plot([], [], "o", color="#d62f2f", ms=9)[0],
            txt=ax.text(-0.23, -0.225, "", fontsize=9, family="monospace"))
    fig.suptitle(f"target mode: {mode}  (red = hand, dashed ring = 2 cm success zone)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))

    def draw(t):
        for v, fr in runs.items():
            a, f = art[v], fr[t]
            tr = np.array([x["target"] for x in fr[:t + 1]])
            a["trail"].set_data(tr[:, 0], tr[:, 1])
            a["arm"].set_data(f["arm"][:, 0], f["arm"][:, 1])
            a["tip"].set_data([f["arm"][2, 0]], [f["arm"][2, 1]])
            a["hand"].set_data([f["target"][0]], [f["target"][1]])
            a["ring"].center = tuple(f["target"])
            ok = "inside 2 cm" if f["dist"] < 0.02 else ""
            a["txt"].set_text(f"t={t*0.02:.2f}s  dist={f['dist']*100:5.1f} cm  {ok}")
        return []

    frames = list(range(51)) + [50] * 15  # hold the last frame
    FuncAnimation(fig, draw, frames=frames).save(out, writer=PillowWriter(fps=12), dpi=80)
    plt.close(fig)
    print("wrote", out, "final dist (cm):", {v: round(r[-1]["dist"] * 100, 1) for v, r in runs.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fix", default="b_vel")
    ap.add_argument("--ep", type=int, default=0)
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs("results/anim", exist_ok=True)
    for mode in ("drift", "jump", "reach"):
        animate(mode, args.fix, args.ep, f"results/anim/{mode}_baseline_vs_{args.fix}.gif")

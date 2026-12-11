"""Draw the system diagram -> results/architecture.png"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK, MUTED = "#1f1f1f", "#5a5a5a"
FILL = {"motion": "#fde3d4", "env": "#d9e8fb", "obs": "#f1f1f1",
        "norm": "#f1f1f1", "ppo": "#d2f2ea", "gru": "#fdeccb"}
EDGE = {"motion": "#f47230", "env": "#257de0", "obs": "#9a9a9a",
        "norm": "#9a9a9a", "ppo": "#00a888", "gru": "#d28e05"}

fig, ax = plt.subplots(figsize=(13, 7))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")


def box(key, x0, y0, x1, y1, title, body):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.2",
                                fc=FILL[key], ec=EDGE[key], lw=1.6))
    cx = (x0 + x1) / 2
    ax.text(cx, y1 - 2.2, title, ha="center", va="top", fontsize=10.5, weight="bold", color=INK)
    ax.text(cx, y1 - 6.0, body, ha="center", va="top", fontsize=8.8, color=INK, linespacing=1.45)


def arrow(pts, label=None, lpos=None, ha="center", dashed=False):
    for (xa, ya), (xb, yb) in zip(pts[:-1], pts[1:]):
        last = (xb, yb) == pts[-1]
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-|>" if last else "-",
                                     mutation_scale=14, lw=1.5, color=MUTED,
                                     ls="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text(*lpos, label, ha=ha, va="center", fontsize=8.3, color=MUTED, style="italic",
                bbox=dict(fc="white", ec="none", pad=1.2))


ax.text(50, 60.5, "Target in Motion: system overview", ha="center", va="center",
        fontsize=13, weight="bold", color=INK)

# top row
box("motion", 1, 33, 19, 53, "Hand motion", "motion.py (scripted)\n\nstatic · drift · jump\nreach (min-jerk path)\n\n→ target path p₀ … p₅₀")
box("env", 24, 33, 47, 53, "MuJoCo Reacher-v5", "+ MovingTarget wrapper\n\n2-link arm, 50 steps × 0.02 s\nmoves the target every step\nreward = −dist − ‖a‖²\n(dist measured after the move)")
box("obs", 52, 33, 74, 53, "Observation", "base (10): cos/sin θ, θ̇,\ntarget x,y, tip − target\n\n(b) + target velocity  [2]\n(c) + GRU prediction  [4]")
box("norm", 79, 33, 99, 53, "VecNormalize", "rescales each input\nto mean 0, std 1,\nand scales the reward\n(running statistics)")
# bottom row
box("gru", 36, 8, 62, 27, "GRU target predictor", "train_predictor.py · frozen during RL\n\nin: $p_t$ and $p_t - p_{t-1}$\nGRUCell(64) → MLP\nout: Δp at +0.1 s and +0.2 s\ntrained offline on 20k paths")
box("ppo", 75, 8, 99, 27, "PPO  (Stable-Baselines3)", "policy MLP 64-64 → 2 torques\nvalue MLP 64-64\n\n8 parallel envs · 2M steps\n3 seeds per setting")

# arrows
arrow([(19, 43), (24, 43)], "path", (21.5, 45.2))
arrow([(47, 43), (52, 43)], "state", (49.5, 45.2))
arrow([(74, 43), (79, 43)])
arrow([(89, 33), (89, 27)], "obs + reward", (89.8, 30), ha="left")
arrow([(41, 33), (41, 27)], "target $p_t$", (41.8, 30), ha="left")
arrow([(57, 27), (57, 33)], "predicted Δp  (c)", (57.8, 30), ha="left")
arrow([(75, 14), (70, 14), (70, 4), (30, 4), (30, 33)], "action: 2 joint torques", (50, 4))
arrow([(35.5, 53), (35.5, 56), (89, 56), (89, 53)], "reward", (62, 56), dashed=True)

# variants key
ax.text(1, 24.5, "Settings compared", fontsize=10, weight="bold", color=INK, va="top")
ax.text(1, 20.8, "baseline  static target only, base obs\n(a)  mix of all 4 modes, base obs\n(b)  mix + target velocity\n(c)  mix + GRU prediction",
        fontsize=8.8, color=INK, va="top", linespacing=1.55)

fig.savefig("results/architecture.png", dpi=150, bbox_inches="tight", facecolor="white")
print("wrote results/architecture.png")

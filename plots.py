"""Make the results table (markdown) and the figures from real run outputs."""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mtrl.motion import MODES

VARIANTS = ["baseline", "a_moving", "b_vel", "c_gru"]
LABEL = {"baseline": "baseline (static-trained)", "a_moving": "(a) moving-trained",
         "b_vel": "(b) + target velocity", "c_gru": "(c) + GRU prediction"}
COLOR = {"baseline": "#257de0", "a_moving": "#f47230", "b_vel": "#00b894", "c_gru": "#f2a600"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888", "font.size": 10, "lines.linewidth": 2})


def table():
    df = pd.read_csv("results/episodes.csv")
    ps = df.groupby(["variant", "mode", "seed"])[["success", "final_dist", "mean_dist"]].mean().reset_index()
    lines = ["| Policy | Test mode | Success (final dist < 2 cm) | Final dist (cm) | Mean dist over episode (cm) |",
             "|---|---|---|---|---|"]
    for v in VARIANTS:
        for m in MODES:
            s = ps[(ps.variant == v) & (ps["mode"] == m)]
            f = lambda c, k: f"{s[c].mean()*k:.1f} ± {s[c].std()*k:.1f}"
            lines.append(f"| {LABEL[v]} | {m} | {f('success', 100)} % | {f('final_dist', 100)} | {f('mean_dist', 100)} |")
    open("results/results_table.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    bins = np.arange(0, 2_000_001, 50_000)
    for v in VARIANTS:
        for ax, want in zip(axes, ["static", "moving"]):
            if v == "baseline" and want == "moving":
                continue
            ys = []
            for f in sorted(glob.glob(f"runs/{v}_s*/monitor.monitor.csv")):
                d = pd.read_csv(f, skiprows=1)
                d["step"] = d.l.cumsum()
                d = d[(d["mode"] == "static") if want == "static" else (d["mode"] != "static")]
                b = pd.cut(d.step, bins, labels=bins[1:])
                ys.append(d.groupby(b, observed=False).final_dist.mean().values * 100)
            ys = np.array(ys)
            mu, sd = np.nanmean(ys, 0), np.nanstd(ys, 0)
            ax.plot(bins[1:], mu, color=COLOR[v], label=LABEL[v])
            ax.fill_between(bins[1:], mu - sd, mu + sd, color=COLOR[v], alpha=0.15, lw=0)
    for ax, t in zip(axes, ["training episodes with a static target",
                            "training episodes with a moving target (drift/jump/reach)"]):
        ax.axhline(2, color="#555", ls="--", lw=1)
        ax.set_title(t, fontsize=10)
        ax.set_xlabel("environment steps")
        ax.set_yscale("log")
    axes[0].set_ylabel("final distance (cm, log scale)")
    axes[0].text(0.05e6, 1.75, "2 cm success line", ha="left", va="top", fontsize=8, color="#555")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle("Learning curves (training policy, stochastic actions; mean ± std over 3 seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/learning_curves.png", dpi=150)


def distance_curves():
    C = np.load("results/dist_curves.npz")
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    t = np.arange(1, 51) * 0.02
    for ax, m in zip(axes, MODES):
        for v in VARIANTS:
            ys = np.array([C[k] for k in C.files if k.startswith(f"{v}|") and k.endswith(f"|{m}")]) * 100
            mu, sd = ys.mean(0), ys.std(0)
            ax.plot(t, mu, color=COLOR[v], label=LABEL[v])
            ax.fill_between(t, mu - sd, mu + sd, color=COLOR[v], alpha=0.15, lw=0)
        ax.axhline(2, color="#555", ls="--", lw=1)
        ax.set_title(f"test mode: {m}", fontsize=10)
        ax.set_xlabel("time in episode (s)")
        ax.set_yscale("log")
    axes[0].set_ylabel("fingertip-to-target distance (cm, log)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Distance over an episode (100 test episodes per mode, same episodes for every policy; "
                 "mean ± std over 3 seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig("results/distance_over_episode.png", dpi=150)


if __name__ == "__main__":
    table()
    learning_curves()
    distance_curves()

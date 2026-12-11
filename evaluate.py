"""Evaluate every trained policy on every target mode, without retraining.

All policies see the *same* 100 episodes per mode (same reset seeds, so the
same start positions and the same hand trajectories). Actions are
deterministic (the policy's mean action).
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from mtrl.motion import MODES
from mtrl.wrapper import make_env

N_EP = 100
SEED0 = 100_000


def main():
    torch.set_num_threads(4)
    os.makedirs("results", exist_ok=True)
    rows, curves = [], {}
    for run in sorted(glob.glob("runs/*_s[0-9]")):
        cfg = json.load(open(os.path.join(run, "config.json")))
        variant, seed, extra = cfg["variant"], cfg["seed"], cfg["extra"]
        model = PPO.load(os.path.join(run, "model"), device="cpu")
        vn = VecNormalize.load(os.path.join(run, "vecnorm.pkl"),
                               DummyVecEnv([lambda: make_env("static", extra)]))
        vn.training = False
        for mode in MODES:
            env = make_env(mode, extra)
            D = np.zeros((N_EP, 50))
            for ep in range(N_EP):
                obs, _ = env.reset(seed=SEED0 + ep)
                for t in range(50):
                    a, _ = model.predict(vn.normalize_obs(obs), deterministic=True)
                    obs, _, term, trunc, info = env.step(a)
                    D[ep, t] = info["dist"]
                rows.append(dict(variant=variant, seed=seed, mode=mode, ep=ep,
                                 final_dist=info["final_dist"], mean_dist=info["mean_dist"],
                                 success=info["success"]))
            curves[f"{variant}|{seed}|{mode}"] = D.mean(0)
        print("evaluated", run)
    df = pd.DataFrame(rows)
    df.to_csv("results/episodes.csv", index=False)
    np.savez("results/dist_curves.npz", **curves)

    # per seed: average over 100 episodes; then mean +- std over the 3 seeds
    per_seed = df.groupby(["variant", "mode", "seed"])[["success", "final_dist", "mean_dist"]].mean()
    agg = per_seed.groupby(["variant", "mode"]).agg(["mean", "std"])
    agg.to_csv("results/summary.csv")
    print(agg.round(4))


if __name__ == "__main__":
    main()

"""Train one PPO policy.

  baseline : static target only (normal Reacher)
  a_moving : mix of static/drift/jump/reach, normal observation
  b_vel    : same mix + target velocity in the observation
  c_gru    : same mix + GRU-predicted future target displacement

usage: python train.py --variant baseline --seed 0 [--steps 500000]
"""
import argparse
import json
import os
import time

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize

from mtrl.wrapper import make_env

VARIANTS = {
    "baseline": dict(mode="static", extra="none"),
    "a_moving": dict(mode="mix", extra="none"),
    "b_vel": dict(mode="mix", extra="vel"),
    "c_gru": dict(mode="mix", extra="pred"),
}

PPO_KW = dict(n_steps=256, batch_size=256, n_epochs=10, learning_rate=3e-4,
              gamma=0.95, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
              policy_kwargs=dict(net_arch=[64, 64]))
N_ENVS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--out", default="runs")
    args = ap.parse_args()
    torch.set_num_threads(1)

    out = os.path.join(args.out, f"{args.variant}_s{args.seed}")
    os.makedirs(out, exist_ok=True)
    cfg = VARIANTS[args.variant]
    venv = DummyVecEnv([lambda: make_env(**cfg) for _ in range(N_ENVS)])
    venv = VecMonitor(venv, os.path.join(out, "monitor"),
                      info_keywords=("final_dist", "mean_dist", "success", "mode"))
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, gamma=PPO_KW["gamma"])
    venv.seed(args.seed)

    model = PPO("MlpPolicy", venv, seed=args.seed, verbose=0, device="cpu", **PPO_KW)
    t0 = time.time()
    model.learn(total_timesteps=args.steps)
    model.save(os.path.join(out, "model"))
    venv.save(os.path.join(out, "vecnorm.pkl"))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(dict(vars(args), **cfg, ppo=PPO_KW, n_envs=N_ENVS,
                       minutes=(time.time() - t0) / 60), f, indent=1, default=str)
    print(f"done {out} in {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()

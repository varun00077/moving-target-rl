"""Gymnasium wrapper that makes Reacher's target move.

After every normal Reacher step we move the target to its next scripted
position, then recompute the observation and the reward. So the reward is
-distance(fingertip, target) measured *after* the target moved: to score well
the arm must be where the hand is going, not where it was.

extra="none" : the usual 10-number observation
extra="vel"  : + target velocity (finite difference of positions, m/s)
extra="pred" : + GRU-predicted target displacement 0.1 s and 0.2 s ahead
"""
import os

import gymnasium as gym
import mujoco
import numpy as np
import torch

from .motion import DT, MODES, make_trajectory
from .predictor import HORIZONS, TargetGRU

GRU_PATH = os.path.join(os.path.dirname(__file__), "..", "runs", "predictor", "gru.pt")
_GRU = None


def load_gru():
    global _GRU
    if _GRU is None:
        torch.set_num_threads(1)
        _GRU = TargetGRU()
        _GRU.load_state_dict(torch.load(GRU_PATH, weights_only=True))
        _GRU.eval()
    return _GRU


class MovingTarget(gym.Wrapper):
    def __init__(self, env, mode="static", extra="none", success_radius=0.02):
        super().__init__(env)
        assert mode in MODES + ("mix",)
        assert extra in ("none", "vel", "pred")
        self.mode, self.extra, self.success_radius = mode, extra, success_radius
        n_extra = {"none": 0, "vel": 2, "pred": 2 * len(HORIZONS)}[extra]
        low = np.full(10 + n_extra, -np.inf, dtype=np.float64)
        self.observation_space = gym.spaces.Box(low, -low, dtype=np.float64)
        self.rng = np.random.default_rng()
        self.gru = load_gru() if extra == "pred" else None

    # --- helpers -------------------------------------------------------
    def _set_target(self, p):
        u = self.env.unwrapped
        u.data.qpos[2:4] = p
        u.data.qvel[2:4] = 0.0
        mujoco.mj_forward(u.model, u.data)

    def _dist(self):
        u = self.env.unwrapped
        return float(np.linalg.norm((u.get_body_com("fingertip") - u.get_body_com("target"))[:2]))

    def _extra_obs(self):
        p, prev = self.traj[self.t], self.traj[max(self.t - 1, 0)]
        if self.extra == "vel":
            return (p - prev) / DT
        if self.extra == "pred":
            with torch.no_grad():
                d, self.h = self.gru.step(torch.as_tensor(p, dtype=torch.float32)[None],
                                          torch.as_tensor(prev, dtype=torch.float32)[None], self.h)
            return d[0].numpy().astype(np.float64)
        return np.zeros(0)

    def _obs(self):
        return np.concatenate([self.env.unwrapped._get_obs(), self._extra_obs()])

    # --- gym API ----------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        _, info = self.env.reset(seed=seed, options=options)
        if seed is not None:
            self.rng = np.random.default_rng(seed + 10_000)
        mode = self.rng.choice(MODES) if self.mode == "mix" else self.mode
        start = self.env.unwrapped.data.qpos[2:4].copy()  # Reacher's own random goal
        self.traj = make_trajectory(mode, self.rng, n_steps=60, start=start)
        self.cur_mode, self.t, self.dists = mode, 0, []
        self._set_target(self.traj[0])
        if self.gru is not None:
            self.h = self.gru.init_hidden(1)
        info = dict(info, mode=mode)
        return self._obs(), info

    def step(self, action):
        _, _, term, trunc, info = self.env.step(action)
        self.t += 1
        self._set_target(self.traj[self.t])
        reward, rinfo = self.env.unwrapped._get_rew(action)
        d = self._dist()
        self.dists.append(d)
        info = dict(info, **rinfo, dist=d, mode=self.cur_mode)
        if term or trunc:
            info["final_dist"] = d
            info["mean_dist"] = float(np.mean(self.dists))
            info["success"] = float(d < self.success_radius)
        return self._obs(), reward, term, trunc, info


def make_env(mode="static", extra="none"):
    return MovingTarget(gym.make("Reacher-v5"), mode=mode, extra=extra)

"""Scripted motion of the target "hand".

Each mode makes a whole trajectory of target (x, y) positions, one per env step
(dt = 0.02 s, 50 steps = 1 s). The motion does not depend on what the arm does,
so the same generator is used for RL and for training the GRU predictor.

Modes
  static : target never moves (normal Reacher).
  drift  : target slides in a straight line at 0.05-0.15 m/s and bounces off
           the edge of the reachable disk (radius 0.2 m).
  jump   : target is still, then at one random step (10-35) it teleports to a
           new random point at least 8 cm away.
  reach  : a "receiver's hand" starts near the edge of the workspace and moves
           inward to a meeting point with a smooth, human-like minimum-jerk
           profile (starts slow, speeds up, slows down), then stays there.
"""
import numpy as np

DT = 0.02
R_MAX = 0.2  # Reacher samples targets inside this radius; the arm reaches 0.21 m
MODES = ("static", "drift", "jump", "reach")


def sample_in_disk(rng, r_max=R_MAX):
    """Same rule Reacher uses: uniform in a square, keep if inside the circle."""
    while True:
        p = rng.uniform(-r_max, r_max, size=2)
        if np.linalg.norm(p) < r_max:
            return p


def min_jerk(tau):
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def make_trajectory(mode, rng, n_steps=60, start=None):
    """Return an (n_steps, 2) array of target positions, index 0 = at reset."""
    if mode == "static":
        p0 = sample_in_disk(rng) if start is None else start
        return np.tile(p0, (n_steps, 1))

    if mode == "drift":
        p = (sample_in_disk(rng) if start is None else start).copy()
        speed = rng.uniform(0.05, 0.15)
        ang = rng.uniform(0, 2 * np.pi)
        v = speed * np.array([np.cos(ang), np.sin(ang)])
        out = np.empty((n_steps, 2))
        for t in range(n_steps):
            out[t] = p
            p = p + v * DT
            r = np.linalg.norm(p)
            if r > R_MAX:  # bounce off the circular edge
                n = p / r
                v = v - 2 * np.dot(v, n) * n
                p = n * (2 * R_MAX - r)
        return out

    if mode == "jump":
        p0 = sample_in_disk(rng) if start is None else start
        while True:
            p1 = sample_in_disk(rng)
            if np.linalg.norm(p1 - p0) > 0.08:
                break
        k = rng.integers(10, 36)
        out = np.tile(p0, (n_steps, 1))
        out[k:] = p1
        return out

    if mode == "reach":
        a0 = rng.uniform(0, 2 * np.pi)
        p0 = rng.uniform(0.16, 0.2) * np.array([np.cos(a0), np.sin(a0)])
        a1 = a0 + rng.uniform(-np.pi / 3, np.pi / 3)
        p1 = rng.uniform(0.05, 0.12) * np.array([np.cos(a1), np.sin(a1)])
        delay = rng.integers(0, 11)       # hand waits 0-10 steps before moving
        dur = rng.integers(25, 41)        # motion takes 25-40 steps (0.5-0.8 s)
        t = np.arange(n_steps)
        s = min_jerk((t - delay) / dur)[:, None]
        return p0 + s * (p1 - p0)

    raise ValueError(mode)

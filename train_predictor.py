"""Train the GRU target predictor on scripted hand trajectories (all 4 modes),
then compare it on held-out trajectories against two simple guesses:
  - "stay": the target will stay where it is now
  - "const-vel": the target keeps its current velocity
"""
import json
import os

import numpy as np
import torch

from mtrl.motion import DT, MODES, make_trajectory
from mtrl.predictor import HORIZONS, TargetGRU

T = 50
OUT = "runs/predictor"


def dataset(n_per_mode, seed):
    rng = np.random.default_rng(seed)
    trajs, modes = [], []
    for m in MODES:
        for _ in range(n_per_mode):
            trajs.append(make_trajectory(m, rng, n_steps=T + max(HORIZONS)))
            modes.append(m)
    return torch.tensor(np.array(trajs), dtype=torch.float32), np.array(modes)


def targets(P):
    # displacement from p_t to p_{t+h}, for t = 0..T-1
    return torch.cat([P[:, h:h + T] - P[:, :T] for h in HORIZONS], dim=-1)


def run(model, P):
    B = P.shape[0]
    h = model.init_hidden(B)
    outs = []
    for t in range(T):
        prev = P[:, max(t - 1, 0)]
        y, h = model.step(P[:, t], prev, h)
        outs.append(y)
    return torch.stack(outs, 1)  # (B, T, 2*len(H))


def main():
    torch.manual_seed(0)
    torch.set_num_threads(8)
    os.makedirs(OUT, exist_ok=True)
    Ptr, _ = dataset(5000, seed=0)
    Pte, mte = dataset(1000, seed=1)
    Ytr = targets(Ptr)
    model = TargetGRU()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for ep in range(40):
        perm = torch.randperm(len(Ptr))
        tot = 0
        for i in range(0, len(Ptr), 256):
            idx = perm[i:i + 256]
            loss = ((run(model, Ptr[idx]) - Ytr[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 0 or ep == 39:
            print(f"epoch {ep} train RMSE {np.sqrt(tot/len(Ptr))*100:.3f} cm")
    torch.save(model.state_dict(), os.path.join(OUT, "gru.pt"))

    # held-out comparison, per mode and horizon (RMSE of the predicted point, cm)
    with torch.no_grad():
        pred = run(model, Pte)
    Y = targets(Pte)
    vel = torch.cat([torch.zeros_like(Pte[:, :1]), Pte[:, 1:T] - Pte[:, :T - 1]], 1)  # per-step
    res = {}
    for m in MODES:
        k = mte == m
        for j, hz in enumerate(HORIZONS):
            sl = slice(2 * j, 2 * j + 2)
            err = lambda p: float(torch.sqrt(((p[k] - Y[k][..., sl]) ** 2).sum(-1).mean()) * 100)
            res[f"{m}_h{hz}"] = dict(stay=err(torch.zeros_like(Y[..., sl])),
                                    const_vel=err(vel * hz),
                                    gru=err(pred[..., sl]))
    for k_, v in res.items():
        print(k_, {a: round(b, 2) for a, b in v.items()})
    json.dump(res, open(os.path.join(OUT, "pred_eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

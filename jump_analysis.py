"""Jump mode: final distance vs how many steps were left after the jump."""
import numpy as np, pandas as pd, torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from mtrl.wrapper import make_env
from evaluate import N_EP, SEED0
torch.set_num_threads(4)
rows = []
for v, extra in [("baseline", "none"), ("a_moving", "none"), ("b_vel", "vel"), ("c_gru", "pred")]:
    for s in range(3):
        run = f"runs/{v}_s{s}"
        model = PPO.load(f"{run}/model", device="cpu")
        vn = VecNormalize.load(f"{run}/vecnorm.pkl", DummyVecEnv([lambda: make_env("static", extra)])); vn.training = False
        env = make_env("jump", extra)
        for ep in range(N_EP):
            obs, _ = env.reset(seed=SEED0 + ep)
            k = int(np.argmax(np.any(env.traj != env.traj[0], axis=1)))
            for t in range(50):
                obs, _, _, _, info = env.step(model.predict(vn.normalize_obs(obs), deterministic=True)[0])
            rows.append(dict(variant=v, seed=s, steps_left=50 - k, final_dist=info["final_dist"], success=info["success"]))
df = pd.DataFrame(rows)
df["steps_left_bin"] = pd.cut(df.steps_left, [14, 25, 40], labels=["15-25 steps (0.3-0.5 s)", "26-40 steps (0.5-0.8 s)"])
out = df.groupby(["variant", "steps_left_bin"], observed=True).agg(final_cm=("final_dist", lambda x: 100 * x.mean()), success=("success", "mean"), n=("success", "size")).round(2)
print(out); out.to_csv("results/jump_by_time_left.csv")

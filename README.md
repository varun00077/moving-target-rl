# Target in Motion: Teaching an RL Arm to Anticipate

Reaching a still target is easy: go to where it is. Reaching a moving one, such as a person's hand coming to take an object, means acting on where the target **will be**. An arm that only reacts to where the target *is* is always one step behind.

This project trains a simulated 2-link arm (MuJoCo `Reacher-v5`) with PPO and asks **how much an RL arm can learn to anticipate a moving target, and what information helps it do so.**

All numbers below come from the runs in `runs/` and the files in `results/`. Nothing is estimated or made up.

## Question

The four settings give the arm increasing amounts of foresight:

| Setting | How much foresight the arm has |
|---|---|
| baseline | **none**: trained only on still targets, so it has never seen motion |
| (a) moving-trained | **learned from experience**: trained on moving targets, but only sees the current position |
| (b) + velocity | **an explicit cue**: also told which way, and how fast, the target is moving right now |
| (c) + GRU | **a learned forecast**: also given where a small GRU predicts the target will be 0.1 s and 0.2 s ahead |

1. How badly does an arm with no foresight do when the target moves?
2. Which kind of foresight helps most, and does a *better forecast* give a *better arm*?

## Short answer

**Partly.** The arm with no foresight drops from 88.7% to 14–52% success once the target moves. Telling it the target's velocity gave the clearest improvement in tracking. A GRU forecast that was 2.4× more accurate than simple extrapolation did **not** make the arm track better. Seeing ahead is not the same as acting ahead. Every kind of foresight also cost precision on still targets, and none of them handled sudden jumps.

## Setup

![system overview](results/architecture.png)

**Task.** `Reacher-v5`: a 2-joint planar arm, 50 steps per episode, 0.02 s per step (1 s total). The policy outputs two joint torques.
Reward = −(fingertip-to-target distance) − (sum of squared torques).

**Moving target** (`mtrl/wrapper.py`, `mtrl/motion.py`). After every Reacher step the wrapper moves the target to its next scripted position. It then recomputes the observation *and* the reward. So the arm is scored on where the hand *is now*, after it moved, not where it was. Four modes:

| Mode | What the target does |
|---|---|
| static | never moves (identical to normal Reacher) |
| drift | straight line at 0.05–0.15 m/s, bounces off the edge of the reachable disk |
| jump | still, then at one random step (10–35) teleports ≥ 8 cm away |
| reach | a "receiver's hand" starts at the workspace edge, waits 0–10 steps, then moves inward 5–12 cm to a meeting point along a minimum-jerk (human-like, bell-shaped speed) path lasting 0.5–0.8 s |

**Policies** (PPO, Stable-Baselines3, MLP 64-64, 8 parallel envs, observation normalisation, 2M steps each, 3 seeds each, the same hyperparameters for all):

| Name | Trained on | Observation |
|---|---|---|
| baseline | static only | normal 10 numbers |
| (a) moving-trained | random mix: 25% each of static / drift / jump / reach | normal 10 numbers |
| (b) + velocity | same mix | + target velocity (finite difference of positions) |
| (c) + GRU | same mix | + GRU-predicted target displacement 0.1 s and 0.2 s ahead |

**GRU predictor** (`mtrl/predictor.py`, `train_predictor.py`). A 64-unit GRUCell reads the target's position and its last step change, one step at a time. It outputs where the target will be 5 and 10 steps ahead. It was trained offline on 20,000 scripted trajectories (all four modes), then frozen and run inside the env. In effect it is a small action-free world model of the hand: it forecasts the target, and the policy decides what to do with the forecast.

**Evaluation** (`evaluate.py`). Each of the 12 policies is tested on each of the 4 modes with **no retraining**. Every policy sees the *same* 100 test episodes per mode (same start poses and the same hand paths) and uses deterministic actions.
- *Success* = final fingertip-to-target distance < 2 cm.
- Numbers are mean ± std over the 3 seeds. Each seed's value is its 100-episode average.

## Results

### Predictor accuracy (held-out trajectories, error of the predicted point, cm)

| Mode, horizon | "stays still" guess | constant-velocity guess | GRU |
|---|---|---|---|
| static, 0.2 s | 0.00 | 0.00 | 2.58 |
| drift, 0.2 s | 2.05 | 0.62 | 0.62 |
| jump, 0.2 s | 9.59 | 31.8 | 8.64 |
| reach, 0.2 s | 3.49 | 2.03 | **0.83** |

The GRU learned the decelerating human reach (2.4× better than constant velocity there). It ties constant velocity on straight drift and cannot predict jumps (nothing can).

On a still target it predicts ~2.6 cm of motion that never happens. A still target might be about to jump or start reaching, so the error-minimising guess "hedges" toward where such motion usually goes. That bias matters below.

### Main table (`results/results_table.md`)

| Policy | Test mode | Success (final dist < 2 cm) | Final dist (cm) | Mean dist over episode (cm) |
|---|---|---|---|---|
| baseline (static-trained) | static | 88.7 ± 4.7 % | 1.1 ± 0.3 | 7.3 ± 0.0 |
| baseline (static-trained) | drift | 26.7 ± 4.9 % | 3.5 ± 0.6 | 8.4 ± 0.1 |
| baseline (static-trained) | jump | 14.3 ± 9.1 % | 11.3 ± 1.0 | 14.8 ± 0.1 |
| baseline (static-trained) | reach | 52.0 ± 24.3 % | 2.7 ± 0.9 | 8.6 ± 0.2 |
| (a) moving-trained | static | 52.0 ± 5.3 % | 2.2 ± 0.1 | 8.2 ± 0.1 |
| (a) moving-trained | drift | 31.0 ± 1.7 % | 3.2 ± 0.2 | 8.7 ± 0.2 |
| (a) moving-trained | jump | 18.3 ± 5.0 % | 7.9 ± 0.5 | 13.6 ± 0.1 |
| (a) moving-trained | reach | 48.0 ± 7.8 % | 2.5 ± 0.3 | 8.1 ± 0.2 |
| (b) + target velocity | static | 41.7 ± 14.6 % | 2.3 ± 0.3 | 8.3 ± 0.5 |
| (b) + target velocity | drift | 35.3 ± 5.9 % | 2.9 ± 0.4 | 8.5 ± 0.4 |
| (b) + target velocity | jump | 15.0 ± 3.6 % | 8.9 ± 1.0 | 14.3 ± 0.7 |
| (b) + target velocity | reach | 53.3 ± 8.0 % | 2.2 ± 0.2 | 7.7 ± 0.5 |
| (c) + GRU prediction | static | 59.0 ± 23.1 % | 2.1 ± 0.7 | 8.9 ± 0.3 |
| (c) + GRU prediction | drift | 40.7 ± 14.4 % | 3.0 ± 1.1 | 8.9 ± 0.6 |
| (c) + GRU prediction | jump | 23.3 ± 6.0 % | 8.3 ± 0.9 | 14.1 ± 0.5 |
| (c) + GRU prediction | reach | 52.3 ± 9.9 % | 2.7 ± 0.8 | 8.3 ± 0.6 |

The "mean distance over the episode" is mostly the first reach from the start pose, so it barely separates the policies. A better tracking measure is the **mean distance in the second half of the episode** (0.52–1.0 s, `results/second_half_table.md`, cm):

| Test mode | baseline | (a) moving | (b) + velocity | (c) + GRU |
|---|---|---|---|---|
| static | **1.09 ± 0.05** | 2.42 ± 0.36 | 2.17 ± 0.38 | 3.44 ± 0.62 |
| drift | 3.02 ± 0.25 | 3.25 ± 0.52 | **2.61 ± 0.25** | 3.22 ± 1.16 |
| jump | 12.74 ± 0.28 | **10.26 ± 0.22** | 11.15 ± 1.06 | 10.98 ± 0.85 |
| reach | 5.01 ± 0.40 | 3.90 ± 0.13 | **3.17 ± 0.45** | 4.25 ± 1.19 |

### Animations

Static-trained baseline (left) vs (b) + target velocity (right), on the **same** episode. The arm is drawn from MuJoCo's real body positions. The red dot is the hand, its pink trail is the hand's path, and the dashed ring is the 2 cm success zone.

These are the first test episode of each mode (seed-0 policies), **not hand-picked**. Single episodes vary: in this reach episode the baseline happens to end closer (2.6 vs 3.9 cm), even though (b) tracks better on average (table above). Make others with `python animate.py --ep N` or `--fix c_gru`.

| drift (final: 4.1 vs 1.8 cm) | jump (final: 10.7 vs 6.7 cm) | reach (final: 2.6 vs 3.9 cm) |
|---|---|---|
| ![drift](results/anim/drift_baseline_vs_b_vel.gif) | ![jump](results/anim/jump_baseline_vs_b_vel.gif) | ![reach](results/anim/reach_baseline_vs_b_vel.gif) |

### Plots

![distance over an episode](results/distance_over_episode.png)

![learning curves](results/learning_curves.png)

## Where anticipation helped

- **Without foresight the arm falls behind.** The static-trained policy succeeds 88.7% of the time on static targets but only 26.7% (drift), 14.3% (jump) and 52.0% (reach) when the target moves. On drift it lags behind: its distance *grows* in the second half of the episode (see plot). On reach it gets to the hand's start point, then the hand moves away and it falls behind (the bump at 0.4–0.6 s).
- **Training on moving targets (a)** improved the jump and reach cases. Final distance after jumps fell from 11.3 to 7.9 cm, and second-half reach tracking from 5.0 to 3.9 cm.
- **Adding target velocity (b)** gave the clearest tracking gain of the three fixes. It had the lowest second-half error on reach (3.17 cm, vs 3.90 for (a) and 5.01 for the baseline) and on drift (2.61 cm). Knowing which way the hand is moving lets the arm *lead* it instead of *chase* it. This is the clearest sign of learned anticipation in the study.

## Where it didn't

- **Anticipation cost precision on still targets.** Static success dropped from 88.7% to 42–59%, and final distance doubled from 1.1 to ~2.2 cm. Every mixed-trained policy plateaus at about 2–3 cm after ~0.5M steps (learning curves). None of the fixes is a free win.
- **A better forecast did not give a better arm.** The GRU policy (c) did not clearly beat the simpler settings. Its average success was highest on drift (40.7%) and jump (23.3%), but its seed-to-seed spread (±14.4, ±6.0) overlaps (a) and (b), so 3 seeds cannot separate them. On reach, where the GRU predicts 2.4× better than constant velocity, the GRU policy tracked *worse* than the velocity policy (4.25 vs 3.17 cm). **A better predictor did not turn into a better controller** here. It also tracked still targets worst (3.44 cm), which fits the predictor's hedging bias on still targets.
- **You cannot anticipate a jump.** Even with 0.5–0.8 s left after the jump, success stayed at 19–29% (`results/jump_by_time_left.csv`). Looking at single episodes, the jump usually lands while the arm is still moving fast toward the old target. Its last few centimetres of approach are also slow. So the arm needs more than half a second to reach a new point reliably.
- **Success on moving targets never got above ~41%** for any policy.

## Limitations

- A 2-D, 2-joint toy arm, not a real 7-DoF robot arm. No grasp, no object, no contact.
- The "human" is scripted and does **not** react to the robot. In a real handover both sides adapt to each other; this study only covers the robot side, against fixed human motion.
- Velocity is an exact finite difference. A real robot would estimate it from noisy vision.
- The GRU was trained on the same motion distribution it was tested on, then frozen. There is no uncertainty output.
- One hyperparameter set, 2M steps, 3 seeds, nothing tuned per variant. Several differences in the tables are within seed noise and should not be over-read.
- Success is measured only at the last step. A real handover cares about *when* contact happens and how gently, which this reward ignores.

## Possible next steps

- Close the prediction–control gap: train the GRU together with the policy, or give the policy the forecast's uncertainty, so it knows when to trust it.
- A GRU trained only on smooth motion, so it stops hedging on still targets.
- Longer training or tuning, to see whether the precision lost on still targets comes back.
- Noisy velocity estimates, a hand that reacts to the arm, and a time-to-contact metric.

## Reproduce (CPU only, ~20 min total on 16 cores)

```bash
uv venv .venv && uv pip install --python .venv/bin/python "gymnasium[mujoco]" stable-baselines3 matplotlib pandas torch
.venv/bin/python train_predictor.py      # ~2.5 min, writes runs/predictor/
./run_all.sh                             # 12 PPO runs in parallel, ~13-18 min
.venv/bin/python evaluate.py             # ~1 min
.venv/bin/python plots.py && .venv/bin/python second_half.py && .venv/bin/python jump_analysis.py
.venv/bin/python animate.py             # GIFs in results/anim/
.venv/bin/python make_architecture.py   # results/architecture.png
```

Versions used: gymnasium 1.4.0, stable-baselines3 2.9.2, torch 2.15.0 (CPU), mujoco 4.1.0.

"""Tracking error in the second half of the episode (t = 0.52-1.0 s), after the
first reach from the start pose is mostly over. Mean ± std over 3 seeds."""
import numpy as np
C = np.load("results/dist_curves.npz")
V = ["baseline", "a_moving", "b_vel", "c_gru"]
lines = ["| Test mode | " + " | ".join(V) + " |", "|---" * 5 + "|"]
for m in ["static", "drift", "jump", "reach"]:
    cells = []
    for v in V:
        x = [C[k][25:].mean() * 100 for k in C.files if k.startswith(v + "|") and k.endswith("|" + m)]
        cells.append(f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}")
    lines.append(f"| {m} | " + " | ".join(cells) + " |")
open("results/second_half_table.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

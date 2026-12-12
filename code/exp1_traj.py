# Illustrative trajectories of the full three-topic system.
import numpy as np
from setup_common import *
rng = np.random.default_rng(21)
A2, A3 = make_sources(rng)
A0 = normalize(ensure_connected(er_graph(n, 0.05, rng), rng))
x0 = rng.uniform(-1, 1, (3, n))
w = rng.uniform(0, 1, n)
for S, tag in [(0.3, "a"), (0.8, "b")]:
    s1 = S * w; s2 = S * (1 - w)
    te = np.linspace(0, 60, 601)
    sol = run_three(A0, A2, A3, s1, s2, x0, 20, T=60, t_eval=te)
    np.savez(f"../data/exp1_{tag}.npz", t=sol.t, y=sol.y.reshape(3, n, -1), S=S)
    X = sol.y[:, -1].reshape(3, n)
    print(tag, [count_clusters(X[k]) for k in range(3)], np.abs(sol.y[:, -1] - sol.y[:, -2]).max())

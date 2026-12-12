# Discrete-time threshold counterpart, with stopping and freezing diagnostics.
import numpy as np
from common_v2 import *

def receptive(x, adj, c):
    return adj * (np.abs(x[None, :] - x[:, None]) < c)

def step(X, adj, s1, s2, c=C):
    Y = np.empty_like(X)
    for k in (1, 2):
        R = receptive(X[k], adj[k], c); Y[k] = (X[k] + R @ X[k]) / (1 + R.sum(1))
    R = receptive(X[0], adj[0], c); h = (X[0] + R @ X[0]) / (1 + R.sum(1))
    Y[0] = (1 - s1 - s2) * h + s1 * X[1] + s2 * X[2]
    return Y

Ss = np.round(np.linspace(0, 1, 11), 2)
out = dict(meta=meta(experiment="discrete", seeds=list(range(20)), seed_base=7000, seed_rule="numpy.random.default_rng(7000 + r), r = 0..19", tol=1e-10, extra_steps=1000),
           S=Ss.tolist(), sd=[], steps=[], met=[], frozen=[], boundary=[], src_clusters=[])
for seed in range(20):
    rng = np.random.default_rng(7000 + seed)
    adj = [(ensure_connected(er_graph(N, 0.05, rng), rng) > 0).astype(float) for _ in range(3)]
    x0 = rng.uniform(-1, 1, (3, N)); w = rng.uniform(0, 1, N)
    row = dict(sd=[], steps=[], met=[], frozen=[], boundary=[], src=[])
    for S in Ss:
        X = x0.copy(); met = False
        for t in range(20000):
            Y = step(X, adj, S * w, S * (1 - w))
            if np.abs(Y - X).max() < 1e-10: met = True; X = Y; break
            X = Y
        T = t + 1
        Rs = [receptive(X[k], adj[k], C) for k in range(3)]
        frozen = True
        for _ in range(1000):
            X = step(X, adj, S * w, S * (1 - w))
            if any((receptive(X[k], adj[k], C) != Rs[k]).any() for k in range(3)): frozen = False
        dist = min(float(np.min(np.abs(np.abs(X[k][None, :] - X[k][:, None]) - C)[adj[k] > 0])) for k in range(3))
        row["sd"].append(float(X[0].std())); row["steps"].append(T); row["met"].append(met)
        row["frozen"].append(frozen); row["boundary"].append(dist)
        row["src"].append([count_clusters(X[1]), count_clusters(X[2])])
    for k, kk in [("sd", "sd"), ("steps", "steps"), ("met", "met"), ("frozen", "frozen"), ("boundary", "boundary"), ("src", "src_clusters")]:
        out[kk].append(row[k])
    print(seed, np.round(row["sd"], 3), max(row["steps"]), all(row["met"]), all(row["frozen"]), "%.3g" % min(row["boundary"]), flush=True)
dump(out, "../data/v2_discrete.json")

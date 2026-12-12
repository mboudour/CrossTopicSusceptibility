# Five topics: 4,5 fundamental (consensus near -0.5, +0.5); 2,3 depend on {4,5}; 1 depends on {2,3}.
import numpy as np
from common_v2 import *
out = dict(meta=meta(experiment="deep DAG", seeds=list(range(20)), seed_base=5000, seed_rule="numpy.random.default_rng(5000 + r), r = 0..19", T=600, T_extra=300), runs={})
for gamma in [5, 20]:
    for S in [0.2, 0.5, 0.8]:
        R = dict(sd=[], sdmix=[], resid=[], cont=[])
        for seed in range(20):
            rng = np.random.default_rng(5000 + seed)
            A = [er(rng) for _ in range(5)]
            x0 = np.vstack([rng.uniform(-1, 1, N), rng.uniform(-1, 1, N), rng.uniform(-1, 1, N),
                            rng.uniform(-.65, -.35, N), rng.uniform(.35, .65, N)])
            w2, w3, w1 = rng.uniform(0, 1, N), rng.uniform(0, 1, N), rng.uniform(0, 1, N)
            z = np.zeros(N)
            Smat = [S * np.ones(N), S * np.ones(N), S * np.ones(N), z, z]
            st = [{1: S * w1, 2: S * (1 - w1)}, {3: S * w2, 4: S * (1 - w2)}, {3: S * w3, 4: S * (1 - w3)}, {}, {}]
            ups = [[1, 2], [3, 4], [3, 4], [], []]
            f = cascade_rhs(A, Smat, st, ups, gamma, C)
            y, r, cc = settle(f, x0.ravel(), 600, 300)
            X = y.reshape(5, N)
            k4, k5 = X[3].mean(), X[4].mean()
            m2 = w2 * k4 + (1 - w2) * k5; m3 = w3 * k4 + (1 - w3) * k5
            m1 = w1 * X[1] + (1 - w1) * X[2]
            R["sd"].append([float(X[k].std()) for k in range(5)])
            R["sdmix"].append([float(m1.std()), float(m2.std()), float(m3.std())])
            R["resid"].append(r); R["cont"].append(cc)
        out["runs"][f"{gamma}_{S}"] = R
        sd = np.array(R["sd"]).mean(0)
        print(gamma, S, "sd topics 1..5", np.round(sd, 3), "max resid %.1e" % max(R["resid"]), flush=True)
dump(out, "../data/v2_deepdag.json")

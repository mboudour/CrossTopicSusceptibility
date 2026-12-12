# Fully anchored agents (S=1) with targets -0.5 / +0.5; others socially driven (S=0).
import numpy as np
from common_v2 import *
fs = np.round(np.linspace(0, 0.5, 11), 3)
out = dict(meta=meta(experiment="zealots", seeds=list(range(20)), seed_base=3000, seed_rule="numpy.random.default_rng(3000 + r), r = 0..19", T=3000, T_extra=1000), f=fs.tolist(), runs={})
for gamma in [2, 20]:
    for place in ["random", "high-degree", "low-degree"]:
        R = dict(sd=[], frac_pole=[], resid=[], cont=[])
        for seed in range(20):
            rng = np.random.default_rng(3000 + seed)
            A0 = er(rng); x0 = rng.uniform(-1, 1, N); deg = A0.sum(1)
            if place == "random": order = rng.permutation(N)
            elif place == "high-degree": order = np.argsort(-deg + 1e-9 * rng.random(N))
            else: order = np.argsort(deg + 1e-9 * rng.random(N))
            row = {k: [] for k in R}
            for fz in fs:
                nz = int(round(fz * N)); Z = order[:nz]
                s1 = np.zeros(N); s2 = np.zeros(N)
                Zm, Zp = Z[0::2], Z[1::2]          # alternate so both poles get similar degrees
                s1[Zm] = 1.0; s2[Zp] = 1.0; St = s1 + s2
                f = sink_rhs(A0, St, [s1, s2], [-0.5 * np.ones(N), 0.5 * np.ones(N)], gamma)
                x, r, cc = settle(f, x0, 3000, 1000)
                free = np.setdiff1d(np.arange(N), Z)
                row["sd"].append(float(x[free].std()))
                row["frac_pole"].append(float(np.mean(np.minimum(np.abs(x[free] + .5), np.abs(x[free] - .5)) < 0.05)))
                row["resid"].append(r); row["cont"].append(cc)
            for k in R: R[k].append(row[k])
        out["runs"][f"{gamma}_{place}"] = R
        print(gamma, place, np.round(np.mean(R["frac_pole"], 0), 3), "max resid %.1e cont %.1e" %
              (np.max(R["resid"]), np.max(R["cont"])), flush=True)
dump(out, "../data/v2_zealots.json")

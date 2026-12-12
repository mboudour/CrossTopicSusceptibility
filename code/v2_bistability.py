# Two-agent motif: symmetric equilibria x = (-D/2, D/2) with targets (-0.5, 0.5), a12=a21=1.
import numpy as np
from scipy.optimize import brentq
from common_v2 import *
out = dict(meta=meta(experiment="two-agent bistability", note="root finding on D in (0,1]"), branches={})
Ss = np.round(np.concatenate([np.linspace(0.001, 0.2, 200), np.linspace(0.2, 1.0, 81)[1:]]), 4)
for gamma in [5, 20]:
    pts = []
    for S in Ss:
        f = lambda D: S * (0.5 - D / 2) - (1 - S) * g(D, gamma, C)
        Ds = np.linspace(1e-9, 1.0, 200001); v = f(Ds)
        for k in np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
            r = brentq(f, Ds[k], Ds[k + 1], xtol=1e-14)
            lam = -2 * (1 - S) * gprime(r, gamma, C) - S
            pts.append([float(S), float(r), float(lam)])
    out["branches"][str(gamma)] = pts
    P = np.array(pts); multi = sorted(set(P[:, 0][np.isin(P[:, 0], [s for s in Ss if (P[:, 0] == s).sum() > 1])]))
    print(gamma, "S with multiple equilibria:", (min(multi), max(multi)) if multi else None)
dump(out, "../data/v2_bistability.json")

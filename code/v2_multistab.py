# Dependence of the dependent-topic endpoint on initial conditions, on networks.
import sys, numpy as np
from common_v2 import *
config = sys.argv[1]       # "ERrand" (random weights on ER) or "SBMpol" (opposite salience by community, h=1)
Ss = [0.0, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
rng = np.random.default_rng(7)
if config == "ERrand":
    A0 = er(rng); w = rng.uniform(0, 1, N); lab = None
else:
    A0, lab = sbm(rng); w = np.where(lab == 0, 1.0, 0.0)
u2, u3 = -0.5 * np.ones(N), 0.5 * np.ones(N)
mix = w * u2 + (1 - w) * u3
ICs = [rng.uniform(-1, 1, N) for _ in range(10)] + [mix.copy(), np.zeros(N)]
ic_names = [f"random{k}" for k in range(10)] + ["at targets", "at zero"]
dmax = float(A0.sum(1).max())
out = dict(meta=meta(experiment="multistability", config=config, seed=7, T=2000, T_extra=1000, dmax=dmax,
                     ic_names=ic_names), S=Ss, runs={})
for gamma in [5, 20]:
    R = dict(spread=[], resid=[], cont=[], margin=[], gap_targets_zero=[], finals_summary=[])
    for S in Ss:
        s1, s2 = S * w, S * (1 - w); St = s1 + s2
        f = sink_rhs(A0, St, [s1, s2], [u2, u3], gamma)
        F = []; res = []; con = []
        for x0 in ICs:
            x, r, cc = settle(f, x0, 2000, 1000); F.append(x); res.append(r); con.append(cc)
        F = np.array(F)
        spread = max(np.abs(F[a] - F[b]).max() for a in range(len(F)) for b in range(a))
        R["spread"].append(float(spread)); R["resid"].append(float(max(res))); R["cont"].append(float(max(con)))
        R["margin"].append(float(min(gershgorin_margin(x, A0, St, gamma, C) for x in F)))
        R["gap_targets_zero"].append(float(np.abs(F[-2] - F[-1]).max()))
        if lab is not None:
            R["finals_summary"].append([[float(x[lab == 0].mean()), float(x[lab == 1].mean())] for x in F[-2:]])
        print(config, gamma, S, "spread %.2e resid %.1e cont %.1e targets-vs-zero %.3f" %
              (spread, max(res), max(con), R["gap_targets_zero"][-1]), flush=True)
    kap = kappa(gamma, C)
    R["kappa"] = kap; R["Sstar"] = 2 * kap * dmax / (1 + 2 * kap * dmax)
    out["runs"][str(gamma)] = R
dump(out, f"../data/v2_multistab_{config}.json")

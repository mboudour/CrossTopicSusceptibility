# Heterogeneous salience with consensus on both fundamental topics.
# The fundamental topics do not depend on topic 1, so for each realization we integrate them once
# (to T=400) and then integrate topic 1 with their limits as a constant input. For realization 0,
# we compare with full-system integration at several h (stored as 'fullcheck').
import sys, numpy as np
from common_v2 import *
kind = sys.argv[1]                      # "ER" or "SBM"
hs = np.round(np.linspace(0, 1, 21), 3)
SEEDS = range(20)
S = 0.5
out = dict(meta=meta(experiment="salience", kind=kind, S=S, seeds=[1000 + s for s in SEEDS], T=400, T_extra=200,
                     note="fundamentals initialized U[-.65,-.35], U[.35,.65]; topic 1 U[-1,1]; topic 1 integrated with constant input = fundamental limits"),
           h=hs.tolist(), runs={})

def network(seed):
    rng = np.random.default_rng(1000 + seed)
    A2, A3 = er(rng), er(rng)
    if kind == "SBM":
        A0, lab = sbm(rng)
    else:
        A0 = er(rng); lab = rng.permutation(np.repeat([0, 1], N // 2))
    x0 = np.vstack([rng.uniform(-1, 1, N), rng.uniform(-.65, -.35, N), rng.uniform(.35, .65, N)])
    return A0, A2, A3, lab, x0

def sources(A2, A3, x0, gamma):
    z = np.zeros(N)
    f = cascade_rhs([A2, A3], [z, z], [{}, {}], [[], []], gamma, C)
    y = solve_ivp(f, (0, 400), x0[1:].ravel(), rtol=RTOL, atol=ATOL).y[:, -1].reshape(2, N)
    assert np.ptp(y[0]) < 1e-6 and np.ptp(y[1]) < 1e-6
    return y[0].mean(), y[1].mean()

def full_rhs(A0, A2, A3, s1, s2, gamma):
    return cascade_rhs([A0, A2, A3], [s1 + s2, np.zeros(N), np.zeros(N)],
                            [{1: s1, 2: s2}, {}, {}], [[1, 2], [], []], gamma, C)

for gamma in [5, 20]:
    R = dict(gap=[], mixgap=[], normgap=[], sdA=[], sdB=[], D=[], resid=[], cont=[], k2=[], k3=[])
    for seed in SEEDS:
        A0, A2, A3, lab, x0 = network(seed)
        k2, k3 = sources(A2, A3, x0, gamma)
        u2, u3 = k2 * np.ones(N), k3 * np.ones(N)
        row = {k: [] for k in R}
        for h in hs:
            w = np.where(lab == 0, (1 + h) / 2, (1 - h) / 2)
            s1, s2 = S * w, S * (1 - w)
            f = sink_rhs(A0, s1 + s2, [s1, s2], [u2, u3], gamma)
            x, res, cont = settle(f, x0[0], 400, 200)
            a, b = x[lab == 0], x[lab == 1]
            gap = b.mean() - a.mean(); mix = h * (k3 - k2)
            row["gap"].append(gap); row["mixgap"].append(mix)
            row["normgap"].append(gap / mix if h > 0 else float("nan"))
            row["sdA"].append(a.std()); row["sdB"].append(b.std()); row["D"].append(ashman_D(a, b) if h > 0 else 0.0)
            row["resid"].append(res); row["cont"].append(cont); row["k2"].append(k2); row["k3"].append(k3)
            if seed == 0 and h in (0.0, 0.6):
                np.save(f"../data/v2_salience_{kind}_g{gamma}_h{h}.npy", np.vstack([x, lab]))
        for k in R: R[k].append([float(v) for v in row[k]])
        print(kind, gamma, seed, np.round(row["normgap"][2::4], 3), "%.1e %.1e" % (max(row["resid"]), max(row["cont"])), flush=True)
    # full-system check for realization 0
    A0, A2, A3, lab, x0 = network(0)
    k2, k3 = sources(A2, A3, x0, gamma)
    chk = []
    for h in [0.3, 0.6, 0.9]:
        w = np.where(lab == 0, (1 + h) / 2, (1 - h) / 2)
        s1, s2 = S * w, S * (1 - w)
        yf, _, _ = settle(full_rhs(A0, A2, A3, s1, s2, gamma), x0.ravel(), 400, 200)
        xs, _, _ = settle(sink_rhs(A0, s1 + s2, [s1, s2], [k2 * np.ones(N), k3 * np.ones(N)], gamma), x0[0], 400, 200)
        chk.append(float(np.abs(yf.reshape(3, N)[0] - xs).max()))
    R["fullcheck"] = chk
    print(kind, gamma, "full-vs-reduced max diff", chk, flush=True)
    # continuation sweeps (realization 0), up and down in h
    u2, u3 = k2 * np.ones(N), k3 * np.ones(N)
    cont = {}
    for direction, seq in [("up", hs), ("down", hs[::-1])]:
        x = x0[0].copy(); gaps = []
        for h in seq:
            w = np.where(lab == 0, (1 + h) / 2, (1 - h) / 2)
            x, _, _ = settle(sink_rhs(A0, S * np.ones(N), [S * w, S * (1 - w)], [u2, u3], gamma), x, 400, 200)
            gaps.append(float(x[lab == 1].mean() - x[lab == 0].mean()))
        cont[direction] = gaps if direction == "up" else gaps[::-1]
    R["continuation"] = cont
    R["cont_mixgap"] = [float(h * (k3 - k2)) for h in hs]
    print(kind, gamma, "continuation max |up-down| =", np.max(np.abs(np.array(cont["up"]) - np.array(cont["down"]))), flush=True)
    out["runs"][str(gamma)] = R
dump(out, f"../data/v2_salience_{kind}.json")

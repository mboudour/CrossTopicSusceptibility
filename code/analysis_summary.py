"""Recompute the principal summary statistics of the paper from the saved data in ../data.

Run:  python3 analysis_summary.py
Nothing is simulated; every number is read or derived from the files written by the experiment scripts.
"""
import json
import os

import numpy as np

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
TOL = 1e-7  # numerical-equilibrium threshold for residual and continued-integration displacement


def load(name):
    with open(os.path.join(D, name)) as f:
        return json.load(f)


def header(t):
    print("\n" + "=" * len(t) + "\n" + t + "\n" + "=" * len(t))


def a(x):
    return np.asarray(x, dtype=float)


# ---------------------------------------------------------------- two-person motif (Proposition 5.15)
header("Two-person motif: folds and cusp (v3_two_person_folds.json)")
tp = load("v3_two_person_folds.json")
for g in ("2", "5", "20"):
    print(f"gamma={g}: folds {tp[g]['folds']}  zeros of g'' in (0,1): {tp[g]['g2_zeros_in_(0,1)']}")
c = tp["cusp"]
print(f"cusp: gamma_c={c['gamma']:.4f}  D={c['D']:.4f}  S={c['S']:.4f}  "
      f"Gamma_DDD={c['Gamma_DDD']:.3f}  unfolding det={c['det_unfolding']:.4f}")

# ---------------------------------------------------------------- linearization (exp5)
header("Linearization check (exp5.json)")
e5 = load("exp5.json")
print(f"{len(e5)} cases; max |pred-obs| = {max(abs(r['pred'] - r['obs']) for r in e5):.2e}; "
      f"max equilibrium residual = {max(r['resid'] for r in e5):.2e}")

# ---------------------------------------------------------------- salience experiment
for kind in ("ER", "SBM"):
    header(f"Salience experiment, {kind} (v2_salience_{kind}.json)")
    s = load(f"v2_salience_{kind}.json")
    h = a(s["h"])
    for g, r in s["runs"].items():
        ng = a(r["normgap"])          # realizations x h
        res, cont = a(r["resid"]), a(r["cont"])
        pos = h > 0
        ok = (res < TOL) & (cont < TOL)
        print(f"gamma={g}: normalized gap, min over h>0 of the mean = {ng[:, pos].mean(0).min():.3f}; "
              f"min over runs and h>0 = {ng[:, pos].min():.3f}; "
              f"numerical equilibria {int(ok.sum())}/{ok.size}")
        means = ng.mean(0)
        for hv in (0.7, 0.75, 0.8, 1.0):
            j = int(np.argmin(abs(h - hv)))
            print(f"    h={h[j]:.2f}: mean {means[j]:.2f}  sd {ng[:, j].std(ddof=1):.2f}")
        sd = np.maximum(a(r["sdA"]), a(r["sdB"]))[:, pos]
        print(f"    max within-group sd at h>0 = {sd.max():.3f}; min D at h>0 = {a(r['D'])[:, pos].min():.2f}")

# ---------------------------------------------------------------- multistability
for kind in ("ERrand", "SBMpol"):
    header(f"Multistability, {kind} (v2_multistab_{kind}.json)")
    m = load(f"v2_multistab_{kind}.json")
    for g, r in m["runs"].items():
        res, cont = a(r["resid"]), a(r["cont"])
        print(f"gamma={g}: kappa={r['kappa']:.4f}  S*={r['Sstar']:.4f}  "
              f"max residual {res.max():.2e}  max displacement {cont.max():.2e}")

# ---------------------------------------------------------------- anchored individuals (Table SM: drift)
header("Anchored individuals (v2_zealots.json): drifting endpoints, gamma = 20")
z = load("v2_zealots.json")
f = a(z["f"])
print("f:          " + " ".join(f"{x:5.2f}" for x in f))
eq_cap, dr_cap, all_dr, all_res, all_cont = [], [], [], [], []
for rule in ("random", "high-degree", "low-degree"):
    r = z["runs"][f"20_{rule}"]
    res, cont, cap = a(r["resid"]), a(r["cont"]), a(r["frac_pole"])
    # arrays are indexed [f][realization]; transpose if stored the other way
    if res.shape[0] != len(f):
        res, cont, cap = res.T, cont.T, cap.T
    drift = (res >= TOL) | (cont >= TOL)
    print(f"{rule:12s}" + " ".join(f"{int(n):5d}" for n in drift.sum(1)) +
          f"   (f>0 total {int(drift[1:].sum())})")
    pe, pd = cap[1:][~drift[1:]], cap[1:][drift[1:]]
    eq_cap.append(pe); dr_cap.append(pd)
    all_res.append(res[1:][drift[1:]]); all_cont.append(cont[1:][drift[1:]])
    print(f"{'':12s}capture: equilibria mean {pe.mean():.3f}, drifting mean {pd.mean():.3f}")
pe, pd = np.concatenate(eq_cap), np.concatenate(dr_cap)
print(f"f>0: {pe.size} numerical equilibria (min capture {pe.min():.3f}), "
      f"{pd.size} drifting (min capture {pd.min():.3f}); drifting: max residual "
      f"{np.concatenate(all_res).max():.2e}, max displacement {np.concatenate(all_cont).max():.2e}")
r2 = [z["runs"][f"2_{k}"] for k in ("random", "high-degree", "low-degree")]
n2 = sum(int((((a(r["resid"]) >= TOL) | (a(r["cont"]) >= TOL))[1:] if a(r["resid"]).shape[0] == len(f)
              else ((a(r["resid"]).T >= TOL) | (a(r["cont"]).T >= TOL))[1:]).sum()) for r in r2)
print(f"gamma=2, f>0: drifting endpoints = {n2}")

# ---------------------------------------------------------------- deep DAG and discrete time
header("Deep DAG (v2_deepdag.json)")
dd = load("v2_deepdag.json")
for k, r in dd["runs"].items():
    res, cont = a(r["resid"]), a(r["cont"])
    print(f"{k}: max residual {res.max():.2e}, max displacement {cont.max():.2e}, "
          f"numerical equilibria {int(((res < TOL) & (cont < TOL)).sum())}/{res.size}")
header("Discrete time (v2_discrete.json)")
di = load("v2_discrete.json")
print(f"all met: {all(all(x) for x in di['met'])}; all frozen: {all(all(x) for x in di['frozen'])}; "
      f"max steps {max(max(x) for x in di['steps'])}; min boundary distance "
      f"{min(min(x) for x in di['boundary']):.3g}")

# ---------------------------------------------------------------- continuation (Table SM: realizations)
header("Continuation, realization 0 (v3_fold_summary.json)")
for k, v in load("v3_fold_summary.json").items():
    print(f"  {k}: {v}")

header("Strict-acceptance continuation (v4_continuation_ER_g20_r*_ds0.005.json)")
print(f"{'r':>2} {'points':>7} {'folds':>6} {'turning-point range':>22} {'max aug resid':>14} "
      f"{'min|a2|':>8} {'min|b|':>7} {'rej':>4} {'refail':>6}")
for rr in range(3):
    v = load(f"v4_continuation_ER_g20_r{rr}_ds0.005.json")
    br, fo = v["branch"], v["folds"]
    fh = a([x["h"] for x in fo])
    print(f"{rr:>2} {len(br):>7} {len(fo):>6}   [{fh.min():.4f}, {fh.max():.4f}] "
          f"{max(x['aug_resid'] for x in br):>14.2e} "
          f"{min(abs(x['a2']) for x in fo):>8.3f} {min(abs(x['b']) for x in fo):>7.3f} "
          f"{v['n_rejected_trial_steps']:>4} {v['n_failed_refinement_steps']:>6}")
    st = [x["npos"] == 0 for x in br]
    segs, i = [], 0
    while i < len(br):
        if st[i]:
            j = i
            while j + 1 < len(br) and st[j + 1]:
                j += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    fs = a([x["s"] for x in fo])
    lo = fo[int(np.argmin(abs(fs - br[segs[-1][0]]["s"])))]["h"]   # fold bounding the outer upper segment
    hi = fo[int(np.argmin(abs(fs - br[segs[0][1]]["s"])))]["h"]    # fold bounding the outer lower segment
    print(f"   hysteresis window (folds bounding the outer stable segments) ({lo:.4f}, {hi:.4f}); "
          f"stable segments {len(segs)}; max unstable directions {max(x['npos'] for x in br)}; "
          f"turning points in [{np.floor(fh.min() * 1e4) / 1e4:.4f}, {np.ceil(fh.max() * 1e4) / 1e4:.4f}] "
          f"(outward rounding); h range [{br[0]['h']:.4f}, {br[-1]['h']:.4f}]")
    print(f"   max Newton iterations {max(x['newton_its'] for x in br)}; "
          f"all Morse jumps 1: {all(abs(x['npos_after'] - x['npos_before']) == 1 for x in fo)}; "
          f"max |lambda0| at folds {max(abs(x['lam_closest_zero']) for x in fo):.1e}; "
          f"min second-smallest |eig| {min(x['second_smallest_abs_eig'] for x in fo):.4f}")

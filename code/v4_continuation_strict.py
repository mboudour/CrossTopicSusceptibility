"""Strict-acceptance pseudo-arclength continuation with fold diagnostics (audit of v3_continuation.py).

Differences from v3_continuation.py:
  * a corrector step is accepted only if the full augmented residual (F and the arclength
    constraint) is below 1e-12 in the max-norm within 30 Newton updates (no fallback);
  * turning-point refinement uses only successfully corrected points (a failed bisection
    step is recorded and counted);
  * every accepted point stores the augmented residual and the number of Newton updates;
  * at each refined turning point we evaluate the fold coefficients
        a2 = v . D^2_x F(x,h)[v,v]   (quadratic nondegeneracy)   and   b = v . F_h  (transversality),
    where v is the unit null vector of the symmetric Jacobian J (eigenvector of the eigenvalue
    closest to zero). A fold is nondegenerate when a2 != 0 and b != 0;
  * the realization can be chosen (seed 1000 + r, as in v2_salience.py).
Usage: python3 v4_continuation_strict.py ER 20 0.005 0

Original description (v3):
Pseudo-arclength continuation of equilibria of topic 1 in the salience experiment
(Section 9.3), for the fixed instance used in the parameter sweeps (realization 0, seed 1000).

Topic-1 equilibrium equation with constant upstream input (consensus values k2, k3):
  F(x,h) = (1-S) sum_j a_ij g(x_j - x_i) + S (mu_i(h) - x_i) = 0,
  mu_i(h) = w_i(h) k2 + (1 - w_i(h)) k3, w_i = (1+h)/2 in group A, (1-h)/2 in group B.
The Jacobian J = dF/dx is symmetric here (undirected network, uniform S), so its eigenvalues
are real; we record the number of positive eigenvalues along the branch. Folds are detected as
sign changes of the h-component of the tangent and refined by bisection on the arclength step.
Also re-runs the up/down sweeps of Section 9.3 recording residual and continued-change diagnostics.
"""
import sys, numpy as np
from common_v2 import *
from scipy.integrate import solve_ivp

kind = sys.argv[1] if len(sys.argv) > 1 else "ER"
gamma = float(sys.argv[2]) if len(sys.argv) > 2 else 20.0
DSMAX = float(sys.argv[3]) if len(sys.argv) > 3 else 0.005   # maximal arclength step
REAL = int(sys.argv[4]) if len(sys.argv) > 4 else 0           # realization (seed 1000 + REAL)
DO_SWEEPS = False
S = 0.5
rng = np.random.default_rng(1000 + REAL)
A2, A3 = er(rng), er(rng)
if kind == "SBM":
    A0, lab = sbm(rng)
else:
    A0 = er(rng); lab = rng.permutation(np.repeat([0, 1], N // 2))
x0 = np.vstack([rng.uniform(-1, 1, N), rng.uniform(-.65, -.35, N), rng.uniform(.35, .65, N)])
z = np.zeros(N)
f = cascade_rhs([A2, A3], [z, z], [{}, {}], [[], []], gamma, C)
y = solve_ivp(f, (0, 400), x0[1:].ravel(), rtol=RTOL, atol=ATOL).y[:, -1].reshape(2, N)
k2, k3 = y[0].mean(), y[1].mean()
E = Edges(A0)
sgn = np.where(lab == 0, 1.0, -1.0)           # dw/dh = sgn/2

def mu(h):
    w = np.where(lab == 0, (1 + h) / 2, (1 - h) / 2)
    return w * k2 + (1 - w) * k3
def F(x, h):
    return (1 - S) * E.peer(x, gamma, C) + S * (mu(h) - x)
def Fh(x, h):
    return S * sgn / 2 * (k2 - k3)
def J(x):
    d = x[E.j] - x[E.i]
    gpv = E.w * gprime(d, gamma, C)
    M = np.zeros((N, N)); M[E.i, E.j] = (1 - S) * gpv
    M[np.diag_indices(N)] = -(1 - S) * np.bincount(E.i, weights=gpv, minlength=N) - S
    return M
def gap(x): return float(x[lab == 1].mean() - x[lab == 0].mean())
def gpp(d):
    """g''(d) = -2 gamma d psi (1-psi) [3 + 2 gamma d^2 (2 psi - 1)] (Lemma 2.2(h))."""
    p = psi(d, gamma, C)
    return -2 * gamma * d * p * (1 - p) * (3 + 2 * gamma * d * d * (2 * p - 1))
def D2F(x, v):
    d = x[E.j] - x[E.i]
    return (1 - S) * np.bincount(E.i, weights=E.w * gpp(d) * (v[E.j] - v[E.i]) ** 2, minlength=N)
def aug_resid(x, h, xp, hp, t, ds):
    return float(np.abs(np.concatenate([F(x, h), [t[:-1] @ (x - xp) + t[-1] * (h - hp) - ds]])).max())

def newton_corrector(x, h, xp, hp, t, ds, tol=1e-12, maxit=30):
    """Solve F(x,h)=0 and t.(x-xp,h-hp)=ds. Strict: success only if the augmented residual < tol."""
    for it in range(maxit + 1):
        r = np.concatenate([F(x, h), [t[:-1] @ (x - xp) + t[-1] * (h - hp) - ds]])
        if np.abs(r).max() < tol: return x, h, True, it
        if it == maxit: break
        M = np.zeros((N + 1, N + 1)); M[:N, :N] = J(x); M[:N, N] = Fh(x, h); M[N] = t
        dz = np.linalg.solve(M, -r); x = x + dz[:N]; h = h + dz[N]
    return x, h, False, maxit

def tangent(x, h, tprev):
    M = np.zeros((N + 1, N + 1)); M[:N, :N] = J(x); M[:N, N] = Fh(x, h); M[N] = tprev
    rhs = np.zeros(N + 1); rhs[N] = 1.0
    t = np.linalg.solve(M, rhs); return t / np.linalg.norm(t)

# starting point: equilibrium at h=0 (consensus at the common mixture), unique there
h = 0.0
x, _, _ = settle(sink_rhs(A0, S * np.ones(N), [S * np.where(lab == 0, .5, .5), S * np.where(lab == 0, .5, .5)],
                          [k2 * np.ones(N), k3 * np.ones(N)], gamma), x0[0], 400, 200)
for _ in range(5):
    x = x - np.linalg.solve(J(x), F(x, h))
t = np.zeros(N + 1); t[N] = 1.0; t = tangent(x, h, t)
pts = []; folds = []; n_rejected = 0; n_refine_fail = 0; last_aug = 0.0; last_its = 0
ds = 2e-3; s_total = 0.0
while 0 <= h <= 1.0 + 1e-9 and len(pts) < 200000:
    ev = np.linalg.eigvalsh(J(x))
    pts.append(dict(h=float(h), gap=float(gap(x)), npos=int((ev > 0).sum()), lmax=float(ev.max()),
                    min_abs_eig=float(np.abs(ev).min()), th=float(t[-1]), s=float(s_total),
                    resid=float(np.abs(F(x, h)).max()), aug_resid=last_aug, newton_its=last_its))
    # predictor-corrector with step control
    while True:
        xn, hn, ok, its = newton_corrector(x + ds * t[:-1], h + ds * t[-1], x, h, t, ds)
        if ok and np.abs(xn - x).max() < 2 * DSMAX and abs(hn - h) < DSMAX:
            last_aug = aug_resid(xn, hn, x, h, t, ds); last_its = its; break
        n_rejected += 1
        ds /= 2
        if ds < 1e-10: raise RuntimeError("step too small")
    tn = tangent(xn, hn, t)
    if tn[-1] * t[-1] < 0:
        # fold between (x,h) and (xn,hn): refine by bisection on ds for the zero of the h-tangent
        a, b = 0.0, ds
        xm, hm = xn, hn; best = ds; refine_ok = True
        for _ in range(50):
            m = (a + b) / 2
            xm_, hm_, okm, _ = newton_corrector(x + m * t[:-1], h + m * t[-1], x, h, t, m)
            if not okm:
                refine_ok = False; n_refine_fail += 1; break
            xm, hm = xm_, hm_; best = m
            tm = tangent(xm, hm, t)
            if tm[-1] * t[-1] > 0: a = m
            else: b = m
        m = best
        evm, V = np.linalg.eigh(J(xm))
        k0 = int(np.argmin(np.abs(evm))); v = V[:, k0]
        a2 = float(v @ D2F(xm, v)); bcoef = float(v @ Fh(xm, hm))
        ae = np.sort(np.abs(evm))
        folds.append(dict(s=float(s_total + m), h=float(hm), gap=float(gap(xm)), lam_closest_zero=float(evm[np.argmin(np.abs(evm))]),
                          second_smallest_abs_eig=float(ae[1]), npos_before=int((np.linalg.eigvalsh(J(x)) > 0).sum()),
                          npos_after=int((np.linalg.eigvalsh(J(xn)) > 0).sum()), th_before=float(t[-1]), th_after=float(tn[-1]),
                          resid=float(np.abs(F(xm, hm)).max()), refine_ok=refine_ok, bisection_width=float(b - a),
                          a2=a2, b=bcoef, a2_rel=float(abs(a2) / np.abs(D2F(xm, np.abs(v))).max()) if np.abs(D2F(xm, np.abs(v))).max() > 0 else None))
        print("fold", folds[-1], flush=True)
    x, h, t = xn, hn, tn; s_total += ds
    ds = min(ds * 1.2, DSMAX)
    if len(pts) % 500 == 0: print('pt', len(pts), round(h,5), round(gap(x),4), pts[-1]['npos'], len(folds), flush=True)
    if len(folds) > 5000: print("too many folds; stopping"); break
    if hn < -0.05: break

# up/down sweeps of Section 9.3 with diagnostics
hs = np.round(np.linspace(0, 1, 21), 3); sweep = {}
for direction, seq in ([("up", hs), ("down", hs[::-1])] if DO_SWEEPS else []):
    xs = x0[0].copy(); rec = []
    for hh in seq:
        w = np.where(lab == 0, (1 + hh) / 2, (1 - hh) / 2)
        xs, res, cont = settle(sink_rhs(A0, S * np.ones(N), [S * w, S * (1 - w)], [k2 * np.ones(N), k3 * np.ones(N)], gamma), xs, 400, 200)
        ev = np.linalg.eigvalsh(J(xs))
        rec.append(dict(h=float(hh), gap=gap(xs), resid=res, cont=cont, lmax=float(ev.max())))
    sweep[direction] = rec if direction == "up" else rec[::-1]
out = dict(meta=meta(experiment="strict pseudo-arclength continuation with fold coefficients", kind=kind, gamma=gamma, S=S,
                     seed=1000 + REAL, realization=REAL, k2=float(k2), k3=float(k3),
                     method="pseudo-arclength, strict Newton corrector (augmented residual < 1e-12, max 30 updates), dense Jacobian"),
           branch=pts, folds=folds, n_rejected_trial_steps=n_rejected, n_failed_refinement_steps=n_refine_fail)
out["meta"]["ds_max"] = DSMAX
dump(out, f"../data/v4_continuation_{kind}_g{int(gamma)}_r{REAL}_ds{DSMAX:g}.json")
print("done", len(pts), "points;", len(folds), "folds; max resid", max(p["resid"] for p in pts))

"""Shared helpers for the revised experiments (v2).

Graph repair rule: if a sampled undirected graph is disconnected, we repeatedly join the
first two connected components (in networkx's component order) by one edge between a
uniformly random node of each, using the same random generator.
"""
import json, platform, numpy as np, scipy, networkx
from scipy.integrate import solve_ivp
from ctsmodel import *

N = 200
C = 0.5
RTOL, ATOL = 1e-8, 1e-10

def meta(**kw):
    d = dict(numpy=np.__version__, scipy=scipy.__version__, networkx=networkx.__version__,
             python=platform.python_version(), solver="scipy.integrate.solve_ivp RK45",
             rtol=RTOL, atol=ATOL, n=N, c=C)
    d.update(kw); return d

def er(rng, n=N, p=0.05):
    return normalize(ensure_connected(er_graph(n, p, rng), rng))

def sbm(rng, n=N):
    A, lab = sbm_graph([n // 2, n // 2], 0.09, 0.01, rng)
    return normalize(ensure_connected(A, rng)), lab

def sink_rhs(A, St, s_list, u_list, gamma, c=C):
    return lambda t, x: topic_rhs(x, A, St, s_list, u_list, gamma, c)

def settle(f, x0, T, T_extra):
    """Integrate to T, then continue for T_extra; return state, residual, continued change."""
    x1 = solve_ivp(f, (0, T), x0, rtol=RTOL, atol=ATOL).y[:, -1]
    x2 = solve_ivp(f, (0, T_extra), x1, rtol=RTOL, atol=ATOL).y[:, -1]
    return x2, float(np.abs(f(0, x2)).max()), float(np.abs(x2 - x1).max())

def ashman_D(a, b):
    sa, sb = a.std(), b.std()
    return float(abs(a.mean() - b.mean()) * np.sqrt(2) / np.sqrt(sa**2 + sb**2 + 1e-300))

def dump(obj, path):
    json.dump(obj, open(path, "w"))


# ---------------- sparse (edge-list) right-hand sides ----------------
class Edges:
    """Edge list of a weight matrix A: a_ij > 0 means j influences i."""
    def __init__(self, A):
        self.i, self.j = np.nonzero(A)
        self.w = A[self.i, self.j]
        self.n = A.shape[0]
    def peer(self, x, gamma, c=C):
        d = x[self.j] - x[self.i]
        return np.bincount(self.i, weights=self.w * g(d, gamma, c), minlength=self.n)

def sink_rhs(A, St, s_list, u_list, gamma, c=C):
    E = A if isinstance(A, Edges) else Edges(A)
    q = sum(s * u for s, u in zip(s_list, u_list))
    one_m = 1.0 - St
    return lambda t, x: one_m * E.peer(x, gamma, c) + q - St * x

def cascade_rhs(A_list, Smat, s_tensor, upstream, gamma, c=C):
    Es = [A if isinstance(A, Edges) else Edges(A) for A in A_list]
    m = len(Es); n = Es[0].n
    def f(t, y):
        X = y.reshape(m, n); out = np.empty_like(X)
        for al in range(m):
            cross = np.zeros(n)
            for b in upstream[al]:
                cross += s_tensor[al][b] * (X[b] - X[al])
            out[al] = (1.0 - Smat[al]) * Es[al].peer(X[al], gamma, c) + cross
        return out.ravel()
    return f

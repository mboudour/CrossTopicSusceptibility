"""Core routines for the cross-topic susceptibility bounded-confidence model.

State x has shape (m, n): m topics, n individuals, opinions in [-1, 1].
Topic 0 is the sink; topics listed in `upstream[alpha]` feed topic alpha.
"""
import numpy as np
from scipy.integrate import solve_ivp


def psi(d, gamma, c):
    """Squared-distance sigmoidal confidence kernel (real-analytic in d)."""
    z = np.clip(gamma * (d * d - c * c), -700, 700)
    return 1.0 / (1.0 + np.exp(z))


def g(d, gamma, c):
    return d * psi(d, gamma, c)


def gprime(d, gamma, c):
    p = psi(d, gamma, c)
    return p * (1.0 - 2.0 * gamma * d * d * (1.0 - p))


def kappa(gamma, c, dmax=2.0, npts=200001):
    """Largest negative slope of g on |d| <= dmax."""
    d = np.linspace(0, dmax, npts)
    return float(np.max(np.maximum(-gprime(d, gamma, c), 0.0)))


def Gmax(gamma, c, dmax=2.0, npts=200001):
    d = np.linspace(0, dmax, npts)
    return float(np.max(np.abs(g(d, gamma, c))))


def er_graph(n, p, rng):
    U = rng.random((n, n)) < p
    A = np.triu(U, 1)
    A = (A | A.T).astype(float)
    return A


def sbm_graph(sizes, pin, pout, rng):
    n = sum(sizes)
    lab = np.concatenate([np.full(s, k) for k, s in enumerate(sizes)])
    P = np.where(lab[:, None] == lab[None, :], pin, pout)
    U = rng.random((n, n)) < P
    A = np.triu(U, 1)
    A = (A | A.T).astype(float)
    return A, lab


def ensure_connected(A, rng):
    """Add edges between components until connected (keeps symmetry)."""
    import networkx as nx
    G = nx.from_numpy_array(A)
    comps = [list(c) for c in nx.connected_components(G)]
    while len(comps) > 1:
        a = rng.choice(comps[0]); b = rng.choice(comps[1])
        A[a, b] = A[b, a] = 1.0
        G.add_edge(a, b)
        comps = [list(c) for c in nx.connected_components(G)]
    return A


def normalize(A):
    """Symmetric scaling a_ij = A_ij / mean degree, so weighted degrees are ~1."""
    kbar = A.sum(1).mean()
    return A / kbar


def topic_rhs(x, a, S, s_up, u_up, gamma, c):
    """Right-hand side for one topic.

    x     : (n,) opinions on this topic
    a     : (n,n) peer weights (a_ij = influence of j on i)
    S     : (n,) total cross-topic susceptibility of each person, in [0,1]
    s_up  : list of (n,) arrays, s_{i,alpha beta} for each upstream beta
    u_up  : list of (n,) arrays, current upstream opinions x_{i beta}
    """
    D = x[None, :] - x[:, None]          # D_ij = x_j - x_i
    peer = (a * g(D, gamma, c)).sum(1)
    cross = np.zeros_like(x)
    for s, u in zip(s_up, u_up):
        cross += s * (u - x)
    return (1.0 - S) * peer + cross


def full_rhs_factory(A_list, Smat, s_tensor, upstream, gamma, c):
    """A_list[alpha]: peer weights; Smat[alpha]: (n,) totals;
    s_tensor[alpha]: dict beta->(n,) ; upstream[alpha]: list of beta."""
    m = len(A_list); n = A_list[0].shape[0]

    def f(t, y):
        X = y.reshape(m, n)
        out = np.empty_like(X)
        for al in range(m):
            ups = upstream[al]
            out[al] = topic_rhs(X[al], A_list[al], Smat[al],
                                [s_tensor[al][b] for b in ups],
                                [X[b] for b in ups], gamma, c)
        return out.ravel()
    return f


def integrate(f, y0, T, rtol=1e-7, atol=1e-9, t_eval=None, method="RK45"):
    sol = solve_ivp(f, (0, T), y0, rtol=rtol, atol=atol, t_eval=t_eval,
                    method=method)
    return sol


def topic_jacobian(x, a, S, gamma, c):
    """Jacobian of a single topic's vector field w.r.t. its own opinions."""
    D = x[None, :] - x[:, None]
    gp = a * gprime(D, gamma, c)
    np.fill_diagonal(gp, 0.0)
    J = (1.0 - S)[:, None] * gp
    J[np.diag_indices_from(J)] = -(1.0 - S) * gp.sum(1) - S
    return J


def gershgorin_margin(x, a, S, gamma, c):
    """min_i [ S_i - 2(1-S_i) sum_j a_ij (g'(x_j-x_i))_- ]  (state-dependent)."""
    D = x[None, :] - x[:, None]
    neg = np.maximum(-gprime(D, gamma, c), 0.0) * a
    np.fill_diagonal(neg, 0.0)
    return float(np.min(S - 2.0 * (1.0 - S) * neg.sum(1)))


def count_clusters(x, eps=0.01):
    xs = np.sort(x)
    return int(1 + np.sum(np.diff(xs) > eps))

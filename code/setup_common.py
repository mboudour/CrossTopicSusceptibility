# Helpers used by exp1_traj.py and exp5_spectrum.py (dense right-hand sides).
import numpy as np
from ctsmodel import *

n = 200
C = 0.5

def make_sources(rng, n=n, p=0.05):
    A2 = normalize(ensure_connected(er_graph(n, p, rng), rng))
    A3 = normalize(ensure_connected(er_graph(n, p, rng), rng))
    return A2, A3

def run_three(A0, A2, A3, s1, s2, x0, gamma, T=300, c=C, t_eval=None):
    n = A0.shape[0]
    Sm = [s1 + s2, np.zeros(n), np.zeros(n)]
    st = [{1: s1, 2: s2}, {}, {}]
    ups = [[1, 2], [], []]
    f = full_rhs_factory([A0, A2, A3], Sm, st, ups, gamma, c)
    return integrate(f, x0.ravel(), T, t_eval=t_eval)

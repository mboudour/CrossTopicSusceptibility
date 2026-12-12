# Validate the linearization: predicted vs observed local decay rate of a downstream topic.
import numpy as np, json
from setup_common import *
from scipy.integrate import solve_ivp
out = []
rng = np.random.default_rng(11)
A0 = normalize(ensure_connected(er_graph(n, 0.05, rng), rng))
w = rng.uniform(0, 1, n); u2 = -0.5 * np.ones(n); u3 = 0.5 * np.ones(n)
x0 = rng.uniform(-1, 1, n)
for gamma in [5, 20]:
    for S in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        s1 = S * w; s2 = S * (1 - w); St = s1 + s2
        f = lambda t, x: topic_rhs(x, A0, St, [s1, s2], [u2, u3], gamma, C)
        xs = solve_ivp(f, (0, 3000), x0, rtol=1e-11, atol=1e-13).y[:, -1]
        J = topic_jacobian(xs, A0, St, gamma, C)
        ev = np.linalg.eigvals(J); pred = -ev.real.max()
        gm = gershgorin_margin(xs, A0, St, gamma, C)
        vals, vecs = np.linalg.eig(J); kmax = np.argmax(vals.real)
        v = np.real(vecs[:, kmax]); v /= np.abs(v).max()
        d0 = rng.standard_normal(n); d0 = 0.5 * d0 / np.abs(d0).max() + v; d0 *= 1e-4 / np.abs(d0).max()
        Tw = 12.0 / pred
        te = np.linspace(0, Tw, 200)
        sol = solve_ivp(f, (0, Tw), xs + d0, t_eval=te, rtol=1e-12, atol=1e-15)
        e = np.linalg.norm(sol.y - xs[:, None], axis=0)
        sel = slice(130, 200)
        obs = -np.polyfit(te[sel], np.log(e[sel]), 1)[0]
        out.append(dict(gamma=gamma, S=S, pred=float(pred), obs=float(obs), gersh=gm,
                        resid=float(np.abs(f(0, xs)).max())))
        print(gamma, S, round(pred, 5), round(obs, 5), round(gm, 4), np.abs(f(0, xs)).max())
json.dump(out, open("../data/exp5.json", "w"))

import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ctsmodel import psi, g, gprime, kappa

BLUE, ORANGE, AQUA, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#52514e",
    "axes.linewidth": 0.6, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
D = "../data/"; F = "../figs/"
C = 0.5

# Kernel
d = np.linspace(-2, 2, 2001)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
for gm, col in zip([2, 5, 20], [BLUE, ORANGE, AQUA]):
    ax[0].plot(d, psi(d, gm, C), color=col, label=fr"$\gamma={gm}$")
    ax[1].plot(d, g(d, gm, C), color=col)
    ax[2].plot(d, gprime(d, gm, C), color=col)
ax[0].set_title(r"kernel $\psi(d)$"); ax[1].set_title(r"$g(d)=d\,\psi(d)$"); ax[2].set_title(r"slope $g'(d)$")
for a in ax: a.set_xlabel(r"opinion difference $d$")
ax[2].axhline(0, color=INK, lw=0.6)
h_, l_ = ax[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
fig.savefig(F + "fig_kernel.pdf"); plt.close(fig)

# Trajectories
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True, sharey=True)
rng = np.random.default_rng(0)
idx = None   # the same 50 individuals are displayed in both rows (same networks and initial opinions)
for r, tag in enumerate(["a", "b"]):
    z = np.load(D + f"exp1_{tag}.npz"); t = z["t"]; Y = z["y"]; S = float(z["S"])
    if idx is None:
        idx = rng.choice(Y.shape[1], 50, replace=False)
    for c_, (k, name) in enumerate([(1, "topic 2 (fundamental)"), (2, "topic 3 (fundamental)"), (0, "topic 1 (dependent)")]):
        a = ax[r, c_]
        col = BLUE if k else ORANGE
        a.plot(t, Y[k, idx, :].T, color=col, lw=0.6, alpha=0.6)
        if r == 0: a.set_title(name)
        if c_ == 0: a.set_ylabel(fr"$S={S}$" + "\nopinion")
        if r == 1: a.set_xlabel("time")
fig.savefig(F + "fig_traj.pdf"); plt.close(fig)

# Spectrum
E5 = json.load(open(D + "exp5.json"))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
for gm, col, mk in [(5, BLUE, "o"), (20, ORANGE, "s")]:
    rows = [r for r in E5 if r["gamma"] == gm]
    S = np.array([r["S"] for r in rows]); pr = np.array([r["pred"] for r in rows]); ob = np.array([r["obs"] for r in rows])
    gb = np.array([r["gersh"] for r in rows])
    ax[0].plot(pr, ob, ls="none", marker=mk, ms=5, mfc="none", mec=col, label=fr"$\gamma={gm}$")
    ax[1].plot(S, pr, color=col, marker=mk, ms=4, label=fr"predicted, $\gamma={gm}$")
    ax[1].plot(S, gb, color=col, ls=":", lw=1.0, label=fr"Gershgorin bound, $\gamma={gm}$")
lim = [0, 1]
ax[0].plot(lim, lim, color=INK, lw=0.7, ls="--")
ax[0].set_xlabel(r"predicted rate $-\mathrm{sa}(J_{11})$"); ax[0].set_ylabel("observed decay rate"); ax[0].legend(frameon=False)
ax[1].plot([0, 1], [0, 1], color=INK, lw=0.7, ls="--", label=r"$S$")
ax[1].set_xlabel(r"uniform total susceptibility $S$"); ax[1].set_ylabel("local rate"); ax[1].set_ylim(-0.25, 1.0)
ax[1].legend(frameon=False, fontsize=7, loc="upper left")
fig.savefig(F + "fig_spectrum.pdf"); plt.close(fig)

print("ok")

import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.6, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.5, "lines.linewidth": 1.5,
    "savefig.bbox": "tight", "pdf.fonttype": 42})
D = "../data/"; F = "../figs/"
J = lambda p: json.load(open(D + p))
def band(ax, x, Y, col, label, ls="-", mk="o"):
    Y = np.array(Y, float); m = np.nanmean(Y, 0); s = np.nanstd(Y, 0)
    ax.plot(x, m, color=col, ls=ls, marker=mk, ms=3.5, label=label)
    ax.fill_between(x, m - s, m + s, color=col, alpha=0.15, lw=0)

# ---------- salience ----------
if os.path.exists(D + "v2_salience_ER.json") and os.path.exists(D + "v2_salience_SBM.json"):
    E = {k: J(f"v2_salience_{k}.json") for k in ["ER", "SBM"]}
    h = np.array(E["ER"]["h"])
    fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.45))
    v0 = np.load(D + "v2_salience_SBM_g20_h0.0.npy"); v6 = np.load(D + "v2_salience_SBM_g20_h0.6.npy")
    bins = np.linspace(-0.6, 0.6, 61)
    ax[0].hist(v0[0], bins=bins, color=GRAY, alpha=0.7, label="$h=0$")
    ax[0].hist(v6[0][v6[1] == 0], bins=bins, color=BLUE, alpha=0.85, label="$h=0.6$, group A")
    ax[0].hist(v6[0][v6[1] == 1], bins=bins, color=ORANGE, alpha=0.85, label="$h=0.6$, group B")
    ax[0].set_xlabel("endpoint opinion on topic 1"); ax[0].set_ylabel("individuals"); ax[0].legend(frameon=False, loc="center left")
    ax[0].set_title("SBM, $\\gamma=20$")
    for kind, col in [("ER", BLUE), ("SBM", ORANGE)]:
        for gm, ls, mk in [("5", "-", "o"), ("20", "--", "s")]:
            band(ax[1], h[1:], np.array(E[kind]["runs"][gm]["normgap"])[:, 1:], col, f"{kind}, $\\gamma={gm}$", ls, mk)
    ax[1].axhline(1, color=INK, lw=0.7, ls=":")
    ax[1].set_xlabel("salience heterogeneity $h$"); ax[1].set_ylabel("gap / mixture gap"); ax[1].set_ylim(0, 1.08)
    ax[1].legend(frameon=False, loc="lower center", ncol=2, fontsize=6.5); ax[1].set_title("mean $\\pm$ sd, 20 realizations")
    # pseudo-arclength continuation of the equilibrium branch (ER, gamma=20, realization 0) + sweeps
    CB = J("v3_continuation_ER_g20.json")
    hb = np.array([p["h"] for p in CB["branch"]]); gb = np.array([p["gap"] for p in CB["branch"]])
    nb = np.array([p["npos"] for p in CB["branch"]])
    ax[2].plot(hb, gb, color=GRAY, lw=0.6, label="unstable equilibria")
    ax[2].plot(hb, np.where(nb == 0, gb, np.nan), color=BLUE, lw=1.8, label="stable equilibria")
    for dr, mk in [("up", "^"), ("down", "v")]:
        SW = CB["sweeps"][dr]
        ax[2].plot([q["h"] for q in SW], [q["gap"] for q in SW], mk, color=ORANGE, ms=4, mfc="none",
                   label="sweep, increasing $h$" if dr == "up" else "sweep, decreasing $h$")
    ax[2].plot(h, E["ER"]["runs"]["20"]["cont_mixgap"], color=INK, lw=0.7, ls=":", label="mixture gap")
    ax[2].set_xlim(0.6, 0.85); ax[2].set_ylim(0.25, 0.9)
    ax[2].set_xlabel("salience heterogeneity $h$"); ax[2].set_ylabel("gap between group means")
    h_, l_ = ax[2].get_legend_handles_labels(); ax[2].set_title("ER, $\\gamma=20$: equilibrium branch")
    fig.tight_layout(); fig.legend(h_, l_, frameon=False, fontsize=6.5, loc="lower center", ncol=5, bbox_to_anchor=(0.55, -0.07)); fig.savefig(F + "fig_salience.pdf"); plt.close(fig)

# ---------- bistability ----------
if os.path.exists(D + "v2_bistability.json"):
    B = J("v2_bistability.json")
    have_net = os.path.exists(D + "v2_multistab_ERrand.json") and os.path.exists(D + "v2_multistab_SBMpol.json")
    fig, ax = plt.subplots(1, 3 if have_net else 2, figsize=(7.3, 2.45))
    # exact bifurcation diagrams: equilibria are the graph S = sigma(D) (Proposition 5.15)
    from ctsmodel import g as g_, gprime as gp_
    FO = J("v3_two_person_folds.json")
    for k, gm in enumerate(["20", "5"]):
        G = float(gm); Dg = np.concatenate([np.linspace(1e-6, 0.95, 4000), 1 - np.logspace(np.log10(0.05), -9, 4000)])
        gv = g_(Dg, G, 0.5); sig = 2 * gv / (1 - Dg + 2 * gv); hv = (1 - Dg) * gp_(Dg, G, 0.5) + gv
        st = hv > 0
        for mask, col, lab in [(st, BLUE, "stable"), (~st, ORANGE, "unstable")]:
            ax[k].plot(np.where(mask, sig, np.nan), np.where(mask, Dg, np.nan), color=col, lw=1.6, label=lab)
        for fp in FO[gm]["folds"]:
            ax[k].plot(fp["S"], fp["D"], "o", color=INK, ms=3.5, zorder=5)
        ax[k].set_xlabel("total susceptibility $S$"); ax[k].set_ylabel("opinion difference $D$")
        ax[k].set_title(f"two-person motif, $\\gamma={gm}$")
        if gm == "20":
            ax[k].set_xscale("log"); ax[k].set_xlim(1e-5, 1)
        else:
            ax[k].set_xlim(0, 1)
    ax[0].legend(frameon=False, loc="center left")
    if have_net:
        for cfg, col, lab in [("ERrand", BLUE, "ER, random weights"), ("SBMpol", ORANGE, "SBM, opposite salience")]:
            M = J(f"v2_multistab_{cfg}.json")
            for gm, ls, mk in [("5", "-", "o"), ("20", "--", "s")]:
                R = M["runs"][gm]; ax[2].plot(M["S"], np.maximum(R["spread"], 1e-12)  # clip exact zeros at 1e-12 for the log axis
               , color=col, ls=ls, marker=mk, ms=3, label=f"{lab}, $\\gamma={gm}$")
        ax[2].set_yscale("log"); ax[2].set_xscale("symlog", linthresh=0.01); ax[2].set_xlim(0, 1); ax[2].set_xticks([0, 0.01, 0.1, 1]); ax[2].set_xticklabels(["0", "0.01", "0.1", "1"])
        ax[2].set_xlabel("total susceptibility $S$"); ax[2].set_ylabel("max endpoint distance")
        h_, l_ = ax[2].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=6.5, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06)); ax[2].set_title("200-node networks")
    fig.tight_layout(); fig.savefig(F + "fig_bistable.pdf"); plt.close(fig)

# ---------- zealots ----------
if os.path.exists(D + "v2_zealots.json"):
    Z = J("v2_zealots.json"); f = np.array(Z["f"])
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 2.5))
    for k, gm in enumerate(["2", "20"]):
        for place, col, mk in [("random", BLUE, "o"), ("high-degree", ORANGE, "s"), ("low-degree", AQUA, "^")]:
            band(ax[k], f, Z["runs"][f"{gm}_{place}"]["frac_pole"], col, place, "-", mk)
        ax[k].set_xlabel("fraction of fully anchored individuals $f$"); ax[k].set_ylabel("fraction within 0.05 of a pole")
        ax[k].set_title(f"$\\gamma={gm}$"); ax[k].set_ylim(-0.05, 1.05)
    ax[0].legend(frameon=False, loc="center left")
    fig.tight_layout(); fig.savefig(F + "fig_zealots.pdf"); plt.close(fig)

# ---------- deep DAG ----------
if os.path.exists(D + "v2_deepdag.json"):
    G = J("v2_deepdag.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 2.5), sharey=True)
    for k, gm in enumerate(["5", "20"]):
        Ss = [0.2, 0.5, 0.8]; x = np.arange(3); wdt = 0.25
        for j, (lvl, col, name) in enumerate([((1, 2), BLUE, "level 1 (topics 2, 3)"), ((0,), ORANGE, "level 2 (topic 1)")]):
            m = [np.mean([np.mean([r[t] for t in lvl]) for r in G["runs"][f"{gm}_{S}"]["sd"]]) for S in Ss]
            s = [np.std([np.mean([r[t] for t in lvl]) for r in G["runs"][f"{gm}_{S}"]["sd"]]) for S in Ss]
            ax[k].bar(x + (j - 0.5) * wdt, m, wdt * 0.92, yerr=s, color=col, label=name, capsize=2)
        ax[k].set_xticks(x); ax[k].set_xticklabels([f"$S={S}$" for S in Ss]); ax[k].set_title(f"$\\gamma={gm}$")
        ax[k].set_ylabel("std. dev. of endpoint opinions")
    ax[0].legend(frameon=False, loc="center left")
    fig.tight_layout(); fig.savefig(F + "fig_deepdag.pdf"); plt.close(fig)

# ---------- discrete ----------
if os.path.exists(D + "v2_discrete.json"):
    Q = J("v2_discrete.json"); S = np.array(Q["S"])
    fig, ax = plt.subplots(1, 2, figsize=(7.3, 2.4))
    band(ax[0], S, Q["sd"], BLUE, "topic 1")
    ax[0].set_xlabel("total susceptibility $S$"); ax[0].set_ylabel("std. dev. on topic 1")
    band(ax[1], S, Q["steps"], ORANGE, "steps", mk="s")
    ax[1].set_xlabel("total susceptibility $S$"); ax[1].set_ylabel("steps to stopping criterion")
    fig.tight_layout(); fig.savefig(F + "fig_discrete.pdf"); plt.close(fig)
print("figs done")

# ---------- supplementary: continuation branch vs arclength ----------
if os.path.exists(D + "v3_continuation_ER_g20.json"):
    CB = J("v3_continuation_ER_g20.json"); Bp = CB["branch"]
    if "s" in Bp[0]:
        s_ = np.array([p["s"] for p in Bp]); h_ = np.array([p["h"] for p in Bp]); n_ = np.array([p["npos"] for p in Bp])
        fs = np.array([f["s"] for f in CB["folds"]]); fh = np.array([f["h"] for f in CB["folds"]])
        fig, ax = plt.subplots(2, 2, figsize=(7.3, 4.2), sharex="col", gridspec_kw=dict(height_ratios=[2, 1]))
        for col, (lo, hi) in enumerate([(s_.min(), s_.max()), (fs.min() - 0.3, fs.min() + 3.0)]):
            m = (s_ >= lo) & (s_ <= hi)
            ax[0, col].plot(s_[m], h_[m], color=GRAY, lw=0.6)
            ax[0, col].plot(s_[m], np.where(n_[m] == 0, h_[m], np.nan), color=BLUE, lw=1.6, label="stable")
            mf = (fs >= lo) & (fs <= hi)
            ax[0, col].plot(fs[mf], fh[mf], "o", color=ORANGE, ms=2.2, label="turning points")
            ax[1, col].step(s_[m], n_[m], where="post", color=INK, lw=0.8)
            ax[1, col].set_xlabel("arclength $s$"); ax[1, col].set_ylabel("Morse index"); ax[0, col].set_ylabel("$h$")
        ax[0, 0].set_title("whole branch"); ax[0, 1].set_title("detail near the first turning point")
        ax[0, 0].legend(frameon=False, loc="lower right")
        fig.tight_layout(); fig.savefig(F + "fig_supp_continuation.pdf"); plt.close(fig)

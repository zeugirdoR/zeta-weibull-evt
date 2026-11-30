#!/usr/bin/env python3
"""Generates publication-ready Figure 2: True Keating-Snaith N_KS Convergence & Threshold Ablations."""
import json
import math
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_phase1b")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    with open(os.path.join(BASE_DIR, "results_phase1b_atlas.json")) as f:
        rep = json.load(f)

    N_ge4 = [4, 6, 8, 12, 16, 24, 32, 48, 64]
    xi_ge4 = np.array([rep["haar_un"][str(n)]["gpd_xi_decl95"] for n in N_ge4])
    popt, _ = optimize.curve_fit(lambda n, a, b: -a / (np.log(n) + b), np.array(N_ge4, float), xi_ge4, p0=[0.6, 1.0])
    a4, b4 = float(popt[0]), float(popt[1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    ns = np.geomspace(3.2, 70.0, 300)
    ax1.plot(
        ns,
        -a4 / (np.log(ns) + b4),
        "k-",
        lw=2.2,
        label=rf"Haar $U(N\geq 4)$ Law: $\xi(N) = -\frac{{{a4:.2f}}}{{\ln N + {b4:.2f}}}$",
    )
    ax1.axhline(0.0, color="gray", ls="--", lw=1.0, label=r"Asymptotic Gumbel / FHK ($\xi=0$)")

    un_ns = [3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    un_xis = [rep["haar_un"][str(n)]["gpd_xi_decl95"] for n in un_ns]
    un_err = [
        [un_xis[i] - rep["haar_un"][str(un_ns[i])]["gpd_ci95"][0] for i in range(len(un_ns))],
        [rep["haar_un"][str(un_ns[i])]["gpd_ci95"][1] - un_xis[i] for i in range(len(un_ns))],
    ]
    ax1.errorbar(un_ns, un_xis, yerr=un_err, fmt="o", color="#1f77b4", ms=6.5, capsize=3, label=r"Haar $U(N)$ ($N \in [3, 64]$)")

    z_ks, z_xi, z_lo, z_hi = [], [], [], []
    for _, v in rep["zeta_gl1"].items():
        n_ks = 2.0 * math.pi * v["N_eff"]
        z_ks.append(n_ks)
        z_xi.append(v["gpd_xi_decl95"])
        z_lo.append(v["gpd_xi_decl95"] - v["gpd_ci95"][0])
        z_hi.append(v["gpd_ci95"][1] - v["gpd_xi_decl95"])
    ax1.errorbar(
        z_ks,
        z_xi,
        yerr=[z_lo, z_hi],
        fmt="s-",
        color="#d62728",
        lw=1.5,
        ms=6.5,
        capsize=3,
        label=r"$GL(1)\ \zeta(\frac{1}{2}+it)$ ($T=10^5 \to 10^{11}$)",
    )

    styles = {
        "Ramanujan_Delta_k12": ("^--", "#2ca02c", r"Open-GRH $GL(2)\ L(s, \Delta_{12})$"),
        "Elliptic_11a1_rk0": ("D--", "#9467bd", r"Open-GRH $GL(2)\ L(s, E_{11\mathrm{a}1})$ (rk 0)"),
        "Elliptic_37a1_rk1": ("v--", "#ff7f0e", r"Open-GRH $GL(2)\ L(s, E_{37\mathrm{a}1})$ (BSD rk 1)"),
    }
    for fam, (fmt, col, leg) in styles.items():
        xs, ys, lo, hi = [], [], [], []
        for _, v in rep["automorphic_gl2"][fam].items():
            n_ks = 2.0 * math.pi * v["N_eff_gl2"]
            xs.append(n_ks)
            ys.append(v["gpd_xi_decl95"])
            lo.append(v["gpd_xi_decl95"] - v["gpd_ci95"][0])
            hi.append(v["gpd_ci95"][1] - v["gpd_xi_decl95"])
        ax1.errorbar(xs, ys, yerr=[lo, hi], fmt=fmt, color=col, lw=1.3, ms=6.5, capsize=3, label=leg)

    ax1.set_xscale("log")
    ax1.set_xlabel(r"True Keating–Snaith Matrix Dimension $N_{\mathrm{KS}} = \ln\mathfrak{q}(L, T)$", fontsize=10.5)
    ax1.set_ylabel(r"Declustered GPD Weibull Tail Index $\hat{\xi}$", fontsize=10.5)
    ax1.set_title(r"(A) Convergence of $\zeta(s)$ to $U(N_{\mathrm{KS}})$ & $GL(2)$ Arithmetic Excess", fontsize=10.8)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")

    t_keys = list(rep["zeta_gl1"].keys())
    x_idx = np.arange(len(t_keys))
    ax2.plot(x_idx, [rep["zeta_gl1"][k]["ablation_xi_raw_undecl"] for k in t_keys], "x--", color="#7f7f7f", lw=1.4, label="Undeclustered Raw Step GPD (q=0.95)")
    ax2.plot(x_idx, [rep["zeta_gl1"][k]["ablation_xi_q93"] for k in t_keys], "^:", color="#2ca02c", lw=1.4, label="Declustered GPD (q=0.93)")
    ax2.plot(x_idx, [rep["zeta_gl1"][k]["gpd_xi_decl95"] for k in t_keys], "o-", color="#d62728", lw=2.0, label="Declustered GPD (q=0.95, Primary)")
    ax2.plot(x_idx, [rep["zeta_gl1"][k]["ablation_xi_q97"] for k in t_keys], "v:", color="#9467bd", lw=1.4, label="Declustered GPD (q=0.97)")
    ax2.plot(x_idx, [rep["zeta_gl1"][k]["gev_xi_train"] for k in t_keys], "s-.", color="#1f77b4", lw=1.6, label="Parameter-Free Block-Maxima GEV")
    ax2.axhline(0.0, color="gray", ls="--", lw=1.0)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([rf"$T=10^{{{int(round(math.log10(float(k))))}}}$" for k in t_keys])
    ax2.set_ylabel(r"Estimated Weibull Tail Index $\hat{\xi}$", fontsize=10.5)
    ax2.set_title(r"(B) Hostile Threshold & Declustering Ablation on $\zeta(\frac{1}{2}+it)$", fontsize=10.8)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout()
    out_fig = os.path.join(BASE_DIR, "keating_snaith_arithmetic_excess.png")
    plt.savefig(out_fig, dpi=200)
    print("Saved clean figure:", out_fig)


if __name__ == "__main__":
    main()

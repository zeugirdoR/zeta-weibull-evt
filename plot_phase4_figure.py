#!/usr/bin/env python3
"""
Renders clean publication figure track_b_evt/phase4_murmurations_and_bsd.png directly from
the frozen results_phase4_murmurations_bsd.json and bsd_curve_scanner output (leaving
run_phase4_murmurations_bsd.py byte-for-byte identical to FROZEN_OVERNIGHT_PREREG_MANIFEST.sha256).
"""
import json
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CUR_DIR = os.path.dirname(os.path.abspath(__file__))


def main():
    res = json.load(open(os.path.join(CUR_DIR, "results_phase4_murmurations_bsd.json")))
    part4b = res["part4b_spectrometry_vs_ml"]
    wa97 = res["part4c_weight_alignment"]["p<=97(U=4.6)"]
    wa199 = res["part4c_weight_alignment"]["p<=199(U=5.3)"]
    primes = res["part4c_murmuration_waves"]["primes"]

    # Re-read full 771 certified curves from deterministic scanner to plot all 4 ranks r=0,1,2,3 in Panel C
    proc = subprocess.run([os.path.join(CUR_DIR, "bsd_curve_scanner")], text=True, capture_output=True, check=True)
    curves = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    ranks = np.array([c["rank"] for c in curves], dtype=int)
    ap_mat = np.array([c["ap"] for c in curves], dtype=np.float64)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=210)

    # Panel A: Zoomed Rank MAE across Prime Budgets (showing the exact U=5.3 TOI crossover)
    horizons = [(3.20, 23), (4.00, 53), (4.60, 97), (5.30, 199)]
    lbls = [f"p<={P}(U={U:.1f})" for U, P in horizons]
    xs = np.arange(len(lbls))

    ax1.plot(xs, [part4b[k]["Fejer_Explicit_0P"]["mae"] for k in lbls], "s--", color="#d62728", lw=2.0, ms=6.0, label="Fejer Explicit 0P ($O(\\gamma^{-2})$)")
    ax1.plot(xs, [part4b[k]["Murmuration_MLP_Neural"]["mae"] for k in lbls], "D-.", color="#9467bd", lw=2.0, ms=6.0, label="Trained Murmuration 2-Layer MLP")
    ax1.plot(xs, [part4b[k]["Murmuration_Ridge_ML"]["mae"] for k in lbls], "v--", color="#2ca02c", lw=2.0, ms=6.0, label="Trained Murmuration Ridge ML")
    ax1.plot(xs, [part4b[k]["TOI_SelfDual_0P"]["mae"] for k in lbls], "o-", color="#1f77b4", lw=2.5, ms=7.2, label="Zero-Training Self-Dual TOI ($\\nu=1/2$)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"$p \\leq {P}$\n({len([q for q in primes if q<=P])} primes)" for _, P in horizons], fontsize=8.8)
    ax1.set_ylim(0.04, 0.60)
    ax1.set_ylabel("Held-Out BSD Rank MAE ($r \\in \\{0,1,2,3\\}$)", fontsize=9.8)
    ax1.set_title("(A) BSD Rank Spectrometry Crossover (0.081 MAE at $p\\leq 199$)", fontsize=9.9)
    ax1.text(0.03, 0.93, "Note: Truncated Gaussian 0P off-scale (MAE 2.06-8.53)", transform=ax1.transAxes, fontsize=7.5, color="#555555")
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right", bbox_to_anchor=(0.99, 0.89))

    # Panel B: Learned ML Weights vs. Zero-Parameter TOI-Weil Kernel at p <= 199 (r = 0.937)
    ps199 = wa199["primes"]
    ax2.plot(ps199, wa199["theo_w_TOI"], "o-", color="#1f77b4", lw=2.2, ms=4.2, label="Analytical TOI-Weil Kernel $w_p^{\\mathrm{TOI}}$ (0 Params)")
    ax2.plot(ps199, wa199["learned_w_Ridge"], "s--", color="#2ca02c", lw=1.7, ms=3.8, alpha=0.9, label=f"Supervised ML Learned Weights ($r = {wa199['pearson_r']:.3f}$)")
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax2.set_xlabel("Prime $p \\leq 199$ (Feature $a_p / \\sqrt{p}$)", fontsize=9.8)
    ax2.set_ylabel("Linear Rank Weight on $a_p / \\sqrt{p}$", fontsize=9.8)
    ax2.set_title(f"(B) ML Rediscovers the TOI-Weil Kernel ($r={wa199['pearson_r']:.3f}$)", fontsize=10.1)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.0, loc="lower right")

    # Panel C: Rank-Ordered Murmurations E[a_p / sqrt(p) | rank = r] across all 4 BSD Ranks r = 0, 1, 2, 3
    colors_r = {0: "#1f77b4", 1: "#ff7f0e", 2: "#2ca02c", 3: "#d62728"}
    p_arr = np.array(primes, dtype=np.float64)
    kern5 = np.ones(5) / 5.0
    for r_val in [0, 1, 2, 3]:
        m_r = ranks == r_val
        norm_mean = np.mean(ap_mat[m_r] / np.sqrt(p_arr)[None, :], axis=0)
        sm = np.convolve(norm_mean, kern5, mode="same")
        ax3.plot(primes, sm, "-", color=colors_r[r_val], lw=2.1, label=f"BSD Rank $r={r_val}$ ($n={int(np.sum(m_r))}$)")
    ax3.axhline(0.0, color="black", lw=0.85)
    ax3.set_xlabel("Prime $p \\leq 293$ (771 Semistable Isogeny Classes)", fontsize=9.6)
    ax3.set_ylabel("Smoothed Normalized Trace $\\mathbb{E}[a_p / \\sqrt{p} \\mid r]$", fontsize=9.5)
    ax3.set_title("(C) Monotone BSD Rank Ordering ($r = 0, 1, 2, 3$)", fontsize=10.1)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=8.0, loc="lower right")

    plt.tight_layout()
    out_p = os.path.join(CUR_DIR, "phase4_murmurations_and_bsd.png")
    plt.savefig(out_p, dpi=210)
    print("Saved improved figure:", out_p)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 4: White-Box Unmasking of Elliptic-Curve Murmurations, Single-Curve BSD Rank Spectrometry (r in {0,1,2,3}),
and Mestre-TOI Minimum-Conductor Bounds.
Strictly implements PREREGISTRATION_PHASE4_MURMURATIONS_BSD.md with frozen seed = 20261201.
"""
import json
import math
import os
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.special as sp
import torch
import torch.nn as nn

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
SCANNER_BIN = os.path.join(CUR_DIR, "bsd_curve_scanner")


def primes_up_to(n):
    out = []
    for p in range(2, n + 1):
        if all(p % d != 0 for d in range(2, int(math.isqrt(p)) + 1)):
            out.append(p)
    return out


PRIMES_300 = primes_up_to(300)


# ---------------------------------------------------------------------------
# General TOI-Weil Kernel Family G_nu = w_nu * w_nu on [-U, U]
# ---------------------------------------------------------------------------
def build_weil_kernels(U, nu=0.5):
    """
    Returns normalized G(u) (with G(0) = 1) and Fourier transform Ghat(gamma)
    for:
      - TOI Droplet (nu > 0): w_nu(u) = [1 - (2u/U)^2]_+^{1/nu} on [-U/2, U/2]
      - Fejer (nu = inf): G_fej(u) = [1 - |u|/U]_+
      - Truncated Gaussian: G_gauss(u) = exp(-(u / (0.48 U))^2) on [-U, U]
    """
    a = 0.5 * U
    gl_x, gl_w = np.polynomial.legendre.leggauss(128)
    alpha = 1.0 / float(nu)

    def G_toi_raw(u):
        u = abs(float(u))
        if u >= U:
            return 0.0
        lo, hi = -a + u, a
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        pts = mid + half * gl_x
        vals = ((1.0 - (pts / a) ** 2) ** alpha) * ((1.0 - ((pts - u) / a) ** 2) ** alpha)
        return float(half * np.sum(gl_w * vals))

    G0 = G_toi_raw(0.0)

    def G_toi(u):
        return G_toi_raw(u) / G0

    # Exact Bessel Fourier transform of w_nu:
    # int_{-a}^a (1 - (x/a)^2)^alpha e^{i gamma x} dx = sqrt(pi) a Gamma(alpha + 1) (2 / (a gamma))^{alpha + 1/2} J_{alpha + 1/2}(a gamma)
    pref = math.sqrt(math.pi) * a * math.gamma(alpha + 1.0)
    order = alpha + 0.5

    def Ghat_toi(gam):
        gam = np.asarray(gam, dtype=np.float64)
        x = np.abs(a * gam)
        w_hat = np.empty_like(x)
        sm = x < 1e-5
        w_hat[sm] = a * math.sqrt(math.pi) * math.gamma(alpha + 1.0) / math.gamma(alpha + 1.5) * (1.0 - (x[sm] ** 2) / (4.0 * (alpha + 1.5)))
        xl = x[~sm]
        w_hat[~sm] = pref * ((2.0 / xl) ** order) * sp.jv(order, xl)
        return (w_hat * w_hat) / G0

    def G_fej(u):
        u = abs(float(u))
        return max(0.0, 1.0 - u / U)

    def Ghat_fej(gam):
        gam = np.asarray(gam, dtype=np.float64)
        x = 0.5 * U * gam
        out = np.empty_like(x)
        sm = np.abs(x) < 1e-5
        out[sm] = U * (1.0 - (x[sm] ** 2) / 3.0)
        xl = x[~sm]
        out[~sm] = U * ((np.sin(xl) / xl) ** 2)
        return out

    # Gaussian truncated smoothly inside [-U, U] via self-convolution of truncated Gaussian on [-a, a]
    sig_w = 0.34 * a

    def G_gauss_raw(u):
        u = abs(float(u))
        if u >= U:
            return 0.0
        lo, hi = -a + u, a
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        pts = mid + half * gl_x
        vals = np.exp(-0.5 * (pts / sig_w) ** 2) * np.exp(-0.5 * ((pts - u) / sig_w) ** 2)
        return float(half * np.sum(gl_w * vals))

    Gg0 = G_gauss_raw(0.0)

    def G_gauss(u):
        return G_gauss_raw(u) / Gg0

    # Fourier transform of w_gauss(x) = exp(-x^2/(2 sig_w^2)) 1_{|x|<=a} via Legendre quadrature
    pts_a = a * gl_x
    w_pts = a * gl_w * np.exp(-0.5 * (pts_a / sig_w) ** 2)

    def Ghat_gauss(gam):
        gam = np.asarray(gam, dtype=np.float64)
        # cos(gam[:, None] * pts_a[None, :])
        cos_mat = np.cos(np.outer(gam, pts_a))
        wh = cos_mat @ w_pts
        return (wh * wh) / Gg0

    return (G_toi, Ghat_toi), (G_fej, Ghat_fej), (G_gauss, Ghat_gauss)


# ---------------------------------------------------------------------------
# Part 4A: Conditional Mestre-TOI Minimum-Conductor Bounds N_min(r)
# ---------------------------------------------------------------------------
def run_mestre_conductor_bounds():
    ts = np.linspace(-160.0, 160.0, 10001)
    dt = ts[1] - ts[0]
    re_dig = np.real(sp.digamma(1.0 + 1j * ts))

    def min_lnN_for_kernel(U, G_fn, Ghat_fn, r_target):
        Ghat0 = float(Ghat_fn(np.array([0.0]))[0])
        I_inf = (1.0 / math.pi) * float(np.sum(re_dig * Ghat_fn(ts)) * dt)
        primes = primes_up_to(int(math.exp(U)) + 2)
        # Worst-case prime-power sum minimizing ln N while keeping W(E; 0) >= r * Ghat(0):
        # W(E; 0) = ln N - 2 ln(2*pi) + I_inf - 2 sum_p sum_{k>=1} (ln p / p^{k/2}) lambda_E(p^k) G(k ln p) >= r * Ghat(0)
        # => ln N >= r * Ghat(0) + 2 ln(2*pi) - I_inf + 2 * sum_p min_{a_p in Z, |a_p|<=2sqrt(p)} [ sum_{k>=1} (ln p / p^{k/2}) lambda_{a_p}(p^k) G(k ln p) ]
        min_prime_contrib = 0.0
        for p in primes:
            lnp = math.log(p)
            if lnp >= U:
                continue
            H = int(math.floor(2.0 * math.sqrt(p)))
            best_p = 1e9
            # Check good reduction integer traces a_p in [-H, H] AND multiplicative traces a_p in {-1, +1}
            for ap in range(-H, H + 1):
                alp = math.acos(max(-1.0, min(1.0, ap / (2.0 * math.sqrt(p)))))
                s_good = 0.0
                k = 1
                while k * lnp < U:
                    u = k * lnp
                    s_good += (lnp / (p ** (0.5 * k))) * (2.0 * math.cos(k * alp)) * G_fn(u)
                    k += 1
                if s_good < best_p:
                    best_p = s_good
            for ap_bad in (-1, 1):
                s_bad = 0.0
                k = 1
                while k * lnp < U:
                    u = k * lnp
                    s_bad += (lnp / (p ** (0.5 * k))) * ((ap_bad ** k) * (p ** (-0.5 * k))) * G_fn(u)
                    k += 1
                if s_bad < best_p:
                    best_p = s_bad
            min_prime_contrib += best_p
        return r_target * Ghat0 + 2.0 * math.log(2.0 * math.pi) - I_inf + 2.0 * min_prime_contrib

    true_min = {0: 11, 1: 37, 2: 389, 3: 5077, 4: 234446}
    U_grid = np.linspace(1.2, 4.8, 37)
    nu_grid = [0.25, 0.5, 1.0, 2.0]

    bounds = {}
    for r in [0, 1, 2, 3, 4]:
        best_fej = -1e9
        best_sd = -1e9
        best_free = -1e9
        best_nu = 0.5
        best_U_sd = 2.0
        for U in U_grid:
            (G_sd, Gh_sd), (G_f, Gh_f), _ = build_weil_kernels(U, nu=0.5)
            lf = min_lnN_for_kernel(U, G_f, Gh_f, r)
            ls = min_lnN_for_kernel(U, G_sd, Gh_sd, r)
            if lf > best_fej:
                best_fej = lf
            if ls > best_sd:
                best_sd = ls
                best_U_sd = float(U)
            for nu in nu_grid:
                (G_n, Gh_n), _, _ = build_weil_kernels(U, nu=nu)
                ln_val = min_lnN_for_kernel(U, G_n, Gh_n, r)
                if ln_val > best_free:
                    best_free = ln_val
                    best_nu = nu
        bounds[str(r)] = {
            "true_minimal_conductor": true_min[r],
            "Fejer_N_min_bound": round(math.exp(best_fej), 2),
            "TOI_SelfDual_N_min_bound": round(math.exp(best_sd), 2),
            "TOI_FreeNu_N_min_bound": round(math.exp(best_free), 2),
            "optimal_U_selfdual": round(best_U_sd, 2),
            "optimal_nu": best_nu,
            "TOI_vs_Fejer_ratio": round(math.exp(best_sd - best_fej), 3),
        }
    return bounds


# ---------------------------------------------------------------------------
# Part 4B & 4C: Single-Curve BSD Spectrometry vs. Black-Box Murmuration ML
# ---------------------------------------------------------------------------
def evaluate_explicit_spectrometer(curves, U, G_fn, Ghat_fn, ts, dt, re_dig):
    Ghat0 = float(Ghat_fn(np.array([0.0]))[0])
    I_inf = (1.0 / math.pi) * float(np.sum(re_dig * Ghat_fn(ts)) * dt)
    active_p = [(idx, p, math.log(p)) for idx, p in enumerate(PRIMES_300) if math.log(p) < U]

    preds = np.zeros(len(curves), dtype=np.float64)
    for c_idx, c in enumerate(curves):
        N_c = c["N"]
        ap_arr = c["ap"]
        lnQ2 = math.log(float(N_c) / (4.0 * math.pi * math.pi))
        psum = 0.0
        for p_idx, p, lnp in active_p:
            ap = ap_arr[p_idx]
            k = 1
            while k * lnp < U:
                u = k * lnp
                pk = p ** k
                if N_c % p == 0:
                    coef = (ap ** k) * (p ** (-0.5 * k))
                else:
                    alp = math.acos(max(-1.0, min(1.0, ap / (2.0 * math.sqrt(p)))))
                    coef = 2.0 * math.cos(k * alp)
                psum += (lnp / math.sqrt(pk)) * coef * G_fn(u)
                k += 1
        preds[c_idx] = (lnQ2 + I_inf - 2.0 * psum) / Ghat0
    return preds


def score_rank_predictions(r_hat, r_true, eps_arr):
    mae = float(np.mean(np.abs(r_hat - r_true)))
    rmse = float(np.sqrt(np.mean((r_hat - r_true) ** 2)))
    # Parity-blind nearest integer in {0, 1, 2, 3, 4}
    pred_blind = np.clip(np.rint(r_hat), 0, 4).astype(int)
    acc_blind = float(np.mean(pred_blind == r_true) * 100.0)
    # Parity-aware nearest integer matching root number parity par in {0, 1}
    par = ((1 - eps_arr) // 2).astype(int)
    pred_par = np.clip(2 * np.rint((r_hat - par) / 2.0) + par, 0, 4).astype(int)
    acc_par = float(np.mean(pred_par == r_true) * 100.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "acc_blind_pct": round(acc_blind, 2),
        "acc_parity_pct": round(acc_par, 2),
    }


def train_and_eval_murmuration_ml(X_tr, y_tr, X_te, seed=20261201):
    # 1. Ridge Regression (cross-validated over alpha in logspace(-2, 3, 16) on training split only)
    rng = np.random.default_rng(seed)
    n_tr, d_feat = X_tr.shape
    perm = rng.permutation(n_tr)
    val_sz = max(30, n_tr // 5)
    va_idx, sub_idx = perm[:val_sz], perm[val_sz:]

    mu_x = np.mean(X_tr, axis=0, keepdims=True)
    sd_x = np.maximum(np.std(X_tr, axis=0, keepdims=True), 1e-8)

    best_alpha = 1.0
    best_val_mse = 1e18
    Xb_sub = np.hstack([np.ones((len(sub_idx), 1)), X_tr[sub_idx]])
    Xb_va = np.hstack([np.ones((len(va_idx), 1)), X_tr[va_idx]])
    eye_d = np.eye(d_feat + 1)
    eye_d[0, 0] = 0.0  # do not penalize intercept

    for alpha in np.logspace(-2.0, 2.5, 19):
        w = np.linalg.solve(Xb_sub.T @ Xb_sub + alpha * eye_d, Xb_sub.T @ y_tr[sub_idx])
        mse = float(np.mean((Xb_va @ w - y_tr[va_idx]) ** 2))
        if mse < best_val_mse:
            best_val_mse = mse
            best_alpha = float(alpha)

    Xb_tr = np.hstack([np.ones((n_tr, 1)), X_tr])
    Xb_te = np.hstack([np.ones((len(X_te), 1)), X_te])
    w_ridge = np.linalg.solve(Xb_tr.T @ Xb_tr + best_alpha * eye_d, Xb_tr.T @ y_tr)
    pred_ridge = Xb_te @ w_ridge

    # 2. 2-Layer PyTorch Murmuration Neural Network (MLP with GELU + weight decay + cosine schedule)
    torch.manual_seed(seed)
    Xtr_n = torch.tensor((X_tr - mu_x) / sd_x, dtype=torch.float32)
    ytr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)
    Xte_n = torch.tensor((X_te - mu_x) / sd_x, dtype=torch.float32)

    mlp = nn.Sequential(
        nn.Linear(d_feat, 64),
        nn.GELU(),
        nn.Linear(64, 32),
        nn.GELU(),
        nn.Linear(32, 1),
    )
    opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=350)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    mlp.train()
    for _ep in range(350):
        opt.zero_grad()
        out = mlp(Xtr_n)
        loss = loss_fn(out, ytr_t)
        loss.backward()
        opt.step()
        sched.step()

    mlp.eval()
    with torch.no_grad():
        pred_mlp = mlp(Xte_n).squeeze(1).numpy().astype(np.float64)

    return pred_ridge, pred_mlp, w_ridge, best_alpha


def main():
    t0 = time.time()
    if not os.path.isfile(SCANNER_BIN):
        subprocess.run(
            ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++17",
             os.path.join(CUR_DIR, "bsd_curve_scanner.cpp"), "-o", SCANNER_BIN],
            check=True,
        )

    print("=== Generating & Certifying Semistable Elliptic Curve Isogeny Classes (r in {0,1,2,3}) ===", flush=True)
    proc = subprocess.run([SCANNER_BIN], text=True, capture_output=True, check=True)
    print(proc.stderr.strip(), flush=True)
    curves = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    n_total = len(curves)
    ranks_all = np.array([c["rank"] for c in curves], dtype=int)
    eps_all = np.array([c["eps"] for c in curves], dtype=int)
    N_all = np.array([c["N"] for c in curves], dtype=np.float64)
    ap_mat = np.array([c["ap"] for c in curves], dtype=np.float64)  # (n_total, 62)

    # Stratified 50/50 train/test split with frozen seed = 20261201
    rng = np.random.default_rng(20261201)
    tr_idx, te_idx = [], []
    for r_val in [0, 1, 2, 3]:
        idxs = np.where(ranks_all == r_val)[0]
        perm = rng.permutation(idxs)
        half = len(perm) // 2
        tr_idx.extend(perm[:half].tolist())
        te_idx.extend(perm[half:].tolist())
    tr_idx = np.array(sorted(tr_idx), dtype=int)
    te_idx = np.array(sorted(te_idx), dtype=int)
    curves_te = [curves[i] for i in te_idx]
    r_tr, r_te = ranks_all[tr_idx], ranks_all[te_idx]
    eps_te = eps_all[te_idx]

    # Part 4A: Mestre-TOI Conductor Bounds
    print("\n=== Part 4A: Conditional Mestre-TOI Minimum-Conductor Bounds N_min(r) ===", flush=True)
    mestre_bounds = run_mestre_conductor_bounds()
    for r_str, mb in mestre_bounds.items():
        print(
            f"  Rank {r_str} (True min={mb['true_minimal_conductor']:>6d}): "
            f"Fejer >= {mb['Fejer_N_min_bound']:>8.2f} | "
            f"TOI(nu=1/2) >= {mb['TOI_SelfDual_N_min_bound']:>8.2f} | "
            f"TOI(free nu) >= {mb['TOI_FreeNu_N_min_bound']:>8.2f} ({mb['TOI_vs_Fejer_ratio']:.2f}x Fejer)",
            flush=True,
        )

    # Part 4B: Held-out BSD Spectrometry vs. Classical & Black-Box Murmuration ML
    print(f"\n=== Part 4B: Held-Out BSD Rank Spectrometry ({len(te_idx)} Test Curves Across Ranks 0..3) ===", flush=True)
    print(f"{'Budget':>12} | {'Method':>22} | {'MAE':>7} | {'BlindAcc%':>9} | {'ParityAcc%':>10}", flush=True)
    print("-" * 72, flush=True)

    ts = np.linspace(-160.0, 160.0, 10001)
    dt = ts[1] - ts[0]
    re_dig = np.real(sp.digamma(1.0 + 1j * ts))

    horizons = [
        (3.20, 23),
        (4.00, 53),
        (4.60, 97),
        (5.30, 199),
    ]
    part4b = {}
    weight_alignment = {}

    for U, Pmax in horizons:
        lbl = f"p<={Pmax}(U={U:.1f})"
        (G_sd, Gh_sd), (G_fej, Gh_fej), (G_gs, Gh_gs) = build_weil_kernels(U, nu=0.5)

        pr_fej = evaluate_explicit_spectrometer(curves_te, U, G_fej, Gh_fej, ts, dt, re_dig)
        pr_gs = evaluate_explicit_spectrometer(curves_te, U, G_gs, Gh_gs, ts, dt, re_dig)
        pr_toi = evaluate_explicit_spectrometer(curves_te, U, G_sd, Gh_sd, ts, dt, re_dig)

        # Build feature matrix [ln N_E, a_2/sqrt(2), ..., a_{Pmax}/sqrt(Pmax)] for supervised ML models
        p_mask = [i for i, p in enumerate(PRIMES_300) if p <= Pmax]
        p_vals = np.array([PRIMES_300[i] for i in p_mask], dtype=np.float64)
        norm_ap = ap_mat[:, p_mask] / np.sqrt(p_vals)[None, :]
        X_all = np.hstack([np.log(N_all)[:, None], norm_ap])

        pr_ridge, pr_mlp, w_ridge, best_al = train_and_eval_murmuration_ml(
            X_all[tr_idx], r_tr.astype(np.float64), X_all[te_idx], seed=20261201 + Pmax
        )

        # Theoretical TOI weight on a_p / sqrt(p): w_p^{TOI} = -2 ln(p) G_{1/2}(ln p) / Ghat_{1/2}(0)
        Ghat0_sd = float(Gh_sd(np.array([0.0]))[0])
        theo_wp = np.array([-2.0 * math.log(p) * G_sd(math.log(p)) / Ghat0_sd for p in p_vals], dtype=np.float64)
        emp_wp = w_ridge[2:]  # index 0 is intercept, index 1 is ln N_E, 2: are primes p <= Pmax
        corr_r = float(np.corrcoef(theo_wp, emp_wp)[0, 1])

        weight_alignment[lbl] = {
            "primes": [int(p) for p in p_vals],
            "theo_w_TOI": [round(float(x), 5) for x in theo_wp],
            "learned_w_Ridge": [round(float(x), 5) for x in emp_wp],
            "theo_lnN_weight": round(1.0 / Ghat0_sd, 5),
            "learned_lnN_weight": round(float(w_ridge[1]), 5),
            "pearson_r": round(corr_r, 4),
            "ridge_alpha": round(best_al, 4),
        }

        cell_scores = {
            "Fejer_Explicit_0P": score_rank_predictions(pr_fej, r_te, eps_te),
            "Gaussian_Explicit_0P": score_rank_predictions(pr_gs, r_te, eps_te),
            "TOI_SelfDual_0P": score_rank_predictions(pr_toi, r_te, eps_te),
            "Murmuration_Ridge_ML": score_rank_predictions(pr_ridge, r_te, eps_te),
            "Murmuration_MLP_Neural": score_rank_predictions(pr_mlp, r_te, eps_te),
        }
        part4b[lbl] = cell_scores
        for mname, sc in cell_scores.items():
            print(f"{lbl:>12} | {mname:>22} | {sc['mae']:>7.4f} | {sc['acc_blind_pct']:>8.2f}% | {sc['acc_parity_pct']:>9.2f}%", flush=True)
        print(f"   -> Learned ML vs. Zero-Training TOI-Weil Weight Correlation: r = {corr_r:.4f} (lnN weight {w_ridge[1]:.3f} vs theo {1.0/Ghat0_sd:.3f})", flush=True)

    # Part 4C: Murmuration Waves E[a_p / sqrt(p) | rank = r] in high-conductor window N in [2000, 60000]
    win_mask = N_all >= 1500.0
    murmuration_waves = {"primes": PRIMES_300}
    for r_val in [0, 1, 2, 3]:
        m_r = win_mask & (ranks_all == r_val)
        if np.sum(m_r) >= 5:
            mean_ap = np.mean(ap_mat[m_r], axis=0)
            murmuration_waves[f"rank_{r_val}_count"] = int(np.sum(m_r))
            murmuration_waves[f"rank_{r_val}_mean_ap"] = [round(float(x), 4) for x in mean_ap]

    # Save full JSON results
    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "dataset_summary": {
            "total_isogeny_classes": n_total,
            "train_count": int(len(tr_idx)),
            "test_count": int(len(te_idx)),
            "counts_by_rank": {str(r): int(np.sum(ranks_all == r)) for r in [0, 1, 2, 3]},
            "max_fe_x_invariance_err": float(max(c["fe_err"] for c in curves)),
        },
        "part4a_mestre_conductor_bounds": mestre_bounds,
        "part4b_spectrometry_vs_ml": part4b,
        "part4c_weight_alignment": weight_alignment,
        "part4c_murmuration_waves": murmuration_waves,
    }
    json_path = os.path.join(CUR_DIR, "results_phase4_murmurations_bsd.json")
    with open(json_path, "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved:", json_path, flush=True)

    # Generate 3-panel publication figure (zero exclamation marks)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=210)

    # Panel A: Held-Out Rank MAE across Prime Budgets P_max in {23, 53, 97, 199}
    lbls = [f"p<={P}(U={U:.1f})" for U, P in horizons]
    xs = np.arange(len(lbls))
    ax1.plot(xs, [part4b[k]["Fejer_Explicit_0P"]["mae"] for k in lbls], "s--", color="#d62728", lw=1.9, ms=6.0, label="Fejer Explicit 0P ($O(\\gamma^{-2})$)")
    ax1.plot(xs, [part4b[k]["Gaussian_Explicit_0P"]["mae"] for k in lbls], "^:", color="#ff7f0e", lw=1.8, ms=6.0, label="Truncated Gaussian 0P")
    ax1.plot(xs, [part4b[k]["Murmuration_MLP_Neural"]["mae"] for k in lbls], "D-.", color="#9467bd", lw=2.0, ms=6.0, label="Trained Murmuration 2-Layer MLP")
    ax1.plot(xs, [part4b[k]["Murmuration_Ridge_ML"]["mae"] for k in lbls], "v--", color="#2ca02c", lw=1.9, ms=6.0, label="Trained Murmuration Ridge ML")
    ax1.plot(xs, [part4b[k]["TOI_SelfDual_0P"]["mae"] for k in lbls], "o-", color="#1f77b4", lw=2.5, ms=7.2, label="Zero-Training Self-Dual TOI ($\\nu=1/2$)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"$p \\leq {P}$\n({len([q for q in PRIMES_300 if q<=P])} primes)" for _, P in horizons], fontsize=8.8)
    ax1.set_ylabel("Held-Out BSD Rank MAE ($r \\in \\{0,1,2,3\\}$)", fontsize=9.8)
    ax1.set_title("(A) Single-Curve BSD Rank Spectrometry vs. ML", fontsize=10.3)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right")

    # Panel B: White-Box Unmasking — Learned ML Weights vs. Zero-Parameter TOI-Weil Kernel at p <= 97
    wa97 = weight_alignment["p<=97(U=4.6)"]
    ps97 = wa97["primes"]
    ax2.plot(ps97, wa97["theo_w_TOI"], "o-", color="#1f77b4", lw=2.3, ms=5.5, label="Analytical TOI-Weil Kernel $w_p^{\\mathrm{TOI}}$ (0 Params)")
    ax2.plot(ps97, wa97["learned_w_Ridge"], "s--", color="#2ca02c", lw=1.8, ms=5.0, alpha=0.9, label=f"Supervised ML Learned Weights ($r = {wa97['pearson_r']:.3f}$)")
    ax2.axhline(0.0, color="black", lw=0.8, alpha=0.6)
    ax2.set_xlabel("Prime $p \\leq 97$ (Feature $a_p / \\sqrt{p}$)", fontsize=9.8)
    ax2.set_ylabel("Linear Rank Weight on $a_p / \\sqrt{p}$", fontsize=9.8)
    ax2.set_title(f"(B) ML Rediscovers the TOI-Weil Kernel ($r={wa97['pearson_r']:.3f}$)", fontsize=10.3)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.0, loc="lower right")

    # Panel C: Smoothed Murmuration Waves E[a_p | rank = r] across primes p <= 293
    colors_r = {0: "#1f77b4", 1: "#d62728", 2: "#2ca02c", 3: "#9467bd"}
    for r_val in [0, 1, 2, 3]:
        key = f"rank_{r_val}_mean_ap"
        if key in murmuration_waves:
            arr = np.array(murmuration_waves[key])
            # 5-prime moving window for visual clarity alongside raw markers at small primes
            kern5 = np.ones(5) / 5.0
            sm_arr = np.convolve(arr, kern5, mode="same")
            cnt_r = murmuration_waves[f"rank_{r_val}_count"]
            ax3.plot(PRIMES_300, sm_arr, "-", color=colors_r[r_val], lw=2.0, label=f"BSD Rank $r={r_val}$ ($n={cnt_r}$)")
    ax3.axhline(0.0, color="black", lw=0.85)
    ax3.set_xlabel("Prime $p \\leq 293$ ($N_E \\in [1500, 75000]$)", fontsize=9.8)
    ax3.set_ylabel("Window-Averaged Frobenius Trace $\\mathbb{E}[a_p \\mid r]$", fontsize=9.6)
    ax3.set_title("(C) Rank-Ordered Elliptic-Curve Murmurations", fontsize=10.3)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=8.2, loc="lower right")

    plt.tight_layout()
    fig_path = os.path.join(CUR_DIR, "phase4_murmurations_and_bsd.png")
    plt.savefig(fig_path, dpi=210)
    print("Saved figure:", fig_path, flush=True)


if __name__ == "__main__":
    main()

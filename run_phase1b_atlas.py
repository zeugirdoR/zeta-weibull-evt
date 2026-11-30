#!/usr/bin/env python3
"""
Phase 1B: Universal Finite-N_eff Weibull-Wall Atlas Across Haar U(N) (N<=64),
Classical GL(1) zeta(1/2+it) (T<=10^11), and Open-GRH GL(2) Automorphic L-Functions (Delta, 11a1, 37a1).
Strictly implements PREREGISTRATION_PHASE1B_EVT.md, including:
  - Ferro-Segers declustered GPD across q in {0.93, 0.95, 0.97} + undeclustered ablation + block GEV
  - Blind RMT -> Number-Theory zero-parameter crossover prediction xi_RMT(N_eff) = -alpha / (ln N_eff + beta)
  - Out-of-sample KS test against BOTH Standard Gumbel AND Exact Asymptotic FHK Bessel-K0/K1 Law!
"""
import json
import math
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_phase1b")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special, stats

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LFUNC_BIN = os.path.join(BASE_DIR, "fast_lfunc_evt")


# ---------------------------------------------------------------------------
# 1. Exact Fyodorov-Hiary-Keating (2012) Asymptotic Shifted-Gumbel Law
#    CDF: F_FHK(z) = 2 e^{-z} K_1(2 e^{-z}), PDF: f_FHK(z) = 4 e^{-2z} K_0(2 e^{-z})
# ---------------------------------------------------------------------------
def fhk_cdf(x, loc, scale):
    z = (x - loc) / scale
    # Clip z to prevent overflow/underflow: as z -> -inf, F -> 0; as z -> +inf, F -> 1
    z_safe = np.clip(z, -12.0, 28.0)
    u = 2.0 * np.exp(-z_safe)
    val = u * special.kv(1, u)
    val = np.where(z <= -12.0, 0.0, np.where(z >= 28.0, 1.0, val))
    return np.clip(val, 0.0, 1.0)


def fit_fhk_mle(x_train):
    """Exact Maximum Likelihood Estimate of location & scale for the asymptotic FHK Bessel-K0 density."""
    # Method-of-moments warm start: for Y = -0.5 ln(E1 * E2), E[Y] = gamma_Euler = 0.57721566, Var(Y) = pi^2 / 12!
    std_tr = float(np.std(x_train))
    scale0 = max(1e-4, std_tr / math.sqrt((math.pi ** 2) / 12.0))
    loc0 = float(np.mean(x_train)) - 0.5772156649 * scale0

    def nll(params):
        loc, log_sc = params
        sc = math.exp(log_sc)
        z = (x_train - loc) / sc
        if np.any(z < -13.0):
            # Smooth asymptotic penalty for z -> -inf where K_0(2e^{-z}) ~ sqrt(pi/4) e^{z/2} exp(-2e^{-z})
            z_clip = np.maximum(z, -13.0)
        else:
            z_clip = z
        u = 2.0 * np.exp(-z_clip)
        # Use exponentially scaled k0e(u) = exp(u) * K_0(u) so log K_0(u) = log(k0e(u)) - u never underflows!
        k0e_val = special.k0e(u)
        log_k0 = np.log(np.maximum(k0e_val, 1e-300)) - u
        log_pdf = math.log(4.0) - 2.0 * z_clip + log_k0 - log_sc
        return -float(np.sum(log_pdf))

    res = optimize.minimize(nll, x0=[loc0, math.log(scale0)], method="Nelder-Mead", options={"maxiter": 600})
    return float(res.x[0]), float(math.exp(res.x[1]))


def ks_stat_against_cdf(x_test, cdf_fn):
    xs = np.sort(x_test)
    n = len(xs)
    F = cdf_fn(xs)
    d_plus = np.max(np.arange(1, n + 1) / n - F)
    d_minus = np.max(F - np.arange(0, n) / n)
    return float(max(d_plus, d_minus))


# ---------------------------------------------------------------------------
# 2. Ferro-Segers Extremal Index & Multi-Threshold Declustered GPD + Ablations
# ---------------------------------------------------------------------------
def ferro_segers_decluster(series_1d, quantile=0.95):
    u = float(np.quantile(series_1d, quantile))
    exc = np.flatnonzero(series_1d > u)
    n_exc = len(exc)
    if n_exc < 12:
        return 1.0, u, series_1d[exc] - u, series_1d[exc] - u
    T_i = np.diff(exc)
    if np.max(T_i) <= 2:
        theta = 2.0 * (np.sum(T_i) ** 2) / ((n_exc - 1) * np.sum(T_i ** 2))
    else:
        theta = 2.0 * (np.sum(T_i - 1.0) ** 2) / ((n_exc - 1) * np.sum((T_i - 1.0) * (T_i - 2.0)))
    theta = float(np.clip(theta, 0.01, 1.0))

    run_gap = max(2, int(math.ceil(1.0 / theta)) + 1)
    clusters = []
    cur_max = series_1d[exc[0]]
    for k in range(1, n_exc):
        if exc[k] - exc[k - 1] <= run_gap:
            if series_1d[exc[k]] > cur_max:
                cur_max = series_1d[exc[k]]
        else:
            clusters.append(cur_max)
            cur_max = series_1d[exc[k]]
    clusters.append(cur_max)
    raw_exc = series_1d[exc] - u
    decl_exc = np.array(clusters, dtype=np.float64) - u
    return theta, u, decl_exc, raw_exc


def fit_gpd_ci(exceedances, n_boot=100, seed=17):
    xi_hat, _, scale_hat = stats.genpareto.fit(exceedances, floc=0.0)
    rng = np.random.default_rng(seed)
    n = len(exceedances)
    boots = []
    for _ in range(n_boot):
        sub = exceedances[rng.integers(0, n, size=n)]
        cb, _, _ = stats.genpareto.fit(sub, floc=0.0)
        boots.append(cb)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(xi_hat), float(lo), float(hi), float(scale_hat)


def full_evt_audit(trajs_2d, seed_base=1):
    """Computes undeclustered vs declustered GPD across q in {0.93, 0.95, 0.97}, block GEV, and OOS KS vs Gumbel & FHK."""
    maxima = np.max(trajs_2d, axis=1)
    flat = trajs_2d.ravel()
    # Cap flat length to 600,000 points for fast bootstrap if enormous
    if len(flat) > 600000:
        flat = flat[:600000]

    theta_95, _, decl_95, raw_95 = ferro_segers_decluster(flat, quantile=0.95)
    xi_decl95, lo95, hi95, _ = fit_gpd_ci(decl_95, n_boot=100, seed=seed_base)
    xi_raw95, _, _ = stats.genpareto.fit(raw_95, floc=0.0)

    _, _, decl_93, _ = ferro_segers_decluster(flat, quantile=0.93)
    xi_93, _, _ = stats.genpareto.fit(decl_93, floc=0.0)
    _, _, decl_97, _ = ferro_segers_decluster(flat, quantile=0.97)
    xi_97, _, _ = stats.genpareto.fit(decl_97, floc=0.0)

    # Train/Test 50/50 split on block maxima for strictly out-of-sample KS comparison!
    half = len(maxima) // 2
    tr, te = maxima[:half], maxima[half:]

    loc_g, sc_g = stats.gumbel_r.fit(tr)
    ks_gumbel = float(stats.kstest(te, "gumbel_r", args=(loc_g, sc_g)).statistic)

    loc_fhk, sc_fhk = fit_fhk_mle(tr)
    ks_fhk = ks_stat_against_cdf(te, lambda x: fhk_cdf(x, loc_fhk, sc_fhk))

    c_gev, loc_gev, sc_gev = stats.genextreme.fit(tr)
    xi_gev = -float(c_gev)
    ks_weibull = float(stats.kstest(te, "genextreme", args=(c_gev, loc_gev, sc_gev)).statistic)

    return {
        "n_blocks": int(len(maxima)),
        "obs_max": round(float(np.max(maxima)), 4),
        "mean_max": round(float(np.mean(maxima)), 4),
        "extremal_index_theta": round(theta_95, 4),
        "gpd_xi_decl95": round(xi_decl95, 4),
        "gpd_ci95": [round(lo95, 4), round(hi95, 4)],
        "ablation_xi_raw_undecl": round(float(xi_raw95), 4),
        "ablation_xi_q93": round(float(xi_93), 4),
        "ablation_xi_q97": round(float(xi_97), 4),
        "gev_xi_train": round(xi_gev, 4),
        "ks_oos_gumbel": round(ks_gumbel, 4),
        "ks_oos_fhk_bessel": round(ks_fhk, 4),
        "ks_oos_weibull_gev": round(ks_weibull, 4),
        "impr_vs_gumbel_pct": round((ks_gumbel - ks_weibull) / max(ks_gumbel, 1e-9) * 100.0, 1),
        "impr_vs_fhk_pct": round((ks_fhk - ks_weibull) / max(ks_fhk, 1e-9) * 100.0, 1),
    }


# ---------------------------------------------------------------------------
# 3. Parallel Haar U(N) Worker & C++ L-Function Wrappers
# ---------------------------------------------------------------------------
def sample_haar_un_worker(N):
    n_matrices = 16000 if N <= 24 else 8000
    n_grid = max(128, 4 * N)
    rng = np.random.default_rng(1000 + 37 * N)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)
    batch = 1000 if N <= 24 else 400
    trajs_kept = []
    max_list = []

    for start in range(0, n_matrices, batch):
        b = min(batch, n_matrices - start)
        Z = (rng.standard_normal((b, N, N)) + 1j * rng.standard_normal((b, N, N))) / math.sqrt(2.0)
        Q, R = np.linalg.qr(Z)
        diag = np.diagonal(R, axis1=-2, axis2=-1)
        U = Q * (diag / np.abs(diag))[:, None, :]
        angles = np.angle(np.linalg.eigvals(U))
        diff = angles[:, :, None] - thetas[None, None, :]
        vals = np.sum(np.log(np.maximum(1e-12, 2.0 * np.abs(np.sin(0.5 * diff)))), axis=1)
        max_list.append(np.max(vals, axis=1))
        if sum(x.shape[0] for x in trajs_kept) < 4000:
            trajs_kept.append(vals)

    trajs = np.vstack(trajs_kept)
    all_max = np.concatenate(max_list)
    # Use full all_max for block GEV / OOS KS, and trajs for fine-grid Ferro-Segers GPD!
    res = full_evt_audit(trajs, seed_base=100 + N)
    # Recompute OOS KS on full n_matrices block maxima for even higher statistical power!
    half = len(all_max) // 2
    tr, te = all_max[:half], all_max[half:]
    loc_g, sc_g = stats.gumbel_r.fit(tr)
    ks_g = float(stats.kstest(te, "gumbel_r", args=(loc_g, sc_g)).statistic)
    loc_f, sc_f = fit_fhk_mle(tr)
    ks_f = ks_stat_against_cdf(te, lambda x: fhk_cdf(x, loc_f, sc_f))
    c_gev, loc_gev, sc_gev = stats.genextreme.fit(tr)
    ks_w = float(stats.kstest(te, "genextreme", args=(c_gev, loc_gev, sc_gev)).statistic)

    res["n_blocks"] = int(len(all_max))
    res["wall_N_ln2"] = round(float(N * math.log(2.0)), 3)
    res["obs_max"] = round(float(np.max(all_max)), 4)
    res["gev_xi_train"] = round(-float(c_gev), 4)
    res["ks_oos_gumbel"] = round(ks_g, 4)
    res["ks_oos_fhk_bessel"] = round(ks_f, 4)
    res["ks_oos_weibull_gev"] = round(ks_w, 4)
    res["impr_vs_gumbel_pct"] = round((ks_g - ks_w) / ks_g * 100.0, 1)
    res["impr_vs_fhk_pct"] = round((ks_f - ks_w) / ks_f * 100.0, 1)
    return N, res


def run_cpp_lfunc(args_list, n_blocks, pts=64):
    proc = subprocess.run([LFUNC_BIN] + [str(a) for a in args_list], capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype="<f8").reshape((n_blocks, pts))


def main():
    t0 = time.time()
    report = {"haar_un": {}, "rmt_crossover_fit": {}, "zeta_gl1": {}, "automorphic_gl2": {}}

    # -----------------------------------------------------------------------
    # Part 1: Haar U(N) Reference Atlas (N = 2 .. 64)
    # -----------------------------------------------------------------------
    N_list = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    print("=== Part 1: Haar U(N) Characteristic Polynomial Atlas (N = 2 .. 64) ===", flush=True)
    print(f"{'N':>4} | {'Wall':>6} | {'ObsMax':>6} | {'theta':>6} | {'GPD xi [95% CI]':>24} | {'KS(Gumb)':>8} | {'KS(FHK)':>8} | {'KS(Weib)':>8}", flush=True)
    print("-" * 88, flush=True)

    with ProcessPoolExecutor(max_workers=min(11, os.cpu_count() or 8)) as pool:
        un_results = dict(pool.map(sample_haar_un_worker, N_list))

    for N in N_list:
        r = un_results[N]
        report["haar_un"][str(N)] = r
        lo, hi = r["gpd_ci95"]
        print(
            f"{N:>4} | {r['wall_N_ln2']:>6.2f} | {r['obs_max']:>6.2f} | {r['extremal_index_theta']:>6.3f} | "
            f"{r['gpd_xi_decl95']:>+6.3f} [{lo:>+6.3f},{hi:>+6.3f}] | "
            f"{r['ks_oos_gumbel']:>8.4f} | {r['ks_oos_fhk_bessel']:>8.4f} | {r['ks_oos_weibull_gev']:>8.4f}",
            flush=True,
        )

    # Fit Blind RMT Crossover Laws SOLELY on Haar U(N) (Zero Number-Theory Data Used!)
    N_arr = np.array(N_list, dtype=np.float64)
    xi_arr = np.array([un_results[N]["gpd_xi_decl95"] for N in N_list], dtype=np.float64)

    popt_log, _ = optimize.curve_fit(lambda n, a, b: -a / (np.log(n) + b), N_arr, xi_arr, p0=[0.45, 0.9], bounds=([0.01, 0.01], [5.0, 10.0]))
    alpha_rmt, beta_rmt = float(popt_log[0]), float(popt_log[1])
    pred_log_un = -alpha_rmt / (np.log(N_arr) + beta_rmt)
    rmse_log = float(np.sqrt(np.mean((xi_arr - pred_log_un) ** 2)))

    popt_pow, _ = optimize.curve_fit(lambda n, c, g: -c * (n ** (-g)), N_arr, xi_arr, p0=[0.45, 0.35], bounds=([0.01, 0.01], [5.0, 2.0]))
    c_pow, gamma_pow = float(popt_pow[0]), float(popt_pow[1])
    pred_pow_un = -c_pow * (N_arr ** (-gamma_pow))
    rmse_pow = float(np.sqrt(np.mean((xi_arr - pred_pow_un) ** 2)))

    report["rmt_crossover_fit"] = {
        "log_cascade_law": {"formula": "-alpha / (ln N + beta)", "alpha": round(alpha_rmt, 4), "beta": round(beta_rmt, 4), "rmse_on_UN": round(rmse_log, 5)},
        "power_law": {"formula": "-c * N^(-gamma)", "c": round(c_pow, 4), "gamma": round(gamma_pow, 4), "rmse_on_UN": round(rmse_pow, 5)},
    }
    print(f"\n[Blind RMT Fit on U(N)] Log-Cascade: xi(N) = -{alpha_rmt:.4f} / (ln N + {beta_rmt:.4f}) (RMSE={rmse_log:.4f}) | Power-Law: -{c_pow:.4f}*N^(-{gamma_pow:.4f}) (RMSE={rmse_pow:.4f})\n", flush=True)

    def blind_xi_pred(N_eff_val):
        return float(-alpha_rmt / (math.log(N_eff_val) + beta_rmt))

    # -----------------------------------------------------------------------
    # Part 2: Classical GL(1) zeta(1/2 + it) Across T = 10^5 .. 10^11
    # -----------------------------------------------------------------------
    zeta_grid = [
        (1e5, 6000),
        (1e7, 6000),
        (1e8, 6000),
        (1e9, 5000),
        (1e10, 4000),
        (1e11, 3000),
    ]
    print("=== Part 2: Classical GL(1) zeta(1/2 + it) (T = 10^5 .. 10^11) ===", flush=True)
    print(f"{'T_start':>8} | {'N_eff':>5} | {'BlindRMT':>8} | {'Obs GPD xi [95% CI]':>23} | {'KS(Gumb)':>8} | {'KS(FHK)':>8} | {'KS(Weib)':>8} | {'vsFHK%':>7}", flush=True)
    print("-" * 96, flush=True)

    nt_errors_correct = []
    for idx, (T_val, n_blk) in enumerate(zeta_grid):
        N_eff = math.log(T_val / (2.0 * math.pi)) / (2.0 * math.pi)
        trajs = run_cpp_lfunc(["zeta", T_val, n_blk, 64], n_blk, 64)
        r = full_evt_audit(trajs, seed_base=200 + idx)
        xi_pred = blind_xi_pred(N_eff)
        r["N_eff"] = round(N_eff, 4)
        r["blind_rmt_xi_pred"] = round(xi_pred, 4)
        r["abs_err_vs_blind_rmt"] = round(abs(r["gpd_xi_decl95"] - xi_pred), 4)
        nt_errors_correct.append(abs(r["gpd_xi_decl95"] - xi_pred))
        report["zeta_gl1"][f"{T_val:.0e}"] = r
        lo, hi = r["gpd_ci95"]
        print(
            f"{T_val:>8.0e} | {N_eff:>5.2f} | {xi_pred:>+8.3f} | {r['gpd_xi_decl95']:>+6.3f} [{lo:>+6.3f},{hi:>+6.3f}] | "
            f"{r['ks_oos_gumbel']:>8.4f} | {r['ks_oos_fhk_bessel']:>8.4f} | {r['ks_oos_weibull_gev']:>8.4f} | {r['impr_vs_fhk_pct']:>+6.1f}%",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Part 3: Open-GRH GL(2) Automorphic L-Functions (Delta, 11a1, 37a1)
    # -----------------------------------------------------------------------
    gl2_families = [
        ("delta", "Ramanujan_Delta_k12", 1.0),
        ("11a1", "Elliptic_11a1_rk0", 11.0),
        ("37a1", "Elliptic_37a1_rk1", 37.0),
    ]
    gl2_heights = [(1000.0, 3000), (5000.0, 3000), (20000.0, 2500)]

    print("\n=== Part 3: Open-GRH GL(2) Automorphic L-Functions (Degree-2 Conductor Scaling!) ===", flush=True)
    print(f"{'Family':>19} | {'T_0':>6} | {'N_eff':>5} | {'BlindRMT':>8} | {'Obs GPD xi [95% CI]':>23} | {'KS(Gumb)':>8} | {'KS(FHK)':>8} | {'KS(Weib)':>8} | {'vsFHK%':>7}", flush=True)
    print("-" * 112, flush=True)

    gl2_err_deg2 = []
    gl2_err_naive_deg1 = []
    for f_idx, (code, label, N_cond) in enumerate(gl2_families):
        report["automorphic_gl2"][label] = {}
        for h_idx, (T_val, n_blk) in enumerate(gl2_heights):
            # True GL(2) Keating-Snaith effective matrix size (factor 1/pi = 2 * 1/(2pi)!)
            N_eff_deg2 = math.log(math.sqrt(N_cond) * T_val / (2.0 * math.pi)) / math.pi
            # Hostile ablation: what if one ignored GL(2) degree=2 and used GL(1) formula 1/(2pi) ln(T/2pi)?
            N_eff_wrong_deg1 = math.log(T_val / (2.0 * math.pi)) / (2.0 * math.pi)

            trajs = run_cpp_lfunc(["gl2", code, T_val, n_blk, 64], n_blk, 64)
            r = full_evt_audit(trajs, seed_base=300 + 10 * f_idx + h_idx)
            xi_pred2 = blind_xi_pred(N_eff_deg2)
            xi_pred1 = blind_xi_pred(N_eff_wrong_deg1)

            r["N_cond"] = N_cond
            r["N_eff_gl2"] = round(N_eff_deg2, 4)
            r["blind_rmt_xi_pred"] = round(xi_pred2, 4)
            r["naive_deg1_xi_pred"] = round(xi_pred1, 4)
            r["abs_err_vs_blind_rmt"] = round(abs(r["gpd_xi_decl95"] - xi_pred2), 4)

            gl2_err_deg2.append(abs(r["gpd_xi_decl95"] - xi_pred2))
            gl2_err_naive_deg1.append(abs(r["gpd_xi_decl95"] - xi_pred1))
            nt_errors_correct.append(abs(r["gpd_xi_decl95"] - xi_pred2))

            report["automorphic_gl2"][label][f"{int(T_val)}"] = r
            lo, hi = r["gpd_ci95"]
            print(
                f"{label:>19} | {int(T_val):>6d} | {N_eff_deg2:>5.2f} | {xi_pred2:>+8.3f} | "
                f"{r['gpd_xi_decl95']:>+6.3f} [{lo:>+6.3f},{hi:>+6.3f}] | "
                f"{r['ks_oos_gumbel']:>8.4f} | {r['ks_oos_fhk_bessel']:>8.4f} | {r['ks_oos_weibull_gev']:>8.4f} | {r['impr_vs_fhk_pct']:>+6.1f}%",
                flush=True,
            )

    all_nt = list(report["zeta_gl1"].values()) + [
        v for fam_d in report["automorphic_gl2"].values() for v in fam_d.values()
    ]
    mean_impr_gumbel = float(np.mean([x["impr_vs_gumbel_pct"] for x in all_nt]))
    mean_impr_fhk = float(np.mean([x["impr_vs_fhk_pct"] for x in all_nt]))
    mae_all = float(np.mean(nt_errors_correct))
    mae_gl2_deg2 = float(np.mean(gl2_err_deg2))
    mae_gl2_wrong1 = float(np.mean(gl2_err_naive_deg1))

    report["summary_metrics"] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "blind_rmt_mae_all_15_cells": round(mae_all, 4),
        "gl2_mae_true_deg2_conductor": round(mae_gl2_deg2, 4),
        "gl2_mae_naive_deg1_ablation": round(mae_gl2_wrong1, 4),
        "mean_oos_ks_impr_vs_gumbel_pct": round(mean_impr_gumbel, 1),
        "mean_oos_ks_impr_vs_fhk_bessel_pct": round(mean_impr_fhk, 1),
    }

    print("\n=== Global Phase-1B Falsifier Summary ===", flush=True)
    print(json.dumps(report["summary_metrics"], indent=2), flush=True)

    json_path = os.path.join(BASE_DIR, "results_phase1b_atlas.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # -----------------------------------------------------------------------
    # Generate Publication-Quality 2-Panel Universal Collapse Figure
    # -----------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=180)

    n_smooth = np.geomspace(1.4, 68.0, 300)
    ax1.plot(n_smooth, -alpha_rmt / (np.log(n_smooth) + beta_rmt), "k-", lw=2.2,
             label=rf"Blind RMT Master Law: $\xi(N) = -\frac{{{alpha_rmt:.3f}}}{{\ln N + {beta_rmt:.3f}}}$")
    ax1.axhline(0.0, color="gray", ls="--", lw=1.1, label=r"Asymptotic Gumbel / FHK Limit ($\xi = 0$)")

    # Plot U(N)
    un_x = [N for N in N_list]
    un_y = [un_results[N]["gpd_xi_decl95"] for N in N_list]
    un_yerr = [
        [un_y[i] - un_results[N_list[i]]["gpd_ci95"][0] for i in range(len(N_list))],
        [un_results[N_list[i]]["gpd_ci95"][1] - un_y[i] for i in range(len(N_list))],
    ]
    ax1.errorbar(un_x, un_y, yerr=un_yerr, fmt="o", color="#1f77b4", ms=6.5, capsize=3, label=r"Haar $U(N)$ ($N \in [2, 64]$)")

    # Plot Zeta GL(1)
    z_items = list(report["zeta_gl1"].values())
    z_x = [r["N_eff"] for r in z_items]
    z_y = [r["gpd_xi_decl95"] for r in z_items]
    z_err = [[z_y[i] - z_items[i]["gpd_ci95"][0] for i in range(len(z_items))],
             [z_items[i]["gpd_ci95"][1] - z_y[i] for i in range(len(z_items))]]
    ax1.errorbar(z_x, z_y, yerr=z_err, fmt="s", color="#d62728", ms=6.5, capsize=3, label=r"$GL(1)\ \zeta(\frac{1}{2}+it)$ ($T \in [10^5, 10^{11}]$)")

    # Plot GL(2) families
    markers_colors = {
        "Ramanujan_Delta_k12": ("^", "#2ca02c", r"Open-GRH $GL(2)\ L(s, \Delta_{12})$"),
        "Elliptic_11a1_rk0": ("D", "#9467bd", r"Open-GRH $GL(2)\ L(s, E_{11\mathrm{a}1})$ (rk 0)"),
        "Elliptic_37a1_rk1": ("v", "#ff7f0e", r"Open-GRH $GL(2)\ L(s, E_{37\mathrm{a}1})$ (BSD rk 1)"),
    }
    for label, (mk, col, leg) in markers_colors.items():
        items = list(report["automorphic_gl2"][label].values())
        gx = [r["N_eff_gl2"] for r in items]
        gy = [r["gpd_xi_decl95"] for r in items]
        gerr = [[gy[i] - items[i]["gpd_ci95"][0] for i in range(len(items))],
                [items[i]["gpd_ci95"][1] - gy[i] for i in range(len(items))]]
        ax1.errorbar(gx, gy, yerr=gerr, fmt=mk, color=col, ms=6.8, capsize=3, label=leg)

    ax1.set_xscale("log")
    ax1.set_xlabel(r"Keating–Snaith Effective Matrix Dimension $N_{\mathrm{eff}} = \frac{1}{2\pi}\ln\mathfrak{q}(L, T)$", fontsize=10.5)
    ax1.set_ylabel(r"Declustered GPD Weibull Tail Index $\hat{\xi}$", fontsize=10.5)
    ax1.set_title(r"(A) Universal Finite-$N_{\mathrm{eff}}$ Weibull Collapse Across $U(N)$, $GL(1)$ & $GL(2)$", fontsize=11)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="lower right")

    # Panel B: Out-of-Sample KS Error Comparison across all 15 L-function cells
    cell_labels = [f"ζ(10^{int(round(math.log10(t)))})" for t, _ in zeta_grid] + [
        f"Δ({int(t)//1000}k)" for t, _ in gl2_heights
    ] + [
        f"11a1({int(t)//1000}k)" for t, _ in gl2_heights
    ] + [
        f"37a1({int(t)//1000}k)" for t, _ in gl2_heights
    ]
    ks_g_vals = [x["ks_oos_gumbel"] for x in all_nt]
    ks_f_vals = [x["ks_oos_fhk_bessel"] for x in all_nt]
    ks_w_vals = [x["ks_oos_weibull_gev"] for x in all_nt]

    xpos = np.arange(len(cell_labels))
    w_bar = 0.27
    ax2.bar(xpos - w_bar, ks_g_vals, width=w_bar, color="#8c8c8c", label=r"Standard Gumbel ($\xi=0$)")
    ax2.bar(xpos, ks_f_vals, width=w_bar, color="#ff9896", edgecolor="#d62728", lw=0.7, label=r"Asymptotic FHK Bessel-$K_1$ ($N\to\infty$)")
    ax2.bar(xpos + w_bar, ks_w_vals, width=w_bar, color="#1f77b4", label=r"Finite-$N_{\mathrm{eff}}$ Weibull-GEV ($\xi<0$)")

    ax2.set_xticks(xpos)
    ax2.set_xticklabels(cell_labels, rotation=45, ha="right", fontsize=8.0)
    ax2.set_ylabel("Out-of-Sample Kolmogorov–Smirnov Error (Held-Out 50%)", fontsize=10.5)
    ax2.set_title(f"(B) Held-Out KS Error: -{mean_impr_gumbel:.1f}% vs. Gumbel, -{mean_impr_fhk:.1f}% vs. FHK", fontsize=11)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    fig_path = os.path.join(BASE_DIR, "universal_weibull_collapse.png")
    plt.savefig(fig_path, dpi=200)
    print(f"Saved publication figure to {fig_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Phase 2B & 2C:
  - 2B: Unified Curved-Hemisphere Free-nu TOI Droplet ([2*exp(-z^2/8) - 1]_+^(1/nu)) + Fair Secular FHK Detrending
  - 2C: First-Principles Euler-Product Simulator dissecting GL(2) SU(2) Sato-Tate & 11a1 Frustration vs GL(1) & 2K-Oscillator Control!
Strictly implements PREREGISTRATION_PHASE2BC_UNIFIED.md.
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_phase2bc")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats

import run_phase1b_atlas as p1b
import run_phase2_toi_droplet as p2

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

Z_HEMI = np.linspace(-7.5, math.sqrt(8.0 * math.log(2.0)) + 0.02, 1536, dtype=np.float64)
DZ_HEMI = Z_HEMI[1] - Z_HEMI[0]


def curved_hemisphere_cdf_grid(nu):
    """Exact C^2-smooth Curved Hellinger-Hemisphere TOI Droplet crest CDF for ANY nu > 0."""
    nu = float(np.clip(nu, 0.02, 2.5))
    psi = np.where(
        Z_HEMI <= 0.0,
        np.exp(-(Z_HEMI * Z_HEMI) / (4.0 * nu)),
        np.power(np.maximum(0.0, 2.0 * np.exp(-(Z_HEMI * Z_HEMI) / 8.0) - 1.0), 1.0 / nu),
    )
    cdf = np.cumsum(psi) * DZ_HEMI
    cdf /= cdf[-1]
    return cdf


def toi_curved_freenu_max_cdf(x, t0, scale, nu, M_cl):
    cdf_g = curved_hemisphere_cdf_grid(nu)
    z = (np.asarray(x, dtype=np.float64) - t0) / scale
    Fc = np.interp(z, Z_HEMI, cdf_g, left=0.0, right=1.0)
    return np.power(Fc, M_cl)


def fit_toi_curved_freenu_3p(x_train, M_cl):
    edges, sqrt_p = p2.make_empirical_hist(x_train)
    q25, q50, q90 = np.percentile(x_train, [25.0, 50.0, 90.0])

    best_loss = 1e9
    best_p = (q50, max(1e-3, float(np.std(x_train))), 0.5)

    for nu_init in (0.18, 0.35, 0.50, 0.75):
        cdf_g = curved_hemisphere_cdf_grid(nu_init)
        F_max_g = np.power(cdf_g, M_cl)
        z25 = float(np.interp(0.25, F_max_g, Z_HEMI))
        z50 = float(np.interp(0.50, F_max_g, Z_HEMI))
        z90 = float(np.interp(0.90, F_max_g, Z_HEMI))
        sc_init = max(1e-4, (q90 - q25) / max(z90 - z25, 1e-4))
        t0_init = q50 - z50 * sc_init

        def obj(p):
            t0, log_sc, log_nu = p
            sc = math.exp(log_sc)
            nu = math.exp(log_nu)
            if nu < 0.02 or nu > 2.2 or sc <= 1e-5:
                return 10.0
            return p2.hellinger_I_half_from_cdf(edges, sqrt_p, lambda e: toi_curved_freenu_max_cdf(e, t0, sc, nu, M_cl))

        res = optimize.minimize(
            obj,
            x0=[t0_init, math.log(sc_init), math.log(nu_init)],
            method="Nelder-Mead",
            options={"maxiter": 700},
        )
        if res.fun < best_loss:
            best_loss = float(res.fun)
            best_p = (float(res.x[0]), float(math.exp(res.x[1])), float(math.exp(res.x[2])))
    return best_p, best_loss


def fhk_secular_trend(t_centers, degree, N_cond=1.0):
    """Parameter-free theoretical FHK secular drift: ln(N_KS(t)) - 0.75 * ln(ln(N_KS(t)))."""
    if degree == 1:
        N_ks = np.log(t_centers / (2.0 * math.pi))
    else:
        N_ks = 2.0 * np.log(math.sqrt(N_cond) * t_centers / (2.0 * math.pi))
    return np.log(N_ks) - 0.75 * np.log(np.log(N_ks))


def eval_detrended_cell(trajs_2d, T_start, degree, N_cond=1.0):
    n_blk, pts = trajs_2d.shape
    t_centers = T_start + (np.arange(n_blk, dtype=np.float64) + 0.5) * (2.0 * math.pi)
    raw_max = np.max(trajs_2d, axis=1)
    # Subtract exact parameter-free FHK secular drift identically for ALL models!
    trend = fhk_secular_trend(t_centers, degree, N_cond)
    det_max = raw_max - (trend - trend[0])

    half = n_blk // 2
    tr, te = det_max[:half], det_max[half:]
    theta_tr, _, _, _ = p1b.ferro_segers_decluster(trajs_2d[:half].ravel()[:300000], quantile=0.95)
    M_cl = max(2.0, float(pts) * theta_tr)

    loc_g, sc_g = stats.gumbel_r.fit(tr)
    ks_gumb = float(stats.kstest(te, "gumbel_r", args=(loc_g, sc_g)).statistic)

    loc_f, sc_f = p1b.fit_fhk_mle(tr)
    ks_fhk = p1b.ks_stat_against_cdf(te, lambda x: p1b.fhk_cdf(x, loc_f, sc_f))

    c_kl, loc_kl, sc_kl = stats.genextreme.fit(tr)
    ks_gev = float(stats.kstest(te, "genextreme", args=(c_kl, loc_kl, sc_kl)).statistic)

    (t0_sd, sc_sd), _ = p2.fit_toi_selfdual_2p_ihalf(tr, M_cl)
    ks_sd2p = p1b.ks_stat_against_cdf(te, lambda x: p2.toi_curved_selfdual_max_cdf(x, t0_sd, sc_sd, M_cl))

    (t0_cf, sc_cf, nu_cf), _ = fit_toi_curved_freenu_3p(tr, M_cl)
    ks_cf3p = p1b.ks_stat_against_cdf(te, lambda x: toi_curved_freenu_max_cdf(x, t0_cf, sc_cf, nu_cf, M_cl))

    return {
        "nu_curved_hat": round(nu_cf, 4),
        "xi_curved_implied": round(-nu_cf / (1.0 + nu_cf), 4),
        "ks_detrended_oos": {
            "Gumbel_2P": round(ks_gumb, 4),
            "FHK_2P": round(ks_fhk, 4),
            "Weibull_GEV_3P": round(ks_gev, 4),
            "TOI_Curved_SelfDual_2P": round(ks_sd2p, 4),
            "TOI_Curved_FreeNu_3P": round(ks_cf3p, 4),
        },
    }


# ---------------------------------------------------------------------------
# Phase 2C: First-Principles Euler Product Frustration Simulator
# ---------------------------------------------------------------------------
def first_k_primes(K):
    primes = []
    cand = 2
    while len(primes) < K:
        if all(cand % p != 0 for p in primes if p * p <= cand):
            primes.append(cand)
        cand += 1
    return np.array(primes, dtype=np.int64)


def ap_11a1(p):
    """Exact Frobenius trace a_p for E = 11a1: y^2 + y = x^3 - x^2 - 10x - 20 over F_p."""
    p = int(p)
    if p == 11:
        return 1  # split multiplicative reduction at p=11
    xs = np.arange(p, dtype=np.int64)
    rhs = (xs * xs * xs - xs * xs - 10 * xs - 20) % p
    ys = np.arange(p, dtype=np.int64)
    lhs = (ys * ys + ys) % p
    counts = np.bincount(lhs, minlength=p)
    n_affine = int(np.sum(counts[rhs]))
    return p - n_affine  # since #E(F_p) = n_affine + 1, a_p = p + 1 - #E(F_p) = p - n_affine


def sample_sato_tate_angles(rng, shape):
    """Exact rejection sampler for Sato-Tate density (2/pi) sin^2(alpha) on (0, pi)."""
    out = np.empty(shape, dtype=np.float64).ravel()
    filled = 0
    total = len(out)
    while filled < total:
        u = rng.uniform(0.0, math.pi, size=(total - filled) * 3)
        v = rng.uniform(0.0, 1.0, size=(total - filled) * 3)
        acc = u[v <= np.sin(u) ** 2]
        take = min(total - filled, len(acc))
        out[filled : filled + take] = acc[:take]
        filled += take
    return out.reshape(shape)


def eval_decl_gpd(arr, seed):
    theta_h, _, decl, _ = p1b.ferro_segers_decluster(arr.ravel()[:450000], quantile=0.95)
    xi_h, lo_h, hi_h, _ = p1b.fit_gpd_ci(decl, n_boot=80, seed=seed)
    return {
        "bulk_std": round(float(np.std(arr)), 4),
        "theta": round(theta_h, 4),
        "gpd_xi": round(xi_h, 4),
        "ci95": [round(lo_h, 4), round(hi_h, 4)],
    }


def simulate_euler_worker(K_primes):
    primes_int = first_k_primes(K_primes)
    primes = primes_int.astype(np.float64)
    ln_p = np.log(primes)
    p_half = primes ** (-0.5)
    p_one = primes ** (-1.0)

    n_blocks = 6000
    pts = 64
    t_grid = np.linspace(0.0, 2.0 * math.pi, pts, endpoint=False)
    t_ln_p = ln_p[:, None] * t_grid[None, :]

    rng = np.random.default_rng(88000 + K_primes)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)

    r = p_half[None, :, None]
    r2 = p_one[None, :, None]

    # Precompute exact 11a1 angles
    alphas_11a1 = np.zeros(K_primes, dtype=np.float64)
    is_11 = (primes_int == 11)
    for idx, p_val in enumerate(primes_int):
        if p_val != 11:
            cos_a = np.clip(ap_11a1(p_val) / (2.0 * math.sqrt(float(p_val))), -1.0, 1.0)
            alphas_11a1[idx] = math.acos(float(cos_a))
    a11_view = alphas_11a1[None, :, None]

    trajs_gl1, trajs_indep2, trajs_11a1 = [], [], []
    batch = 1000
    for start in range(0, n_blocks, batch):
        b = min(batch, n_blocks - start)
        th = rng.uniform(0.0, 2.0 * math.pi, size=(b, K_primes, 1))
        ang = th + t_ln_p[None, :, :]

        # 1. GL(1) Riemann Euler product
        v_gl1 = -0.5 * np.sum(np.log(1.0 - 2.0 * r * np.cos(ang) + r2), axis=1)
        trajs_gl1.append(v_gl1)

        # 2. Hostile RMT-Surrogate Control: 2K independent phases, matched bulk variance
        th2 = rng.uniform(0.0, 2.0 * math.pi, size=(b, K_primes, 1))
        ang2 = th2 + t_ln_p[None, :, :]
        v_indep2 = inv_sqrt2 * (
            v_gl1 - 0.5 * np.sum(np.log(1.0 - 2.0 * r * np.cos(ang2) + r2), axis=1)
        )
        trajs_indep2.append(v_indep2)

        # 4. Exact Elliptic Curve 11a1 Truncated Euler Product
        fp_11 = -0.5 * np.log(1.0 - 2.0 * r * np.cos(ang + a11_view) + r2)
        fm_11 = -0.5 * np.log(1.0 - 2.0 * r * np.cos(ang - a11_view) + r2)
        term_11 = fp_11 + fm_11
        if np.any(is_11):
            idx11 = int(np.where(is_11)[0][0])
            # Split multiplicative factor at p=11: (1 - 11^{-1 - it})^{-1} -> r_bad = 1/11 on |s|=1/2? Wait: on Re(s)=1/2, 11^{-s} = 11^{-1/2} e^{-it ln 11} * a_11/sqrt(11)?
            # Wait: in analytic normalization L(s, E) on Re(s)=1/2, bad prime p=11 factor is (1 - a_11 * 11^{-1/2 - it} * 11^{-1/2})^{-1} = (1 - 11^{-1} e^{-it ln 11})^{-1}!
            r_bad = 1.0 / 11.0
            term_11[:, idx11, :] = -0.5 * np.log(1.0 - 2.0 * r_bad * np.cos(ang[:, idx11, :]) + r_bad * r_bad)
        trajs_11a1.append(np.sum(term_11, axis=1))

    # 3. Fixed-Curve SU(2) Sato-Tate Ensemble: 12 independent fixed curves x 1,500 blocks each!
    n_curves = 12
    blk_per_curve = 1500
    st_xis, st_stds, st_thetas = [], [], []
    for c_idx in range(n_curves):
        alpha_curve = sample_sato_tate_angles(rng, (1, K_primes, 1))
        th_c = rng.uniform(0.0, 2.0 * math.pi, size=(blk_per_curve, K_primes, 1))
        ang_c = th_c + t_ln_p[None, :, :]
        fp = -0.5 * np.log(1.0 - 2.0 * r * np.cos(ang_c + alpha_curve) + r2)
        fm = -0.5 * np.log(1.0 - 2.0 * r * np.cos(ang_c - alpha_curve) + r2)
        arr_c = np.sum(fp + fm, axis=1)
        th_hat, _, decl_c, _ = p1b.ferro_segers_decluster(arr_c.ravel(), quantile=0.95)
        c_gpd, _, _ = stats.genpareto.fit(decl_c, floc=0.0)
        st_xis.append(float(c_gpd))
        st_stds.append(float(np.std(arr_c)))
        st_thetas.append(float(th_hat))

    st_mean = float(np.mean(st_xis))
    st_se = float(np.std(st_xis, ddof=1) / math.sqrt(n_curves))

    res_K = {
        "GL1_Riemann": eval_decl_gpd(np.vstack(trajs_gl1), seed=K_primes + 1),
        "GL2_Indep2_Control": eval_decl_gpd(np.vstack(trajs_indep2), seed=K_primes + 2),
        "GL2_SatoTate_SU2": {
            "bulk_std": round(float(np.mean(st_stds)), 4),
            "theta": round(float(np.mean(st_thetas)), 4),
            "gpd_xi": round(st_mean, 4),
            "ci95": [round(st_mean - 1.96 * st_se, 4), round(st_mean + 1.96 * st_se, 4)],
        },
        "GL2_11a1_Exact_Euler": eval_decl_gpd(np.vstack(trajs_11a1), seed=K_primes + 4),
    }
    return K_primes, res_K


def main():
    t0 = time.time()
    out = {"phase2b_unified_detrended": {"zeta_gl1": {}, "automorphic_gl2": {}}, "phase2c_euler_frustration": {}}

    # -----------------------------------------------------------------------
    # Phase 2B: Detrended Unified Curved-Hemisphere Free-nu TOI Benchmark
    # -----------------------------------------------------------------------
    zeta_grid = [(1e5, 6000), (1e7, 6000), (1e8, 6000), (1e9, 5000), (1e10, 4000), (1e11, 3000)]
    gl2_families = [("delta", "Ramanujan_Delta_k12", 1.0), ("11a1", "Elliptic_11a1_rk0", 11.0), ("37a1", "Elliptic_37a1_rk1", 37.0)]
    gl2_heights = [(1000.0, 3000), (5000.0, 3000), (20000.0, 2500)]

    print("=== Phase 2B: Unified Curved-Hemisphere TOI Droplet (Fair Secular FHK Detrending) ===", flush=True)
    print(f"{'Cell':>22} | {'xi(nu)':>7} | {'Gumb2P':>7} | {'FHK2P':>7} | {'GEV3P':>7} | {'TOI_SD2P':>8} | {'TOI_Curv3P':>10}", flush=True)
    print("-" * 82, flush=True)

    all_cells = []
    for T_val, n_blk in zeta_grid:
        trajs = p1b.run_cpp_lfunc(["zeta", T_val, n_blk, 64], n_blk, 64)
        r = eval_detrended_cell(trajs, T_val, degree=1)
        out["phase2b_unified_detrended"]["zeta_gl1"][f"{T_val:.0e}"] = r
        all_cells.append((f"ζ(10^{int(round(math.log10(T_val)))})", r))
        k = r["ks_detrended_oos"]
        print(f"{f'zeta({T_val:.0e})':>22} | {r['xi_curved_implied']:>+7.3f} | {k['Gumbel_2P']:>7.4f} | {k['FHK_2P']:>7.4f} | {k['Weibull_GEV_3P']:>7.4f} | {k['TOI_Curved_SelfDual_2P']:>8.4f} | {k['TOI_Curved_FreeNu_3P']:>10.4f}", flush=True)

    for code, label, n_cond in gl2_families:
        out["phase2b_unified_detrended"]["automorphic_gl2"][label] = {}
        for T_val, n_blk in gl2_heights:
            trajs = p1b.run_cpp_lfunc(["gl2", code, T_val, n_blk, 64], n_blk, 64)
            r = eval_detrended_cell(trajs, T_val, degree=2, N_cond=n_cond)
            out["phase2b_unified_detrended"]["automorphic_gl2"][label][f"{int(T_val)}"] = r
            short_l = f"{code}({int(T_val)//1000}k)"
            all_cells.append((short_l, r))
            k = r["ks_detrended_oos"]
            print(f"{short_l:>22} | {r['xi_curved_implied']:>+7.3f} | {k['Gumbel_2P']:>7.4f} | {k['FHK_2P']:>7.4f} | {k['Weibull_GEV_3P']:>7.4f} | {k['TOI_Curved_SelfDual_2P']:>8.4f} | {k['TOI_Curved_FreeNu_3P']:>10.4f}", flush=True)

    means_2b = {
        m: round(float(np.mean([r["ks_detrended_oos"][m] for _, r in all_cells])), 4)
        for m in ["Gumbel_2P", "FHK_2P", "Weibull_GEV_3P", "TOI_Curved_SelfDual_2P", "TOI_Curved_FreeNu_3P"]
    }
    impr_vs_fhk = round((means_2b["FHK_2P"] - means_2b["TOI_Curved_FreeNu_3P"]) / means_2b["FHK_2P"] * 100.0, 1)
    impr_vs_gumb = round((means_2b["Gumbel_2P"] - means_2b["TOI_Curved_FreeNu_3P"]) / means_2b["Gumbel_2P"] * 100.0, 1)
    impr_vs_gev = round((means_2b["Weibull_GEV_3P"] - means_2b["TOI_Curved_FreeNu_3P"]) / means_2b["Weibull_GEV_3P"] * 100.0, 1)

    # -----------------------------------------------------------------------
    # Phase 2C: First-Principles SU(2) Sato-Tate & 11a1 Frustration Simulation
    # -----------------------------------------------------------------------
    K_list = [12, 25, 50, 100]
    print("\n=== Phase 2C: First-Principles GL(2) Euler-Product Dissection ===", flush=True)
    print(f"{'K_P':>5} | {'GL1_Riemann':>17} | {'GL2_Indep2_Ctrl':>18} | {'GL2_SatoTate_SU2':>18} | {'GL2_11a1_Exact':>17}", flush=True)
    print("-" * 88, flush=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        eul_res = dict(pool.map(simulate_euler_worker, K_list))

    for K in K_list:
        rk = eul_res[K]
        out["phase2c_euler_frustration"][str(K)] = rk
        g1 = rk["GL1_Riemann"]
        gc = rk["GL2_Indep2_Control"]
        gst = rk["GL2_SatoTate_SU2"]
        g11 = rk["GL2_11a1_Exact_Euler"]
        print(
            f"{K:>5d} | {g1['gpd_xi']:>+6.3f} ({g1['bulk_std']:.2f})   | "
            f"{gc['gpd_xi']:>+6.3f} ({gc['bulk_std']:.2f})    | "
            f"{gst['gpd_xi']:>+6.3f} ({gst['bulk_std']:.2f})    | "
            f"{g11['gpd_xi']:>+6.3f} ({g11['bulk_std']:.2f})",
            flush=True,
        )

    out["summary"] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "phase2b_mean_ks_detrended": means_2b,
        "phase2b_TOI_Curved3P_gain_vs_Gumbel_pct": impr_vs_gumb,
        "phase2b_TOI_Curved3P_gain_vs_FHK_pct": impr_vs_fhk,
        "phase2b_TOI_Curved3P_gain_vs_WeibullGEV_pct": impr_vs_gev,
    }
    print("\n=== Phase 2B & 2C Summary ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)

    with open(os.path.join(BASE_DIR, "results_phase2bc_unified.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Generate 2-Panel Publication Figure for Phase 2B & 2C
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=200)

    c_names = [lbl for lbl, _ in all_cells]
    xp = np.arange(len(c_names))
    w = 0.21
    ax1.bar(xp - 1.5 * w, [r["ks_detrended_oos"]["FHK_2P"] for _, r in all_cells], width=w, color="#ff9896", edgecolor="#d62728", lw=0.6, label=f"FHK Bessel-K1 (mean={means_2b['FHK_2P']:.4f})")
    ax1.bar(xp - 0.5 * w, [r["ks_detrended_oos"]["Weibull_GEV_3P"] for _, r in all_cells], width=w, color="#aec7e8", edgecolor="#1f77b4", lw=0.6, label=f"Weibull-GEV 3P (mean={means_2b['Weibull_GEV_3P']:.4f})")
    ax1.bar(xp + 0.5 * w, [r["ks_detrended_oos"]["TOI_Curved_SelfDual_2P"] for _, r in all_cells], width=w, color="#2ca02c", label=f"TOI Curved Self-Dual 2P (mean={means_2b['TOI_Curved_SelfDual_2P']:.4f})")
    ax1.bar(xp + 1.5 * w, [r["ks_detrended_oos"]["TOI_Curved_FreeNu_3P"] for _, r in all_cells], width=w, color="#1f77b4", label=f"TOI Curved Free-ν 3P (mean={means_2b['TOI_Curved_FreeNu_3P']:.4f})")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(c_names, rotation=45, ha="right", fontsize=8.0)
    ax1.set_ylabel("Detrended Held-Out 50% KS Error", fontsize=10.5)
    ax1.set_title(f"(A) Unified Curved-$I_{{1/2}}$ TOI: -{impr_vs_fhk:.1f}% vs. FHK, {impr_vs_gev:+.1f}% vs. GEV", fontsize=10.5)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper right")

    # Panel B: Euler-Product SU(2) Sato-Tate & 11a1 Dissection
    kx = np.array(K_list)
    for key, fmt, col, leg in [
        ("GL2_Indep2_Control", "^--", "#7f7f7f", r"Hostile Control: $2K_P$ Independent Oscillators"),
        ("GL1_Riemann", "s-", "#d62728", r"$GL(1)$ Riemann Euler Product ($|\lambda_p|=1$)"),
        ("GL2_SatoTate_SU2", "D-", "#9467bd", r"$GL(2)$ Fixed-Curve $SU(2)$ Sato–Tate ($2\cos\alpha_p$)"),
        ("GL2_11a1_Exact_Euler", "o-", "#2ca02c", r"$GL(2)$ Exact Elliptic Curve $11\mathrm{a}1$ Euler Product"),
    ]:
        ys = [eul_res[K][key]["gpd_xi"] for K in K_list]
        lo = [ys[i] - eul_res[K_list[i]][key]["ci95"][0] for i in range(len(K_list))]
        hi = [eul_res[K_list[i]][key]["ci95"][1] - ys[i] for i in range(len(K_list))]
        ax2.errorbar(kx, ys, yerr=[lo, hi], fmt=fmt, color=col, lw=1.8, ms=6.8, capsize=3, label=leg)

    ax2.axhline(-1.0 / 3.0, color="#1f77b4", ls=":", lw=1.4, label=r"Self-Dual TOI Point ($\nu=1/2 \leftrightarrow \xi=-1/3$)")
    ax2.set_xscale("log")
    ax2.set_xticks(K_list)
    ax2.set_xticklabels([f"{k} primes\n($p\\leq{int(first_k_primes(k)[-1])}$)" for k in K_list], fontsize=8.5)
    ax2.set_ylabel(r"Declustered GPD Weibull Tail Index $\hat{\xi}$", fontsize=10.5)
    ax2.set_title(r"(B) First-Principles $GL(2)$ Euler-Product Dissection", fontsize=10.8)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.6, loc="lower right")

    plt.tight_layout()
    fig_path = os.path.join(BASE_DIR, "phase2bc_unified_sato_tate.png")
    plt.savefig(fig_path, dpi=200)
    print("Saved figure:", fig_path, flush=True)


if __name__ == "__main__":
    main()

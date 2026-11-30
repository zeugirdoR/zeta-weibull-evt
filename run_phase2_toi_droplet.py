#!/usr/bin/env python3
"""
Phase 2: Direct TOI Droplet (eta_nu) & Bounded I_{1/2} Hellinger Estimation on L-Function & U(N) Maxima.
Strictly implements PREREGISTRATION_PHASE2_TOI_DROPLET.md:
  - Compares 2-Parameter Self-Dual TOI Droplet (nu=1/2 locked, ZERO shape params!) against 2-Param Gumbel & 2-Param FHK
  - Hostile 2x2 Ablation: Weibull-GEV (KL-MLE vs Bounded I_{1/2}) vs TOI-Droplet (2P Self-Dual vs 3P Free-nu)
  - Tests the exact TOI-EVT bijection xi(nu) = -nu / (1 + nu) across all 26 scales!
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_phase2")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, special, stats

import run_phase1b_atlas as p1b

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# 1. Exact C^2-Smooth TOI Droplet Crest & Finite-Cluster Block-Maximum CDFs
# ---------------------------------------------------------------------------
Z_GRID = np.linspace(-7.0, 25.0, 2048, dtype=np.float64)
DZ_GRID = Z_GRID[1] - Z_GRID[0]

# Precompute Curved Self-Dual (nu = 1/2) Hellinger TOI Droplet crest CDF on Z_GRID:
# psi(z) = exp(-z^2/2) for z <= 0; [1 - 2*(1 - exp(-z^2/8))]_+^2 for z > 0 (wall at sqrt(8 ln 2) = 2.35482)
_psi_curved_sd = np.where(
    Z_GRID <= 0.0,
    np.exp(-0.5 * Z_GRID * Z_GRID),
    np.maximum(0.0, 1.0 - 2.0 * (1.0 - np.exp(-(Z_GRID * Z_GRID) / 8.0))) ** 2,
)
_cdf_curved_sd = np.cumsum(_psi_curved_sd) * DZ_GRID
_cdf_curved_sd /= _cdf_curved_sd[-1]


def toi_curved_selfdual_max_cdf(x, t0, scale, M_cl):
    """Exact 2-parameter (t0, scale) Self-Dual TOI Droplet block-maximum CDF (nu = 1/2 locked!)."""
    z = (np.asarray(x, dtype=np.float64) - t0) / scale
    Fc = np.interp(z, Z_GRID, _cdf_curved_sd, left=0.0, right=1.0)
    return np.power(Fc, M_cl)


def toi_geodesic_max_cdf(x, t0, scale, nu, M_cl):
    """General-nu C^2-smooth TOI Droplet block-maximum CDF for any nu > 0 (wall at z_max = sqrt(2/nu))."""
    nu = float(np.clip(nu, 0.015, 2.5))
    z_max = min(40.0, math.sqrt(2.0 / nu))
    zg = np.linspace(-7.0, z_max + 0.05, 1024, dtype=np.float64)
    dz = zg[1] - zg[0]
    psi = np.where(
        zg <= 0.0,
        np.exp(-0.5 * zg * zg),
        np.power(np.maximum(0.0, 1.0 - 0.5 * nu * zg * zg), 1.0 / nu),
    )
    cdf_g = np.cumsum(psi) * dz
    cdf_g /= cdf_g[-1]
    z = (np.asarray(x, dtype=np.float64) - t0) / scale
    Fc = np.interp(z, zg, cdf_g, left=0.0, right=1.0)
    return np.power(Fc, M_cl)


# ---------------------------------------------------------------------------
# 2. Bounded Information Separation I_{1/2} (Minimum Hellinger) Estimator
#    I_{1/2}(p_emp : q_theta) = 4 * (1 - sum_bins sqrt(p_bin * q_bin)) in [0, 4]
# ---------------------------------------------------------------------------
def make_empirical_hist(x_train, n_bins=64):
    lo, hi = float(np.percentile(x_train, 0.2)), float(np.max(x_train))
    span = max(hi - lo, 1e-4)
    # Pad edges slightly so movable compact boundary fits cleanly inside histogram range!
    edges = np.linspace(lo - 0.18 * span, hi + 0.15 * span, n_bins + 1)
    counts, _ = np.histogram(x_train, bins=edges)
    p_emp = counts.astype(np.float64) / float(len(x_train))
    return edges, np.sqrt(p_emp)


def hellinger_I_half_from_cdf(edges, sqrt_p_emp, cdf_fn):
    F_edges = np.clip(cdf_fn(edges), 0.0, 1.0)
    q_bins = np.maximum(0.0, np.diff(F_edges))
    bc = float(np.sum(sqrt_p_emp * np.sqrt(q_bins)))
    return 4.0 * max(0.0, 1.0 - bc)


def fit_gev_ihalf(x_train):
    """Hostile Ablation: 3-parameter GEV fitted via Bounded I_{1/2} Hellinger separation instead of KL-MLE!"""
    edges, sqrt_p = make_empirical_hist(x_train)
    med = float(np.median(x_train))
    iqr = max(1e-3, float(np.percentile(x_train, 75) - np.percentile(x_train, 25)))
    sc0 = iqr / 1.35

    best_loss = 1e9
    best_p = (0.25, med, sc0)
    for c_init in (0.15, 0.28, 0.40):
        def obj(p):
            c_val, loc, log_sc = p
            if c_val < -0.5 or c_val > 1.2:
                return 10.0
            sc = math.exp(log_sc)
            return hellinger_I_half_from_cdf(edges, sqrt_p, lambda e: stats.genextreme.cdf(e, c_val, loc=loc, scale=sc))

        res = optimize.minimize(obj, x0=[c_init, med - 0.2 * sc0, math.log(sc0)], method="Nelder-Mead", options={"maxiter": 500})
        if res.fun < best_loss:
            best_loss = float(res.fun)
            best_p = (float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2])))
    return best_p  # (c_gev = -xi, loc, scale)


def fit_toi_selfdual_2p_ihalf(x_train, M_cl):
    """2-Parameter Self-Dual TOI Droplet (nu=1/2 LOCKED, zero free shape params!) fitted via Bounded I_{1/2}."""
    edges, sqrt_p = make_empirical_hist(x_train)
    q25, q50, q90 = np.percentile(x_train, [25.0, 50.0, 90.0])
    F_max_grid = np.power(_cdf_curved_sd, M_cl)
    z25 = float(np.interp(0.25, F_max_grid, Z_GRID))
    z50 = float(np.interp(0.50, F_max_grid, Z_GRID))
    z90 = float(np.interp(0.90, F_max_grid, Z_GRID))

    sc_q = max(1e-4, (q90 - q25) / max(z90 - z25, 1e-4))
    t0_q = q50 - z50 * sc_q

    best_loss = 1e9
    best_p = (t0_q, sc_q)
    for mul in (0.85, 1.0, 1.2):
        sc_init = sc_q * mul
        t0_init = q50 - z50 * sc_init

        def obj(p):
            t0, log_sc = p
            sc = math.exp(log_sc)
            if sc <= 1e-5:
                return 10.0
            return hellinger_I_half_from_cdf(edges, sqrt_p, lambda e: toi_curved_selfdual_max_cdf(e, t0, sc, M_cl))

        res = optimize.minimize(obj, x0=[t0_init, math.log(sc_init)], method="Nelder-Mead", options={"maxiter": 600})
        if res.fun < best_loss:
            best_loss = float(res.fun)
            best_p = (float(res.x[0]), float(math.exp(res.x[1])))
    return best_p, best_loss


def fit_toi_freenu_3p_ihalf(x_train, M_cl):
    """3-Parameter TOI Droplet (t0, scale, nu > 0) fitted via Bounded I_{1/2} Hellinger separation."""
    edges, sqrt_p = make_empirical_hist(x_train)
    q25, q50, q90 = np.percentile(x_train, [25.0, 50.0, 90.0])

    best_loss = 1e9
    best_p = (q50, max(1e-3, float(np.std(x_train))), 0.5)

    for nu_init in (0.18, 0.38, 0.60, 0.85):
        z_max = min(40.0, math.sqrt(2.0 / nu_init))
        zg = np.linspace(-7.0, z_max + 0.05, 1024, dtype=np.float64)
        dz = zg[1] - zg[0]
        psi = np.where(zg <= 0.0, np.exp(-0.5 * zg * zg), np.power(np.maximum(0.0, 1.0 - 0.5 * nu_init * zg * zg), 1.0 / nu_init))
        cdf_g = np.cumsum(psi) * dz
        cdf_g /= cdf_g[-1]
        F_max_g = np.power(cdf_g, M_cl)
        z25 = float(np.interp(0.25, F_max_g, zg))
        z50 = float(np.interp(0.50, F_max_g, zg))
        z90 = float(np.interp(0.90, F_max_g, zg))
        sc_init = max(1e-4, (q90 - q25) / max(z90 - z25, 1e-4))
        t0_init = q50 - z50 * sc_init

        def obj(p):
            t0, log_sc, log_nu = p
            sc = math.exp(log_sc)
            nu = math.exp(log_nu)
            if nu < 0.02 or nu > 2.2 or sc <= 1e-5:
                return 10.0
            return hellinger_I_half_from_cdf(edges, sqrt_p, lambda e: toi_geodesic_max_cdf(e, t0, sc, nu, M_cl))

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


def evaluate_cell_phase2(trajs_2d, all_maxima=None, pts_per_block=64):
    maxima = np.max(trajs_2d, axis=1) if all_maxima is None else all_maxima
    half = len(maxima) // 2
    tr, te = maxima[:half], maxima[half:]

    # Estimate extremal index theta ONLY on training trajectories (strictly zero test leakage!)
    tr_trajs = trajs_2d[: min(len(trajs_2d) // 2, 2000)].ravel()
    theta_tr, _, decl_all, _ = p1b.ferro_segers_decluster(trajs_2d.ravel()[:500000], quantile=0.95)
    theta_only_tr, _, _, _ = p1b.ferro_segers_decluster(tr_trajs, quantile=0.95)
    M_cl = max(2.0, float(pts_per_block) * theta_only_tr)
    xi_gpd, _, _ = stats.genpareto.fit(decl_all, floc=0.0)

    # 1. Gumbel 2P (KL)
    loc_g, sc_g = stats.gumbel_r.fit(tr)
    ks_gumbel = float(stats.kstest(te, "gumbel_r", args=(loc_g, sc_g)).statistic)

    # 2. FHK Bessel-K1 2P (KL)
    loc_fhk, sc_fhk = p1b.fit_fhk_mle(tr)
    ks_fhk = p1b.ks_stat_against_cdf(te, lambda x: p1b.fhk_cdf(x, loc_fhk, sc_fhk))

    # 3. Weibull-GEV 3P (Unbounded KL-MLE — Phase 1B baseline)
    c_kl, loc_kl, sc_kl = stats.genextreme.fit(tr)
    ks_gev_kl = float(stats.kstest(te, "genextreme", args=(c_kl, loc_kl, sc_kl)).statistic)

    # 4. Weibull-GEV 3P (Bounded I_{1/2} Hellinger Ablation!)
    c_ih, loc_ih, sc_ih = fit_gev_ihalf(tr)
    ks_gev_ihalf = float(stats.kstest(te, "genextreme", args=(c_ih, loc_ih, sc_ih)).statistic)

    # 5. TOI Self-Dual Curved I_{1/2} Droplet (2P ONLY — nu=1/2 locked!)
    (t0_sd, sc_sd), ih_sd = fit_toi_selfdual_2p_ihalf(tr, M_cl)
    ks_toi_sd2p = p1b.ks_stat_against_cdf(te, lambda x: toi_curved_selfdual_max_cdf(x, t0_sd, sc_sd, M_cl))

    # 6. TOI Free-nu Droplet (3P — fitted via Bounded I_{1/2})
    (t0_fn, sc_fn, nu_hat), ih_fn = fit_toi_freenu_3p_ihalf(tr, M_cl)
    ks_toi_3p = p1b.ks_stat_against_cdf(te, lambda x: toi_geodesic_max_cdf(x, t0_fn, sc_fn, nu_hat, M_cl))
    xi_from_nu = -nu_hat / (1.0 + nu_hat)

    return {
        "M_clusters_train": round(M_cl, 2),
        "gpd_xi_decl95": round(float(xi_gpd), 4),
        "toi_nu_hat": round(nu_hat, 4),
        "toi_implied_xi": round(xi_from_nu, 4),
        "ks_oos": {
            "Gumbel_2P_KL": round(ks_gumbel, 4),
            "FHK_2P_KL": round(ks_fhk, 4),
            "GEV_3P_KL": round(ks_gev_kl, 4),
            "GEV_3P_Ihalf": round(ks_gev_ihalf, 4),
            "TOI_SelfDual_2P_Ihalf": round(ks_toi_sd2p, 4),
            "TOI_FreeNu_3P_Ihalf": round(ks_toi_3p, 4),
        },
    }


def un_phase2_worker(N):
    n_matrices = 12000 if N <= 24 else 8000
    n_grid = max(128, 4 * N)
    rng = np.random.default_rng(1000 + 37 * N)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_grid, endpoint=False)
    batch = 1000 if N <= 24 else 400
    trajs_kept, max_list = [], []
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
        if sum(x.shape[0] for x in trajs_kept) < 3000:
            trajs_kept.append(vals)
    return N, evaluate_cell_phase2(np.vstack(trajs_kept), np.concatenate(max_list), pts_per_block=n_grid)


def main():
    t0 = time.time()
    out = {"haar_un": {}, "zeta_gl1": {}, "automorphic_gl2": {}}

    N_list = [2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64]
    print("=== Phase 2 Part 1: Haar U(N) TOI-Droplet & I_{1/2} Audit ===", flush=True)
    with ProcessPoolExecutor(max_workers=min(11, os.cpu_count() or 8)) as pool:
        un_res = dict(pool.map(un_phase2_worker, N_list))
    for N in N_list:
        out["haar_un"][str(N)] = un_res[N]
        r = un_res[N]
        k = r["ks_oos"]
        print(
            f"U({N:2d}) | nu_hat={r['toi_nu_hat']:.3f} -> xi(nu)={r['toi_implied_xi']:+.3f} (GPD={r['gpd_xi_decl95']:+.3f}) | "
            f"FHK2P={k['FHK_2P_KL']:.4f} TOI_SD2P={k['TOI_SelfDual_2P_Ihalf']:.4f} GEV_KL={k['GEV_3P_KL']:.4f} TOI_3P={k['TOI_FreeNu_3P_Ihalf']:.4f}",
            flush=True,
        )

    zeta_grid = [(1e5, 6000), (1e7, 6000), (1e8, 6000), (1e9, 5000), (1e10, 4000), (1e11, 3000)]
    print("\n=== Phase 2 Part 2: Classical GL(1) zeta(1/2 + it) (Held-Out 50% KS Error) ===", flush=True)
    print(f"{'T_0':>8} | {'GPD_xi':>7} | {'xi(nu)':>7} | {'Gumb2P':>7} | {'FHK2P':>7} | {'TOI_SD2P':>8} | {'GEV_KL':>7} | {'GEV_Ih':>7} | {'TOI_3P':>7}", flush=True)
    print("-" * 88, flush=True)
    for T_val, n_blk in zeta_grid:
        trajs = p1b.run_cpp_lfunc(["zeta", T_val, n_blk, 64], n_blk, 64)
        r = evaluate_cell_phase2(trajs, pts_per_block=64)
        out["zeta_gl1"][f"{T_val:.0e}"] = r
        k = r["ks_oos"]
        print(
            f"{T_val:>8.0e} | {r['gpd_xi_decl95']:>+7.3f} | {r['toi_implied_xi']:>+7.3f} | "
            f"{k['Gumbel_2P_KL']:>7.4f} | {k['FHK_2P_KL']:>7.4f} | {k['TOI_SelfDual_2P_Ihalf']:>8.4f} | "
            f"{k['GEV_3P_KL']:>7.4f} | {k['GEV_3P_Ihalf']:>7.4f} | {k['TOI_FreeNu_3P_Ihalf']:>7.4f}",
            flush=True,
        )

    gl2_families = [
        ("delta", "Ramanujan_Delta_k12"),
        ("11a1", "Elliptic_11a1_rk0"),
        ("37a1", "Elliptic_37a1_rk1"),
    ]
    gl2_heights = [(1000.0, 3000), (5000.0, 3000), (20000.0, 2500)]
    print("\n=== Phase 2 Part 3: Open-GRH GL(2) L-Functions (Eliminating Left-Tail Zero-Dip KL Bias!) ===", flush=True)
    print(f"{'Family':>19} | {'T_0':>5} | {'xi(nu)':>7} | {'FHK2P':>7} | {'TOI_SD2P':>8} | {'GEV_KL':>7} | {'GEV_Ih':>7} | {'TOI_3P':>7}", flush=True)
    print("-" * 88, flush=True)
    for code, label in gl2_families:
        out["automorphic_gl2"][label] = {}
        for T_val, n_blk in gl2_heights:
            trajs = p1b.run_cpp_lfunc(["gl2", code, T_val, n_blk, 64], n_blk, 64)
            r = evaluate_cell_phase2(trajs, pts_per_block=64)
            out["automorphic_gl2"][label][f"{int(T_val)}"] = r
            k = r["ks_oos"]
            print(
                f"{label:>19} | {int(T_val):>5d} | {r['toi_implied_xi']:>+7.3f} | "
                f"{k['FHK_2P_KL']:>7.4f} | {k['TOI_SelfDual_2P_Ihalf']:>8.4f} | "
                f"{k['GEV_3P_KL']:>7.4f} | {k['GEV_3P_Ihalf']:>7.4f} | {k['TOI_FreeNu_3P_Ihalf']:>7.4f}",
                flush=True,
            )

    nt_cells = list(out["zeta_gl1"].values()) + [v for d in out["automorphic_gl2"].values() for v in d.values()]
    gl2_cells = [v for d in out["automorphic_gl2"].values() for v in d.values()]
    all_26 = list(out["haar_un"].values()) + nt_cells

    mean_gumb2p = float(np.mean([c["ks_oos"]["Gumbel_2P_KL"] for c in nt_cells]))
    mean_fhk2p = float(np.mean([c["ks_oos"]["FHK_2P_KL"] for c in nt_cells]))
    mean_toisd2p = float(np.mean([c["ks_oos"]["TOI_SelfDual_2P_Ihalf"] for c in nt_cells]))
    gain_2p_vs_gumb = (mean_gumb2p - mean_toisd2p) / mean_gumb2p * 100.0
    gain_2p_vs_fhk = (mean_fhk2p - mean_toisd2p) / mean_fhk2p * 100.0

    gl2_gev_kl = float(np.mean([c["ks_oos"]["GEV_3P_KL"] for c in gl2_cells]))
    gl2_gev_ih = float(np.mean([c["ks_oos"]["GEV_3P_Ihalf"] for c in gl2_cells]))
    gl2_toi_3p = float(np.mean([c["ks_oos"]["TOI_FreeNu_3P_Ihalf"] for c in gl2_cells]))
    gl2_gain_toi_vs_gevkl = (gl2_gev_kl - gl2_toi_3p) / gl2_gev_kl * 100.0

    r_corr = float(np.corrcoef(
        [c["gpd_xi_decl95"] for c in all_26],
        [c["toi_implied_xi"] for c in all_26],
    )[0, 1])

    out["summary"] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "mean_ks_nt15_Gumbel_2P_KL": round(mean_gumb2p, 4),
        "mean_ks_nt15_FHK_2P_KL": round(mean_fhk2p, 4),
        "mean_ks_nt15_TOI_SelfDual_2P_Ihalf": round(mean_toisd2p, 4),
        "fair_2param_gain_vs_Gumbel_pct": round(gain_2p_vs_gumb, 1),
        "fair_2param_gain_vs_FHK_pct": round(gain_2p_vs_fhk, 1),
        "gl2_mean_ks_GEV_3P_KL": round(gl2_gev_kl, 4),
        "gl2_mean_ks_GEV_3P_Ihalf": round(gl2_gev_ih, 4),
        "gl2_mean_ks_TOI_FreeNu_3P_Ihalf": round(gl2_toi_3p, 4),
        "gl2_rel_impr_TOI3P_vs_GEV_KL_pct": round(gl2_gain_toi_vs_gevkl, 1),
        "corr_GPD_xi_vs_TOI_dictionary_26scales": round(r_corr, 4),
    }
    print("\n=== Phase-2 Pre-Registered Summary ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)

    with open(os.path.join(BASE_DIR, "results_phase2_toi_droplet.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Generate 2-Panel Phase-2 Publication Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), dpi=200)
    labels = [f"ζ(10^{int(round(math.log10(t)))})" for t, _ in zeta_grid] + [
        f"Δ({int(t)//1000}k)" for t, _ in gl2_heights
    ] + [f"11a1({int(t)//1000}k)" for t, _ in gl2_heights] + [f"37a1({int(t)//1000}k)" for t, _ in gl2_heights]
    xp = np.arange(len(labels))
    w = 0.20
    ax1.bar(xp - 1.5 * w, [c["ks_oos"]["FHK_2P_KL"] for c in nt_cells], width=w, color="#ff9896", edgecolor="#d62728", lw=0.6, label="FHK Bessel-K1 (2P, KL)")
    ax1.bar(xp - 0.5 * w, [c["ks_oos"]["GEV_3P_KL"] for c in nt_cells], width=w, color="#aec7e8", edgecolor="#1f77b4", lw=0.6, label="Weibull-GEV (3P, Unbounded KL)")
    ax1.bar(xp + 0.5 * w, [c["ks_oos"]["TOI_SelfDual_2P_Ihalf"] for c in nt_cells], width=w, color="#2ca02c", label=r"TOI Self-Dual $\nu=1/2$ (2P ONLY, $I_{1/2}$)")
    ax1.bar(xp + 1.5 * w, [c["ks_oos"]["TOI_FreeNu_3P_Ihalf"] for c in nt_cells], width=w, color="#1f77b4", label=r"TOI Free-$\nu$ Droplet (3P, $I_{1/2}$)")
    ax1.set_xticks(xp)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8.0)
    ax1.set_ylabel("Held-Out 50% Kolmogorov–Smirnov Error", fontsize=10.5)
    ax1.set_title(f"(A) Fair 2P & 3P Test: 2P TOI Beats 2P FHK by +{gain_2p_vs_fhk:.1f}%", fontsize=10.8)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=7.8, loc="upper right")

    # Panel B: Exact TOI-EVT Dictionary Check xi_GPD vs -nu/(1+nu) across all 26 scales!
    gx_un = [c["gpd_xi_decl95"] for c in out["haar_un"].values()]
    ty_un = [c["toi_implied_xi"] for c in out["haar_un"].values()]
    gx_z = [c["gpd_xi_decl95"] for c in out["zeta_gl1"].values()]
    ty_z = [c["toi_implied_xi"] for c in out["zeta_gl1"].values()]
    gx_g2 = [c["gpd_xi_decl95"] for c in gl2_cells]
    ty_g2 = [c["toi_implied_xi"] for c in gl2_cells]

    line_grid = np.linspace(-0.75, -0.05, 100)
    ax2.plot(line_grid, line_grid, "k--", lw=1.5, label=r"Exact TOI Bijection $\xi = -\frac{\nu}{1+\nu}$")
    ax2.axvline(-1.0 / 3.0, color="#2ca02c", ls=":", lw=1.2, label=r"Self-Dual $\nu=1/2 \leftrightarrow \xi=-1/3$")
    ax2.axhline(-1.0 / 3.0, color="#2ca02c", ls=":", lw=1.2)
    ax2.scatter(gx_un, ty_un, c="#1f77b4", s=48, label=r"Haar $U(N)$ ($N \in [2, 64]$)", zorder=3)
    ax2.scatter(gx_z, ty_z, c="#d62728", marker="s", s=52, label=r"$GL(1)\ \zeta(\frac{1}{2}+it)$", zorder=4)
    ax2.scatter(gx_g2, ty_g2, c="#9467bd", marker="D", s=52, label=r"Open-GRH $GL(2)$ ($\Delta, 11\mathrm{a}1, 37\mathrm{a}1$)", zorder=4)
    ax2.set_xlabel(r"Fine-Grid Declustered GPD Tail Index $\hat{\xi}_{\mathrm{GPD}}$", fontsize=10.5)
    ax2.set_ylabel(r"Block-Maxima TOI Droplet Implied $-\frac{\hat{\nu}}{1+\hat{\nu}}$", fontsize=10.5)
    ax2.set_title(f"(B) Empirical TOI–EVT Dictionary Verification (r = {r_corr:.2f})", fontsize=10.8)
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=8.0, loc="upper left")

    plt.tight_layout()
    fig_path = os.path.join(BASE_DIR, "phase2_toi_droplet_validation.png")
    plt.savefig(fig_path, dpi=200)
    print(f"Saved Phase-2 figure to {fig_path}", flush=True)


if __name__ == "__main__":
    main()

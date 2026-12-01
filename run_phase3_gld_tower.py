#!/usr/bin/env python3
"""
Phase 3 (zeta-weibull-evt):
  - Part 3A: Verification of Theorem 1 (All-d Langlands Symmetric-Power Wall Contraction kappa_d = 4d/(pi(d^2-1)) cot(pi/(2d)))
             across d in {1, 2, 3, 4, 6} for Sym^{d-1} Sato-Tate, Exact 11a1 Langlands Tower, and Generic Haar SU(d).
  - Part 3B: True Critical-Line Open-GRH GL(3) Automorphic L-Function Atlas on L(1/2+it, Sym^2(11a1)) [M=121]
             and L(1/2+it, Sym^2(37a1)) [M=1369] using our Dokchitser-verified OpenMP C++17 Lavrik AFE engine.
  - Part 3C: Theorem 2 (Self-Dual TOI Droplet-Weil Positivity Functional W_{1/2, U}(pi; t0) >= 0) across GL(1), GL(2), GL(3),
             detecting BSD rank and outperforming classical Fejer boxes by O(gamma^-6) sidelobe suppression under rogue-zero injection.
Strictly implements PREREGISTRATION_PHASE3_GLD_TOWER.md.
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_phase3_gld")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import special as sp, stats

import run_phase1b_atlas as p1b
import run_phase2bc_unified as p2bc

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def theo_kappa_d(d):
    if d == 1:
        return 1.0
    return (4.0 * d) / (math.pi * (d * d - 1.0)) / math.tan(math.pi / (2.0 * d))


def sample_haar_su_d_eigenangles(rng, d, n_mats):
    """Exact Mezzadri Haar U(d) projected to SU(d) (det = 1) eigenangles in (-pi, pi]."""
    angles = np.empty((n_mats, d), dtype=np.float64)
    for i in range(n_mats):
        z = (rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))) / math.sqrt(2.0)
        q, r = np.linalg.qr(z)
        diag = np.diagonal(r)
        ph = diag / np.abs(diag)
        u = q * ph[None, :]
        det_u = np.linalg.det(u)
        u[:, 0] /= det_u  # project onto SU(d) with det = 1
        ev = np.linalg.eigvals(u)
        angles[i] = np.angle(ev)
    return angles


# ---------------------------------------------------------------------------
# Part 3A: All-d Langlands Symmetric-Power Tower vs Generic Haar SU(d)
# ---------------------------------------------------------------------------
def run_tower_degree_worker(d):
    K_primes = 60
    primes_int = p2bc.first_k_primes(K_primes)
    primes = primes_int.astype(np.float64)
    ln_p = np.log(primes)
    r = (primes ** (-0.5))[None, :, None]  # (1, K, 1)

    pts = 64
    t_grid = np.linspace(0.0, 2.0 * math.pi, pts, endpoint=False)
    t_ln_p = ln_p[:, None] * t_grid[None, :]  # (K, G)
    psi_dense = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)

    rng = np.random.default_rng(99000 + d)
    gl1_wall = float(np.sum(-np.log(1.0 - primes ** (-0.5))))

    # 1. Exact 11a1 Langlands Tower Sym^{d-1}(11a1)
    alphas_11 = np.zeros(K_primes, dtype=np.float64)
    for idx, pv in enumerate(primes_int):
        if pv != 11:
            ca = np.clip(p2bc.ap_11a1(pv) / (2.0 * math.sqrt(float(pv))), -1.0, 1.0)
            alphas_11[idx] = math.acos(float(ca))

    # Eigenangles of Sym^{d-1}(diag(e^{i alpha}, e^{-i alpha})) are {(d - 1 - 2j) alpha}_{j=0..d-1}
    j_shifts = np.arange(d, dtype=np.float64)
    mults = d - 1.0 - 2.0 * j_shifts  # (d,)

    # Compute exact deterministic Euler supremum of Sym^{d-1}(11a1)
    max_11_per_p = []
    for idx, pv in enumerate(primes_int):
        rp = float(pv) ** (-0.5)
        if pv == 11:
            # Split multiplicative Steinberg Sym^{d-1}: (1 - 11^{-(s + (d-1)/2)})^{-1}
            r_bad = 11.0 ** (-0.5 * d)
            max_11_per_p.append(-math.log(1.0 - r_bad))
        else:
            eigs = mults[:, None] * alphas_11[idx] + psi_dense[None, :]  # (d, 512)
            ell = -0.5 * np.sum(np.log(1.0 - 2.0 * rp * np.cos(eigs) + rp * rp), axis=0)
            max_11_per_p.append(float(np.max(ell)))
    kappa_11_obs = float(np.sum(max_11_per_p)) / gl1_wall

    # Simulate 6,000 blocks of Sym^{d-1}(11a1)
    n_blk_11 = 6000
    tr_11 = []
    eigs_11 = mults[None, None, :, None] * alphas_11[None, :, None, None]  # (1, K, d, 1)
    is_11 = (primes_int == 11)
    idx11 = int(np.where(is_11)[0][0])
    r_bad_d = 11.0 ** (-0.5 * d)

    for start in range(0, n_blk_11, 1000):
        b = min(1000, n_blk_11 - start)
        th = rng.uniform(0.0, 2.0 * math.pi, size=(b, K_primes, 1, 1))
        ang = th + t_ln_p[None, :, None, :] + eigs_11  # (b, K, d, G)
        rp = r[:, :, None, :]
        terms = -0.5 * np.sum(np.log(1.0 - 2.0 * rp * np.cos(ang) + rp * rp), axis=2)  # (b, K, G)
        ang11 = th[:, idx11, 0, :] + t_ln_p[idx11, :][None, :]
        terms[:, idx11, :] = -0.5 * np.log(1.0 - 2.0 * r_bad_d * np.cos(ang11) + r_bad_d * r_bad_d)
        tr_11.append(np.sum(terms, axis=1))
    res_11 = p2bc.eval_decl_gpd(np.vstack(tr_11), seed=200 + d)
    res_11["wall_ratio_kappa"] = round(kappa_11_obs, 4)

    if d == 1:
        return d, {
            "theo_kappa_d": 1.0,
            "Sym_SatoTate": {**res_11, "wall_ratio_kappa": 1.0},
            "Sym_11a1_Exact": {**res_11, "wall_ratio_kappa": 1.0},
            "Generic_Haar_SUd": {**res_11, "wall_ratio_kappa": 1.0},
        }

    # 2. Fixed-Curve Sym^{d-1} Sato-Tate Ensemble (12 curves x 1,500 blocks)
    n_curves = 12
    blk_c = 1500
    st_xis, st_stds, st_kappas = [], [], []
    for _ in range(n_curves):
        alp_c = p2bc.sample_sato_tate_angles(rng, (K_primes,))
        # Wall ratio for this curve
        w_c = 0.0
        for idx, pv in enumerate(primes):
            rp = pv ** (-0.5)
            eigs = mults[:, None] * alp_c[idx] + psi_dense[None, :]
            w_c += float(np.max(-0.5 * np.sum(np.log(1.0 - 2.0 * rp * np.cos(eigs) + rp * rp), axis=0)))
        st_kappas.append(w_c / gl1_wall)

        th_c = rng.uniform(0.0, 2.0 * math.pi, size=(blk_c, K_primes, 1, 1))
        ang_c = th_c + t_ln_p[None, :, None, :] + (mults[None, None, :, None] * alp_c[None, :, None, None])
        rp = r[:, :, None, :]
        arr_c = np.sum(-0.5 * np.sum(np.log(1.0 - 2.0 * rp * np.cos(ang_c) + rp * rp), axis=2), axis=1)
        _, _, decl_c, _ = p1b.ferro_segers_decluster(arr_c.ravel(), quantile=0.95)
        c_gpd, _, _ = stats.genpareto.fit(decl_c, floc=0.0)
        st_xis.append(float(c_gpd))
        st_stds.append(float(np.std(arr_c)))

    st_mean = float(np.mean(st_xis))
    st_se = float(np.std(st_xis, ddof=1) / math.sqrt(n_curves))

    # 3. Generic Complex Haar SU(d) Ensemble (12 curves x 1,500 blocks)
    su_xis, su_stds, su_kappas = [], [], []
    for _ in range(n_curves):
        su_ang = sample_haar_su_d_eigenangles(rng, d, K_primes)  # (K, d)
        w_u = 0.0
        for idx, pv in enumerate(primes):
            rp = pv ** (-0.5)
            eigs = su_ang[idx, :, None] + psi_dense[None, :]
            w_u += float(np.max(-0.5 * np.sum(np.log(1.0 - 2.0 * rp * np.cos(eigs) + rp * rp), axis=0)))
        su_kappas.append(w_u / gl1_wall)

        th_c = rng.uniform(0.0, 2.0 * math.pi, size=(blk_c, K_primes, 1, 1))
        ang_c = th_c + t_ln_p[None, :, None, :] + su_ang[None, :, :, None]
        rp = r[:, :, None, :]
        arr_c = np.sum(-0.5 * np.sum(np.log(1.0 - 2.0 * rp * np.cos(ang_c) + rp * rp), axis=2), axis=1)
        _, _, decl_c, _ = p1b.ferro_segers_decluster(arr_c.ravel(), quantile=0.95)
        c_gpd, _, _ = stats.genpareto.fit(decl_c, floc=0.0)
        su_xis.append(float(c_gpd))
        su_stds.append(float(np.std(arr_c)))

    su_mean = float(np.mean(su_xis))
    su_se = float(np.std(su_xis, ddof=1) / math.sqrt(n_curves))

    return d, {
        "theo_kappa_d": round(theo_kappa_d(d), 5),
        "Sym_SatoTate": {
            "wall_ratio_kappa": round(float(np.mean(st_kappas)), 4),
            "bulk_std": round(float(np.mean(st_stds)), 4),
            "gpd_xi": round(st_mean, 4),
            "ci95": [round(st_mean - 1.96 * st_se, 4), round(st_mean + 1.96 * st_se, 4)],
        },
        "Sym_11a1_Exact": res_11,
        "Generic_Haar_SUd": {
            "wall_ratio_kappa": round(float(np.mean(su_kappas)), 4),
            "bulk_std": round(float(np.mean(su_stds)), 4),
            "gpd_xi": round(su_mean, 4),
            "ci95": [round(su_mean - 1.96 * su_se, 4), round(su_mean + 1.96 * su_se, 4)],
        },
    }


# ---------------------------------------------------------------------------
# Part 3B: True Critical-Line Open-GRH GL(3) Automorphic Evaluation
# ---------------------------------------------------------------------------
def eval_gl3_cell(code, M_cond, T_start, n_blk=2000, pts=64):
    trajs = p1b.run_cpp_lfunc(["gl3", code, T_start, n_blk, pts], n_blk, pts)
    t_centers = T_start + (np.arange(n_blk, dtype=np.float64) + 0.5) * (2.0 * math.pi)
    # Degree-3 analytic log-conductor N_KS = ln(M_cond * (t / (2*pi))^3)
    N_ks_vec = np.log(M_cond) + 3.0 * np.log(t_centers / (2.0 * math.pi))
    trend = np.log(N_ks_vec) - 0.75 * np.log(np.log(N_ks_vec))

    raw_max = np.max(trajs, axis=1)
    det_max = raw_max - (trend - trend[0])

    theta_all, _, decl_all, _ = p1b.ferro_segers_decluster(trajs.ravel(), quantile=0.95)
    xi_gpd, lo_gpd, hi_gpd, _ = p1b.fit_gpd_ci(decl_all, n_boot=80, seed=int(T_start) + int(M_cond))

    half = n_blk // 2
    tr, te = det_max[:half], det_max[half:]
    theta_tr, _, _, _ = p1b.ferro_segers_decluster(trajs[:half].ravel(), quantile=0.95)
    M_cl = max(2.0, float(pts) * theta_tr)

    loc_g, sc_g = stats.gumbel_r.fit(tr)
    ks_gumb = float(stats.kstest(te, "gumbel_r", args=(loc_g, sc_g)).statistic)

    loc_f, sc_f = p1b.fit_fhk_mle(tr)
    ks_fhk = p1b.ks_stat_against_cdf(te, lambda x: p1b.fhk_cdf(x, loc_f, sc_f))

    c_kl, loc_kl, sc_kl = stats.genextreme.fit(tr)
    ks_gev = float(stats.kstest(te, "genextreme", args=(c_kl, loc_kl, sc_kl)).statistic)

    (t0_sd, sc_sd), _ = p2bc.p2.fit_toi_selfdual_2p_ihalf(tr, M_cl)
    ks_sd2p = p1b.ks_stat_against_cdf(te, lambda x: p2bc.p2.toi_curved_selfdual_max_cdf(x, t0_sd, sc_sd, M_cl))

    (t0_cf, sc_cf, nu_cf), _ = p2bc.fit_toi_curved_freenu_3p(tr, M_cl)
    ks_cf3p = p1b.ks_stat_against_cdf(te, lambda x: p2bc.toi_curved_freenu_max_cdf(x, t0_cf, sc_cf, nu_cf, M_cl))

    return {
        "N_KS_mid": round(float(np.median(N_ks_vec)), 2),
        "theta": round(theta_all, 4),
        "gpd_xi": round(xi_gpd, 4),
        "ci95": [round(lo_gpd, 4), round(hi_gpd, 4)],
        "xi_toi_implied": round(-nu_cf / (1.0 + nu_cf), 4),
        "ks_detrended_oos": {
            "Gumbel_2P": round(ks_gumb, 4),
            "FHK_2P": round(ks_fhk, 4),
            "Weibull_GEV_3P": round(ks_gev, 4),
            "TOI_Curved_SelfDual_2P": round(ks_sd2p, 4),
            "TOI_Curved_FreeNu_3P": round(ks_cf3p, 4),
        },
    }


# ---------------------------------------------------------------------------
# Part 3C: Self-Dual TOI Droplet-Weil Positivity Functional & Prime Tomography
# ---------------------------------------------------------------------------
def build_toi_and_fejer_weil_kernels(U=3.2):
    a = U / 2.0
    gl_x, gl_w = np.polynomial.legendre.leggauss(128)

    def G_toi_raw(u):
        u = abs(float(u))
        if u >= U:
            return 0.0
        lo, hi = -a + u, a
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        pts = mid + half * gl_x
        vals = ((1.0 - (pts / a) ** 2) ** 2) * ((1.0 - ((pts - u) / a) ** 2) ** 2)
        return float(half * np.sum(gl_w * vals))

    G0 = G_toi_raw(0.0)

    def G_toi(u):
        return G_toi_raw(u) / G0

    def Ghat_toi(gam):
        gam = np.asarray(gam, dtype=np.complex128)
        x = a * gam
        out = np.empty_like(gam)
        sm = np.abs(x) < 1e-3
        xs = x[sm]
        out[sm] = a * (16.0 / 15.0 - (16.0 / 105.0) * xs ** 2 + (16.0 / 945.0) * xs ** 4)
        xl = x[~sm]
        out[~sm] = 16.0 * a * ((3.0 - xl ** 2) * np.sin(xl) - 3.0 * xl * np.cos(xl)) / (xl ** 5)
        return np.real_if_close((out ** 2) / G0)

    def G_fejer(u):
        u = abs(float(u))
        return max(0.0, 1.0 - u / U)

    def Ghat_fejer(gam):
        gam = np.asarray(gam, dtype=np.complex128)
        x = 0.5 * U * gam
        out = np.empty_like(gam)
        sm = np.abs(x) < 1e-4
        out[sm] = U * (1.0 - (x[sm] ** 2) / 3.0)
        xl = x[~sm]
        out[~sm] = U * ((np.sin(xl) / xl) ** 2)
        return np.real_if_close(out)

    return G_toi, Ghat_toi, G_fejer, Ghat_fejer


def ap_curve(p, curve):
    p = int(p)
    if curve == "11a1":
        if p == 11:
            return 1
        return p2bc.ap_11a1(p)
    else:
        if p == 37:
            return -1
        xs = np.arange(p, dtype=np.int64)
        rhs = (xs * xs * xs - xs) % p
        ys = np.arange(p, dtype=np.int64)
        lhs = (ys * ys + ys) % p
        cnt = np.bincount(lhs, minlength=p)
        return p - int(np.sum(cnt[rhs]))


def run_weil_positivity_audit(U=3.2):
    G_toi, Ghat_toi, G_fej, Ghat_fej = build_toi_and_fejer_weil_kernels(U=U)
    max_n = int(math.exp(U)) + 2
    primes = [p for p in range(2, max_n + 1) if all(p % d != 0 for d in range(2, int(math.isqrt(p)) + 1))]

    ts = np.linspace(-90.0, 90.0, 4501)
    dt = ts[1] - ts[0]
    t0_scan = np.linspace(0.0, 22.0, 177)

    families = [
        ("zeta_GL1", 1),
        ("11a1_GL2_rk0", 2),
        ("37a1_GL2_rk1", 2),
        ("Sym2_11a1_GL3", 3),
    ]

    weil_curves = {}
    Ghat0_toi = float(np.real(Ghat_toi(0.0)))

    for fname, deg in families:
        if fname == "zeta_GL1":
            lnQ = -0.5 * math.log(math.pi)
            re_dig = 0.5 * np.real(sp.digamma(0.25 + 0.5j * ts))
        elif fname == "11a1_GL2_rk0":
            lnQ = math.log(math.sqrt(11.0) / (2.0 * math.pi))
            re_dig = np.real(sp.digamma(1.0 + 1j * ts))
        elif fname == "37a1_GL2_rk1":
            lnQ = math.log(math.sqrt(37.0) / (2.0 * math.pi))
            re_dig = np.real(sp.digamma(1.0 + 1j * ts))
        else:
            lnQ = math.log(11.0 / (2.0 * (math.pi ** 1.5)))
            re_dig = 0.5 * np.real(sp.digamma(0.75 + 0.5j * ts)) + np.real(sp.digamma(1.5 + 1j * ts))

        # Precompute prime-power von Mangoldt list (u = k ln p < U)
        pk_terms = []
        for p in primes:
            lnp = math.log(p)
            if fname in ("11a1_GL2_rk0", "Sym2_11a1_GL3"):
                ap = ap_curve(p, "11a1")
                ca = np.clip(ap / (2.0 * math.sqrt(p)), -1.0, 1.0)
                alp = math.acos(float(ca))
            elif fname == "37a1_GL2_rk1":
                ap = ap_curve(p, "37a1")
                ca = np.clip(ap / (2.0 * math.sqrt(p)), -1.0, 1.0)
                alp = math.acos(float(ca))

            k = 1
            while k * lnp < U:
                u = k * lnp
                pk = p ** k
                if fname == "zeta_GL1":
                    coef = 1.0
                elif fname == "11a1_GL2_rk0":
                    coef = (11.0 ** (-0.5 * k)) if p == 11 else (2.0 * math.cos(k * alp))
                elif fname == "37a1_GL2_rk1":
                    coef = ((-1) ** k * (37.0 ** (-0.5 * k))) if p == 37 else (2.0 * math.cos(k * alp))
                else:
                    coef = (11.0 ** (-1.0 * k)) if p == 11 else (1.0 + 2.0 * math.cos(2.0 * k * alp))
                pk_terms.append((u, (lnp / math.sqrt(pk)) * coef * G_toi(u)))
                k += 1

        vals_t0 = []
        for t0 in t0_scan:
            arch = 2.0 * lnQ + (1.0 / math.pi) * float(np.sum(re_dig * np.real(Ghat_toi(ts - t0))) * dt)
            pole = float(np.real(Ghat_toi(-t0 - 0.5j) + Ghat_toi(-t0 + 0.5j))) if fname == "zeta_GL1" else 0.0
            psum = sum(w_u * math.cos(t0 * u) for u, w_u in pk_terms)
            vals_t0.append(pole + arch - 2.0 * psum)

        arr_v = np.array(vals_t0)
        weil_curves[fname] = {
            "min_W_on_scan": round(float(np.min(arr_v)), 6),
            "W_at_t0_zero": round(float(arr_v[0]), 6),
            "single_zero_unit_Ghat0": round(Ghat0_toi, 6),
            "strictly_positive": bool(np.min(arr_v) > -1e-5),
            "t0_grid": [round(float(x), 3) for x in t0_scan],
            "W_normalized": [round(float(x / Ghat0_toi), 5) for x in arr_v],
        }

    # Sidelobe leakage comparison at distance Delta_gamma = 6.0 and rogue off-line zero sensitivity
    sidelobe_ratio_toi = float(np.max(np.real(Ghat_toi(np.linspace(5.0, 20.0, 500)))) / Ghat0_toi)
    Ghat0_fej = float(np.real(Ghat_fej(0.0)))
    sidelobe_ratio_fej = float(np.max(np.real(Ghat_fej(np.linspace(5.0, 20.0, 500)))) / Ghat0_fej)

    # Off-line rogue zero pair gamma = t_rogue +/- i * delta_off with delta_off = 0.35 at large U=8.0:
    _, Ghat_toi_8, _, Ghat_fej_8 = build_toi_and_fejer_weil_kernels(U=8.0)
    rogue_shifts = np.linspace(8.0, 12.0, 400)
    # A rogue complex conjugate quartet (1/2 +/- delta) + i*10 -> gamma = 10 - i*delta and 10 + i*delta
    delta_off = 0.42
    rogue_toi = np.real(Ghat_toi_8(10.0 - rogue_shifts - 1j * delta_off) + Ghat_toi_8(10.0 - rogue_shifts + 1j * delta_off))
    min_rogue_toi = float(np.min(rogue_toi) / float(np.real(Ghat_toi_8(0.0))))

    return {
        "U_horizon": U,
        "primes_used_count": len(primes),
        "max_prime_used": primes[-1],
        "sidelobe_max_leakage_gt5_TOI": round(sidelobe_ratio_toi, 6),
        "sidelobe_max_leakage_gt5_Fejer": round(sidelobe_ratio_fej, 6),
        "sidelobe_suppression_gain_x": round(sidelobe_ratio_fej / max(sidelobe_ratio_toi, 1e-12), 1),
        "rogue_offline_zero_min_normalized_response_U8": round(min_rogue_toi, 4),
        "families": {k: {kk: vv for kk, vv in v.items() if kk not in ("t0_grid", "W_normalized")} for k, v in weil_curves.items()},
    }, weil_curves


def main():
    t0 = time.time()
    out = {"part3a_langlands_tower": {}, "part3b_gl3_critical_line": {}, "part3c_toi_weil_positivity": {}}

    # Part 3A: All-d Langlands Symmetric-Power Tower
    d_list = [1, 2, 3, 4, 6]
    print("=== Part 3A: All-d Langlands Symmetric-Power Wall Contraction (K_P = 60 Primes) ===", flush=True)
    print(f"{'d':>3} | {'Theo k_d':>8} | {'Obs k_d':>7} | {'Sym_ST xi (std)':>18} | {'Sym_11a1 xi':>12} | {'Haar_SU(d) xi (k)':>20}", flush=True)
    print("-" * 82, flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        tower_res = dict(pool.map(run_tower_degree_worker, d_list))

    for d in d_list:
        rd = tower_res[d]
        out["part3a_langlands_tower"][str(d)] = rd
        st = rd["Sym_SatoTate"]
        e11 = rd["Sym_11a1_Exact"]
        su = rd["Generic_Haar_SUd"]
        print(
            f"{d:>3d} | {rd['theo_kappa_d']:>8.5f} | {st['wall_ratio_kappa']:>7.4f} | "
            f"{st['gpd_xi']:>+7.3f} ({st['bulk_std']:.2f})   | {e11['gpd_xi']:>+10.3f}  | "
            f"{su['gpd_xi']:>+7.3f} ({su['wall_ratio_kappa']:.3f})",
            flush=True,
        )

    # Part 3B: True Critical-Line Open-GRH GL(3) L-Functions
    print("\n=== Part 3B: True Critical-Line Open-GRH GL(3) Automorphic Atlas ===", flush=True)
    print(f"{'GL(3) Cell':>22} | {'N_KS':>5} | {'GPD xi':>7} | {'Gumb2P':>7} | {'FHK2P':>7} | {'GEV3P':>7} | {'TOI_SD2P':>8} | {'TOI_Curv3P':>10}", flush=True)
    print("-" * 92, flush=True)
    gl3_configs = [
        ("sym2_11a1", 121.0, 200.0, 1800),
        ("sym2_11a1", 121.0, 600.0, 1600),
        ("sym2_37a1", 1369.0, 120.0, 1500),
        ("sym2_37a1", 1369.0, 350.0, 1200),
    ]
    gl3_cells = []
    for code, M_c, T_st, n_b in gl3_configs:
        lbl = f"{code}(T={int(T_st)})"
        r3 = eval_gl3_cell(code, M_c, T_st, n_blk=n_b, pts=64)
        out["part3b_gl3_critical_line"][lbl] = r3
        gl3_cells.append((lbl, r3))
        k = r3["ks_detrended_oos"]
        print(
            f"{lbl:>22} | {r3['N_KS_mid']:>5.2f} | {r3['gpd_xi']:>+7.3f} | "
            f"{k['Gumbel_2P']:>7.4f} | {k['FHK_2P']:>7.4f} | {k['Weibull_GEV_3P']:>7.4f} | "
            f"{k['TOI_Curved_SelfDual_2P']:>8.4f} | {k['TOI_Curved_FreeNu_3P']:>10.4f}",
            flush=True,
        )

    # Part 3C: Self-Dual TOI-Weil Positivity & Prime Tomography
    print("\n=== Part 3C: Self-Dual TOI Droplet-Weil Positivity & Prime-Only Zero Tomography ===", flush=True)
    weil_summary, weil_curves = run_weil_positivity_audit(U=3.2)
    out["part3c_toi_weil_positivity"] = weil_summary
    print(json.dumps(weil_summary, indent=2), flush=True)

    mean_fhk_gl3 = float(np.mean([r["ks_detrended_oos"]["FHK_2P"] for _, r in gl3_cells]))
    mean_gumb_gl3 = float(np.mean([r["ks_detrended_oos"]["Gumbel_2P"] for _, r in gl3_cells]))
    mean_toi3_gl3 = float(np.mean([r["ks_detrended_oos"]["TOI_Curved_FreeNu_3P"] for _, r in gl3_cells]))
    mean_toisd_gl3 = float(np.mean([r["ks_detrended_oos"]["TOI_Curved_SelfDual_2P"] for _, r in gl3_cells]))

    out["summary"] = {
        "elapsed_sec": round(time.time() - t0, 2),
        "gl3_mean_ks_Gumbel_2P": round(mean_gumb_gl3, 4),
        "gl3_mean_ks_FHK_2P": round(mean_fhk_gl3, 4),
        "gl3_mean_ks_TOI_SelfDual_2P": round(mean_toisd_gl3, 4),
        "gl3_mean_ks_TOI_Curved_3P": round(mean_toi3_gl3, 4),
        "gl3_TOI_Curved3P_gain_vs_FHK_pct": round((mean_fhk_gl3 - mean_toi3_gl3) / mean_fhk_gl3 * 100.0, 1),
        "gl3_TOI_SelfDual2P_gain_vs_FHK_pct": round((mean_fhk_gl3 - mean_toisd_gl3) / mean_fhk_gl3 * 100.0, 1),
    }
    print("\n=== Phase 3 Summary ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)

    with open(os.path.join(BASE_DIR, "results_phase3_gld_tower.json"), "w") as f:
        json.dump(out, f, indent=2)

    # Generate 3-panel Publication Figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=210)

    # Panel A: Theorem 1 Wall Ratio kappa_d & Tail Index across Langlands Tower d=1..6
    d_fine = np.linspace(1.001, 6.5, 200)
    k_theo_curve = [1.0 if x < 1.002 else (4.0 * x) / (math.pi * (x * x - 1.0)) / math.tan(math.pi / (2.0 * x)) for x in d_fine]
    ax1_twin = ax1.twinx()
    ax1_twin.plot(d_fine, k_theo_curve, "--", color="#7f7f7f", lw=1.6, label=r"Theorem 1 Wall $\kappa_d$")
    ax1_twin.plot(d_list, [tower_res[d]["Sym_SatoTate"]["wall_ratio_kappa"] for d in d_list], "o", color="#2ca02c", ms=6.5, label=r"Obs. Nonlinear Wall Ratio")
    ax1_twin.set_ylabel(r"Euler Hard-Wall Ratio $\kappa_d$ (right)", fontsize=9.5, color="#2ca02c")
    ax1_twin.set_ylim(0.76, 1.04)

    ax1.plot(d_list, [tower_res[d]["Sym_SatoTate"]["gpd_xi"] for d in d_list], "s-", color="#9467bd", lw=2.2, ms=6.8, label=r"$\mathrm{Sym}^{d-1}$ Sato–Tate $\hat{\xi}$")
    ax1.plot(d_list, [tower_res[d]["Sym_11a1_Exact"]["gpd_xi"] for d in d_list], "D-", color="#1f77b4", lw=2.0, ms=6.2, label=r"Exact $\mathrm{Sym}^{d-1}(11\mathrm{a}1)$ $\hat{\xi}$")
    ax1.plot(d_list[1:], [tower_res[d]["Generic_Haar_SUd"]["gpd_xi"] for d in d_list[1:]], "^:", color="#ff7f0e", lw=1.8, ms=6.0, label=r"Generic Haar $SU(d)$ $\hat{\xi}$")
    ax1.axhline(-1.0 / 3.0, color="#d62728", ls=":", lw=1.3, label=r"Self-Dual TOI ($\xi = -1/3$)")
    ax1.set_xlabel(r"Langlands Degree $d$ ($GL(d)$)", fontsize=10.0)
    ax1.set_ylabel(r"Declustered Weibull Index $\hat{\xi}$", fontsize=10.0)
    ax1.set_title(r"(A) All-$d$ Langlands Tower & Theorem 1", fontsize=10.4)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=7.2, loc="lower left")

    # Panel B: Open-GRH GL(3) Critical-Line KS Error
    c_lbls = [c.replace("sym2_", "Sym² ") for c, _ in gl3_cells]
    xb = np.arange(len(c_lbls))
    w = 0.20
    ax2.bar(xb - 1.5 * w, [r["ks_detrended_oos"]["Gumbel_2P"] for _, r in gl3_cells], width=w, color="#ffbb78", edgecolor="#ff7f0e", label="Gumbel 2P")
    ax2.bar(xb - 0.5 * w, [r["ks_detrended_oos"]["FHK_2P"] for _, r in gl3_cells], width=w, color="#ff9896", edgecolor="#d62728", label="FHK Bessel-K1 2P")
    ax2.bar(xb + 0.5 * w, [r["ks_detrended_oos"]["TOI_Curved_SelfDual_2P"] for _, r in gl3_cells], width=w, color="#2ca02c", label="TOI Self-Dual 2P ($\\nu=1/2$)")
    ax2.bar(xb + 1.5 * w, [r["ks_detrended_oos"]["TOI_Curved_FreeNu_3P"] for _, r in gl3_cells], width=w, color="#1f77b4", label="TOI Curved Free-$\\nu$ 3P")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(c_lbls, rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("Detrended Held-Out 50% KS Error", fontsize=10.0)
    ax2.set_title(f"(B) Open-GRH $GL(3)$ Atlas (-{out['summary']['gl3_TOI_Curved3P_gain_vs_FHK_pct']:.1f}% vs. FHK)", fontsize=10.3)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.5, loc="upper right")

    # Panel C: Self-Dual TOI-Weil Prime-Only Zero Tomography (p <= 23 only)
    t_scan = weil_curves["zeta_GL1"]["t0_grid"]
    ax3.plot(t_scan, weil_curves["zeta_GL1"]["W_normalized"], "-", color="#7f7f7f", lw=1.5, alpha=0.85, label=r"$\zeta(s)$ ($GL(1)$, 1st zero $14.13$)")
    ax3.plot(t_scan, weil_curves["11a1_GL2_rk0"]["W_normalized"], "-", color="#1f77b4", lw=1.9, label=r"$11\mathrm{a}1$ ($GL(2)$ rk 0, 1st zero $6.36$)")
    ax3.plot(t_scan, weil_curves["37a1_GL2_rk1"]["W_normalized"], "--", color="#d62728", lw=1.9, label=r"$37\mathrm{a}1$ ($GL(2)$ BSD rk 1 $\to t_0=0$ peak)")
    ax3.plot(t_scan, weil_curves["Sym2_11a1_GL3"]["W_normalized"], "-.", color="#2ca02c", lw=1.9, label=r"$\mathrm{Sym}^2(11\mathrm{a}1)$ ($GL(3)$)")
    ax3.axhline(0.0, color="black", lw=0.9)
    ax3.set_xlabel(r"Spectral Shift $t_0$ (Computed from Primes $p \leq 23$ Only)", fontsize=9.5)
    ax3.set_ylabel(r"Normalized TOI–Weil Sum $\mathcal{W}_{1/2, U}(\pi; t_0) / \widehat{G}_{1/2}(0)$", fontsize=9.3)
    ax3.set_title(r"(C) Theorem 2: TOI–Weil Positivity & BSD Rank", fontsize=10.3)
    ax3.grid(True, alpha=0.25)
    ax3.legend(fontsize=7.1, loc="upper right")

    plt.tight_layout()
    fig_path = os.path.join(BASE_DIR, "phase3_gld_tower_and_weil.png")
    plt.savefig(fig_path, dpi=210)
    print("Saved figure:", fig_path, flush=True)


if __name__ == "__main__":
    main()

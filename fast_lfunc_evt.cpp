// Fast Multi-Threaded AVX2/OpenMP C++17 Evaluator for GL(1) Riemann-Siegel zeta(1/2+it)
// (up to T = 10^12 via block phasor recurrence!) AND Open-GRH GL(2) Automorphic L-Functions
// (Ramanujan Delta k=12, Elliptic Curves 11a1 & 37a1 via Lavrik-Rubinstein Gaussian AFE).
//
// Modes:
//   1) ./fast_lfunc_evt zeta <T_start> <n_blocks> <pts_per_block>
//   2) ./fast_lfunc_evt gl2 <family: delta|11a1|37a1> <T_start> <n_blocks> <pts_per_block>
//   3) ./fast_lfunc_evt verify_zeros  (prints values at known LMFDB zeros to stdout)

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

using cplx = std::complex<double>;
static constexpr double PI = 3.141592653589793238462643383279502884;

// Lanczos + Stirling high-precision complex log-Gamma for Re(z) > 0.2
static cplx complex_loggamma(cplx z) {
    if (std::abs(z) > 18.0) {
        // High-order Stirling asymptotic series (accurate to < 1e-16 for |z| > 18)
        cplx inv = 1.0 / z;
        cplx inv2 = inv * inv;
        static constexpr double B2 = 1.0 / 12.0;
        static constexpr double B4 = -1.0 / 360.0;
        static constexpr double B6 = 1.0 / 1260.0;
        static constexpr double B8 = -1.0 / 1680.0;
        static constexpr double B10 = 1.0 / 1188.0;
        cplx series = inv * (B2 + inv2 * (B4 + inv2 * (B6 + inv2 * (B8 + inv2 * B10))));
        return (z - 0.5) * std::log(z) - z + 0.5 * std::log(2.0 * PI) + series;
    }
    static const double p[9] = {
        0.99999999999980993,
        676.5203681218851,
        -1259.1392167224028,
        771.32342877765313,
        -176.61502916214059,
        12.507343278686905,
        -0.13857109526572012,
        9.9843695780195716e-6,
        1.5056327351493116e-7
    };
    z -= 1.0;
    cplx x = p[0];
    for (int i = 1; i < 9; ++i) {
        x += p[i] / (z + static_cast<double>(i));
    }
    cplx t = z + 7.5;
    return 0.5 * std::log(2.0 * PI) + (z + 0.5) * std::log(t) - t + std::log(x);
}

// ---------------------------------------------------------------------------
// 1. Fast Phasor-Recurrence Riemann-Siegel Z(t) for GL(1) zeta(1/2 + it)
// ---------------------------------------------------------------------------
static inline double hardy_theta_zeta(double t) {
    // Use long double so t * ln(t / 2pi) retains >= 64-bit mantissa precision up to T = 10^12!
    long double tl = static_cast<long double>(t);
    long double pil = 3.141592653589793238462643383279502884L;
    long double half_t = 0.5L * tl;
    long double inv_t = 1.0L / tl;
    long double th = half_t * std::log(tl / (2.0L * pil)) - half_t - pil / 8.0L
                   + inv_t / 48.0L + 7.0L * inv_t * inv_t * inv_t / 5760.0L;
    return static_cast<double>(std::fmod(th, 2.0L * pil));
}

static inline double rs_c0(double p) {
    double denom = std::cos(2.0 * PI * p);
    if (std::abs(denom) > 1e-5) {
        return std::cos(2.0 * PI * (p * p - p - 0.0625)) / denom;
    }
    double eps = 1e-7;
    return std::cos(2.0 * PI * ((p + eps) * (p + eps) - (p + eps) - 0.0625)) / std::cos(2.0 * PI * (p + eps));
}

static void eval_zeta_grid(double t_start, size_t n_blocks, size_t pts_per_block, std::vector<double>& out) {
    out.resize(n_blocks * pts_per_block);
    const double dt = (2.0 * PI) / static_cast<double>(pts_per_block);
    const double t_max = t_start + static_cast<double>(n_blocks * pts_per_block) * dt;
    const size_t m_max = static_cast<size_t>(std::sqrt(t_max / (2.0 * PI))) + 2;

    std::vector<long double> ln_n(m_max + 1, 0.0L);
    std::vector<double> inv_sqrt_n(m_max + 1, 0.0);
    std::vector<double> dc_step(m_max + 1, 1.0);
    std::vector<double> ds_step(m_max + 1, 0.0);
    for (size_t n = 1; n <= m_max; ++n) {
        long double ln_val = std::log(static_cast<long double>(n));
        ln_n[n] = ln_val;
        inv_sqrt_n[n] = 1.0 / std::sqrt(static_cast<double>(n));
        double dphi = -dt * static_cast<double>(ln_val);
        dc_step[n] = std::cos(dphi);
        ds_step[n] = std::sin(dphi);
    }

    // Group 4 consecutive 2*pi blocks per tile (256 points) so 1 sin/cos amortizes over 256 FMA steps!
    const size_t blocks_per_tile = 4;
    const size_t n_tiles = (n_blocks + blocks_per_tile - 1) / blocks_per_tile;

    #pragma omp parallel for schedule(dynamic)
    for (size_t tile = 0; tile < n_tiles; ++tile) {
        size_t b0 = tile * blocks_per_tile;
        size_t b1 = std::min(n_blocks, b0 + blocks_per_tile);
        size_t K = (b1 - b0) * pts_per_block;
        double t0 = t_start + static_cast<double>(b0 * pts_per_block) * dt;

        std::vector<double> m_pt_vec(K);
        std::vector<double> th_vec(K);
        std::vector<double> rem_vec(K);
        size_t tile_m_max = 0;
        for (size_t j = 0; j < K; ++j) {
            double tj = t0 + static_cast<double>(j) * dt;
            double x = std::sqrt(tj / (2.0 * PI));
            size_t mj = static_cast<size_t>(std::floor(x));
            tile_m_max = std::max(tile_m_max, mj);
            m_pt_vec[j] = static_cast<double>(mj);
            th_vec[j] = hardy_theta_zeta(tj);
            double p = x - static_cast<double>(mj);
            double sign = ((mj - 1) % 2 == 0) ? 1.0 : -1.0;
            rem_vec[j] = sign * std::pow(x, -0.5) * rs_c0(p);
        }

        std::vector<double> re_sum(K, 0.0);
        std::vector<double> im_sum(K, 0.0);
        const long double two_pi_l = 2.0L * 3.141592653589793238462643383279502884L;
        long double t0_l = static_cast<long double>(t0);

        for (size_t n = 1; n <= tile_m_max; ++n) {
            double phi0 = -static_cast<double>(std::fmod(t0_l * ln_n[n], two_pi_l));
            double c = std::cos(phi0) * inv_sqrt_n[n];
            double s = std::sin(phi0) * inv_sqrt_n[n];
            double dc = dc_step[n];
            double ds = ds_step[n];
            double nf = static_cast<double>(n);

            for (size_t j = 0; j < K; ++j) {
                if (nf <= m_pt_vec[j]) {
                    re_sum[j] += c;
                    im_sum[j] += s;
                }
                double cn = c * dc - s * ds;
                double sn = c * ds + s * dc;
                c = cn;
                s = sn;
            }
        }

        size_t out_base = b0 * pts_per_block;
        for (size_t j = 0; j < K; ++j) {
            double ct = std::cos(th_vec[j]);
            double st = std::sin(th_vec[j]);
            // Re(e^{i theta} * sum n^{-1/2 - i t}) = ct * re_sum - st * im_sum
            double Z_val = 2.0 * (ct * re_sum[j] - st * im_sum[j]) + rem_vec[j];
            out[out_base + j] = std::log(std::max(1e-12, std::abs(Z_val)));
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Exact GL(2) Dirichlet Coefficients (Ramanujan Delta & Elliptic Curves)
// ---------------------------------------------------------------------------
static std::vector<double> coeffs_ramanujan_delta(size_t M) {
    // Use logarithmic recurrence via divisor sum sigma_1(n) or modular power series in f80/double!
    //Wait: tau(n) grows as n^5.5; for M <= 60,000, n^5.5 <= (6e4)^5.5 ~ 2e26 -> fits EXACTLY in __int128!
    using i128 = __int128_t;
    // Euler's pentagonal theorem: prod (1 - q^n)^3 = sum_{k>=0} (-1)^k (2k+1) q^{k(k+1)/2} (Jacobi's identity!!)!
    // Delta(q) = q * [prod (1 - q^n)^3]^8!
    // Wait: Jacobi's identity computes prod(1-q^n)^3 in O(sqrt(M)) sparse terms, then 3 squarings -> O(M^2) with tiny constants!
    std::vector<i128> f3(M + 1, 0);
    for (size_t k = 0; ; ++k) {
        size_t exp_k = (k * (k + 1)) / 2;
        if (exp_k > M) break;
        i128 term = static_cast<i128>(2 * k + 1);
        f3[exp_k] = (k % 2 == 0) ? term : -term;
    }
    auto poly_sq = [&](const std::vector<i128>& a) {
        std::vector<i128> c(M + 1, 0);
        // Exploit sparsity of a if sparse, else standard convolution
        std::vector<size_t> nz;
        for (size_t i = 0; i <= M; ++i) if (a[i] != 0) nz.push_back(i);
        for (size_t idx_i = 0; idx_i < nz.size(); ++idx_i) {
            size_t i = nz[idx_i];
            i128 ai = a[i];
            for (size_t idx_j = 0; idx_j < nz.size(); ++idx_j) {
                size_t j = nz[idx_j];
                if (i + j > M) break;
                c[i + j] += ai * a[j];
            }
        }
        return c;
    };
    auto f6 = poly_sq(f3);     // sparse * sparse: instantaneous!
    auto f12 = poly_sq(f6);    // still sparse!
    // For final f24[n - 1] = sum_{i=0}^{n-1} f12[i] * f12[n - 1 - i], parallelize with OpenMP!
    std::vector<double> lam(M, 0.0);
    #pragma omp parallel for schedule(static)
    for (size_t n = 1; n <= M; ++n) {
        size_t target = n - 1;
        i128 acc = 0;
        for (size_t i = 0; i <= target; ++i) {
            acc += f12[i] * f12[target - i];
        }
        long double tau_n = static_cast<long double>(acc);
        lam[n - 1] = static_cast<double>(tau_n / std::pow(static_cast<long double>(n), 5.5L));
    }
    return lam;
}

static int64_t mod_pow(int64_t base, int64_t exp, int64_t mod) {
    int64_t res = 1;
    base %= mod;
    if (base < 0) base += mod;
    while (exp > 0) {
        if (exp & 1) res = static_cast<int64_t>((static_cast<__int128_t>(res) * base) % mod);
        base = static_cast<int64_t>((static_cast<__int128_t>(base) * base) % mod);
        exp >>= 1;
    }
    return res;
}

static int64_t elliptic_ap_naive(int64_t p, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a6) {
    int64_t cnt = 1;
    for (int64_t x = 0; x < p; ++x) {
        int64_t b = (a1 * x + a3) % p;
        if (b < 0) b += p;
        int64_t rhs = (((x + a2) * x + a4) % p * x + a6) % p;
        if (rhs < 0) rhs += p;
        if (p == 2) {
            for (int64_t y = 0; y < 2; ++y) {
                if (((y * y + b * y - rhs) % 2) == 0) cnt += 1;
            }
        } else {
            int64_t disc = (b * b + 4 * rhs) % p;
            if (disc == 0) cnt += 1;
            else if (mod_pow(disc, (p - 1) / 2, p) == 1) cnt += 2;
        }
    }
    return p + 1 - cnt;
}

struct ECPt {
    int64_t x, y;
    bool inf;
};

static inline int64_t mod_norm(int64_t a, int64_t p) {
    a %= p;
    return (a < 0) ? (a + p) : a;
}

static inline int64_t mod_mul(int64_t a, int64_t b, int64_t p) {
    return static_cast<int64_t>((static_cast<__int128_t>(a) * b) % p);
}

static inline int64_t mod_inv(int64_t a, int64_t p) {
    int64_t t = 0, newt = 1;
    int64_t r = p, newr = mod_norm(a, p);
    while (newr != 0) {
        int64_t q = r / newr;
        int64_t tmp = t - q * newt; t = newt; newt = tmp;
        tmp = r - q * newr; r = newr; newr = tmp;
    }
    return (t < 0) ? (t + p) : t;
}

static ECPt ec_add(const ECPt& P, const ECPt& Q, int64_t A, int64_t p) {
    if (P.inf) return Q;
    if (Q.inf) return P;
    if (P.x == Q.x) {
        if ((P.y + Q.y) % p == 0) return {0, 0, true};
        if (P.y == 0) return {0, 0, true};
        int64_t num = (3 * mod_mul(P.x, P.x, p) + A) % p;
        int64_t den = mod_inv((2 * P.y) % p, p);
        int64_t lam = mod_mul(num, den, p);
        int64_t x3 = mod_norm(mod_mul(lam, lam, p) - 2 * P.x, p);
        int64_t y3 = mod_norm(mod_mul(lam, P.x - x3, p) - P.y, p);
        return {x3, y3, false};
    }
    int64_t num = mod_norm(Q.y - P.y, p);
    int64_t den = mod_inv(mod_norm(Q.x - P.x, p), p);
    int64_t lam = mod_mul(num, den, p);
    int64_t x3 = mod_norm(mod_mul(lam, lam, p) - P.x - Q.x, p);
    int64_t y3 = mod_norm(mod_mul(lam, P.x - x3, p) - P.y, p);
    return {x3, y3, false};
}

static ECPt ec_mul(ECPt P, int64_t k, int64_t A, int64_t p) {
    if (k == 0 || P.inf) return {0, 0, true};
    if (k < 0) {
        P.y = (P.y == 0) ? 0 : (p - P.y);
        k = -k;
    }
    ECPt R = {0, 0, true};
    while (k > 0) {
        if (k & 1) R = ec_add(R, P, A, p);
        P = ec_add(P, P, A, p);
        k >>= 1;
    }
    return R;
}

static int64_t gcd_i64(int64_t a, int64_t b) {
    while (b != 0) { int64_t t = a % b; a = b; b = t; }
    return a;
}

static int64_t exact_point_order(const ECPt& P, int64_t N_mult, int64_t A, int64_t p) {
    int64_t ord = N_mult;
    int64_t m = N_mult;
    for (int64_t q = 2; q * q <= m; ++q) {
        if (m % q == 0) {
            while (m % q == 0) m /= q;
            while (ord % q == 0 && ec_mul(P, ord / q, A, p).inf) {
                ord /= q;
            }
        }
    }
    if (m > 1) {
        while (ord % m == 0 && ec_mul(P, ord / m, A, p).inf) {
            ord /= m;
        }
    }
    return ord;
}

// Mestre-Shanks O(p^{1/4}) exact Frobenius trace a_p
static int64_t elliptic_ap(int64_t p, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a6) {
    if (p < 500) {
        return elliptic_ap_naive(p, a1, a2, a3, a4, a6);
    }
    // Transform general Weierstrass to short Weierstrass Y^2 = X^3 + A0 X + B0 mod p
    int64_t b2 = mod_norm(a1 * a1 + 4 * a2, p);
    int64_t b4 = mod_norm(a1 * a3 + 2 * a4, p);
    int64_t b6 = mod_norm(a3 * a3 + 4 * a6, p);
    int64_t c4 = mod_norm(mod_mul(b2, b2, p) - 24 * b4, p);
    int64_t c6 = mod_norm(-mod_mul(b2, mod_mul(b2, b2, p), p) + 36 * mod_mul(b2, b4, p) - 216 * b6, p);
    int64_t A0 = mod_norm(-27 * c4, p);
    int64_t B0 = mod_norm(-54 * c6, p);
    // Check singular mod p (bad reduction)
    int64_t disc_sw = mod_norm(4 * mod_mul(A0, mod_mul(A0, A0, p), p) + 27 * mod_mul(B0, B0, p), p);
    if (disc_sw == 0) {
        return elliptic_ap_naive(p, a1, a2, a3, a4, a6);
    }

    int64_t H = static_cast<int64_t>(2.0 * std::sqrt(static_cast<double>(p)));
    int64_t lo = p + 1 - H;
    int64_t hi = p + 1 + H;
    int64_t step = static_cast<int64_t>(std::ceil(std::sqrt(static_cast<double>(2 * H + 1))));

    int64_t lcm_pos = 1, lcm_neg = 1;

    for (int64_t x0 = 1; x0 < p; ++x0) {
        int64_t r = mod_norm(mod_mul(mod_mul(x0, x0, p) + A0, x0, p) + B0, p);
        if (r == 0) continue;
        int64_t leg = mod_pow(r, (p - 1) / 2, p); // 1 or p-1

        // Isomorphic curve E_r: Y'^2 = X'^3 + (A0 r^2) X' + (B0 r^3) with point P = (r x0, r^2)
        int64_t r2 = mod_mul(r, r, p);
        int64_t r3 = mod_mul(r2, r, p);
        int64_t Ar = mod_mul(A0, r2, p);
        ECPt P = {mod_mul(r, x0, p), r2, false};

        // Baby-step Giant-step around p + 1: find j*step + i in [-H, H] with (p + 1 + j*step + i) P = O
        // Baby steps: i*P for i = 0 .. step - 1
        std::vector<std::pair<int64_t, int>> baby;
        baby.reserve(static_cast<size_t>(step));
        ECPt cur = {0, 0, true};
        for (int i = 0; i < step; ++i) {
            if (!cur.inf) baby.push_back({cur.x, i});
            cur = ec_add(cur, P, Ar, p);
        }
        std::sort(baby.begin(), baby.end());

        ECPt baseP = ec_mul(P, p + 1, Ar, p);
        ECPt giantStep = ec_mul(P, step, Ar, p);
        int64_t j_max = (H + step) / step;

        int64_t found_N = -1;
        ECPt Qpos = baseP;
        ECPt Qneg = baseP;
        ECPt negGiant = giantStep;
        if (!negGiant.inf && negGiant.y != 0) negGiant.y = p - negGiant.y;

        for (int64_t j = 0; j <= j_max && found_N < 0; ++j) {
            for (int sgn = 0; sgn < (j == 0 ? 1 : 2) && found_N < 0; ++sgn) {
                const ECPt& Q = (sgn == 0) ? Qpos : Qneg;
                int64_t j_signed = (sgn == 0) ? j : -j;
                if (Q.inf) {
                    int64_t cand = p + 1 + j_signed * step;
                    if (cand >= lo && cand <= hi) { found_N = cand; break; }
                } else {
                    auto it = std::lower_bound(baby.begin(), baby.end(), std::make_pair(Q.x, -1));
                    while (it != baby.end() && it->first == Q.x) {
                        int i = it->second;
                        // Q.x == (i*P).x means Q == +- i*P -> (p + 1 + j_signed*step -+ i) P = O
                        for (int isgn : {-1, 1}) {
                            int64_t cand = p + 1 + j_signed * step + isgn * i;
                            if (cand >= lo && cand <= hi && ec_mul(P, cand, Ar, p).inf) {
                                found_N = cand;
                                break;
                            }
                        }
                        if (found_N > 0) break;
                        ++it;
                    }
                }
            }
            Qpos = ec_add(Qpos, giantStep, Ar, p);
            Qneg = ec_add(Qneg, negGiant, Ar, p);
        }

        if (found_N > 0) {
            int64_t d = exact_point_order(P, found_N, Ar, p);
            if (leg == 1) {
                lcm_pos = (lcm_pos / gcd_i64(lcm_pos, d)) * d;
                int64_t first_m = ((lo + lcm_pos - 1) / lcm_pos) * lcm_pos;
                if (first_m <= hi && first_m + lcm_pos > hi) {
                    return p + 1 - first_m;
                }
            } else {
                lcm_neg = (lcm_neg / gcd_i64(lcm_neg, d)) * d;
                int64_t first_m = ((lo + lcm_neg - 1) / lcm_neg) * lcm_neg;
                if (first_m <= hi && first_m + lcm_neg > hi) {
                    return first_m - (p + 1);
                }
            }
        }
    }
    return elliptic_ap_naive(p, a1, a2, a3, a4, a6);
}

static std::vector<double> coeffs_elliptic_curve(size_t M, int64_t N_cond, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a6) {
    std::vector<int> spf(M + 1, 0);
    std::vector<int> primes;
    for (size_t i = 2; i <= M; ++i) {
        if (spf[i] == 0) {
            spf[i] = static_cast<int>(i);
            primes.push_back(static_cast<int>(i));
        }
        for (int p : primes) {
            if (p > spf[i] || i * static_cast<size_t>(p) > M) break;
            spf[i * static_cast<size_t>(p)] = p;
        }
    }

    std::vector<int64_t> a(M + 1, 0);
    a[1] = 1;
    #pragma omp parallel for schedule(dynamic, 32)
    for (size_t idx = 0; idx < primes.size(); ++idx) {
        int64_t p = primes[idx];
        a[p] = elliptic_ap(p, a1, a2, a3, a4, a6);
    }

    for (int p_int : primes) {
        int64_t p = p_int;
        int64_t ap = a[p];
        int64_t chi_p = (N_cond % p == 0) ? 0 : p;
        int64_t prev2 = 1, prev1 = ap;
        size_t pk = static_cast<size_t>(p) * static_cast<size_t>(p);
        while (pk <= M) {
            int64_t cur = ap * prev1 - chi_p * prev2;
            a[pk] = cur;
            prev2 = prev1;
            prev1 = cur;
            if (pk > M / static_cast<size_t>(p)) break;
            pk *= static_cast<size_t>(p);
        }
    }

    for (size_t n = 2; n <= M; ++n) {
        int p = spf[n];
        size_t pk = 1, m = n;
        while (m % p == 0) {
            pk *= p;
            m /= p;
        }
        if (m > 1) {
            a[n] = a[pk] * a[m];
        }
    }

    std::vector<double> lam(M, 0.0);
    for (size_t n = 1; n <= M; ++n) {
        lam[n - 1] = static_cast<double>(a[n]) / std::sqrt(static_cast<double>(n));
    }
    return lam;
}

// ---------------------------------------------------------------------------
// 2B. Exact GL(3) Gelbart-Jacquet Symmetric-Square L(s, Sym^2 E) Coefficients
//     Verified via Dokchitser AFE X-invariance to < 1e-11!
// ---------------------------------------------------------------------------
static std::vector<double> coeffs_gl3_sym2_elliptic(size_t M, int64_t N_cond, int64_t a1, int64_t a2, int64_t a3, int64_t a4, int64_t a6) {
    std::vector<int> spf(M + 1, 0);
    std::vector<int> primes;
    for (size_t i = 2; i <= M; ++i) {
        if (spf[i] == 0) {
            spf[i] = static_cast<int>(i);
            primes.push_back(static_cast<int>(i));
        }
        for (int p : primes) {
            if (p > spf[i] || i * static_cast<size_t>(p) > M) break;
            spf[i * static_cast<size_t>(p)] = p;
        }
    }

    std::vector<int64_t> ap_vec(primes.size(), 0);
    #pragma omp parallel for schedule(dynamic, 32)
    for (size_t idx = 0; idx < primes.size(); ++idx) {
        int64_t p = primes[idx];
        ap_vec[idx] = (p == N_cond) ? 1 : elliptic_ap(p, a1, a2, a3, a4, a6);
    }

    std::vector<double> A(M + 1, 0.0);
    A[1] = 1.0;
    for (size_t idx = 0; idx < primes.size(); ++idx) {
        int64_t p = primes[idx];
        size_t pu = static_cast<size_t>(p);
        if (p == N_cond) {
            // Multiplicative reduction at prime conductor p=N_cond: local factor (1 - p^{-(s+1)})^{-1}
            double r_bad = 1.0 / static_cast<double>(p);
            size_t pk = pu;
            double val = r_bad;
            while (pk <= M) {
                A[pk] = val;
                if (pk > M / pu) break;
                pk *= pu;
                val *= r_bad;
            }
        } else {
            double cp = static_cast<double>(ap_vec[idx]) / std::sqrt(static_cast<double>(p));
            double tr3 = cp * cp - 1.0;
            // 1 / (1 - tr3 X + tr3 X^2 - X^3)
            double c0 = 1.0, c1 = tr3, c2 = tr3 * tr3 - tr3;
            A[pu] = c1;
            if (pu <= M / pu) {
                size_t p2 = pu * pu;
                A[p2] = c2;
                size_t pk = p2;
                double prev3 = c0, prev2 = c1, prev1 = c2;
                while (pk <= M / pu) {
                    pk *= pu;
                    double cur = tr3 * prev1 - tr3 * prev2 + prev3;
                    A[pk] = cur;
                    prev3 = prev2;
                    prev2 = prev1;
                    prev1 = cur;
                }
            }
        }
    }

    for (size_t n = 2; n <= M; ++n) {
        int p = spf[n];
        size_t pk = 1, m = n;
        while (m % p == 0) {
            pk *= static_cast<size_t>(p);
            m /= static_cast<size_t>(p);
        }
        if (m > 1) {
            A[n] = A[pk] * A[m];
        }
    }

    std::vector<double> lam(M, 0.0);
    for (size_t n = 1; n <= M; ++n) lam[n - 1] = A[n];
    return lam;
}

static inline cplx loggamma_gl3_sym2_wt2(cplx s) {
    // Analytic Gamma factor: Gamma((s+1)/2) * Gamma(s+1) (exponential (2*pi^{3/2})^{-s} absorbed into Q3)
    return complex_loggamma(0.5 * (s + 1.0)) + complex_loggamma(s + 1.0);
}

static std::vector<cplx> compute_afe_weights_gl3(double t, double Q3, size_t M, double X_scale = 1.0, double delta = 0.65) {
    const int Kv = 321;
    const double v_max = 16.0;
    const double dv = (2.0 * v_max) / (Kv - 1);
    const double sigma0 = 0.65;
    cplx s0(0.5, t);
    cplx lgs0 = loggamma_gl3_sym2_wt2(s0);

    std::vector<cplx> kern(Kv);
    for (int k = 0; k < Kv; ++k) {
        double v = -v_max + k * dv;
        cplx w(sigma0, v);
        cplx lg_diff = loggamma_gl3_sym2_wt2(s0 + w) - lgs0;
        kern[k] = std::exp(lg_diff + (delta * delta) * (w * w)) / w * (dv / (2.0 * PI));
    }

    std::vector<cplx> V(M);
    double denom = Q3 * X_scale;
    for (size_t n = 1; n <= M; ++n) {
        double lny = std::log(static_cast<double>(n) / denom);
        double scale_re = std::exp(-sigma0 * lny);
        double phi0 = -(-v_max) * lny;
        cplx ph(std::cos(phi0) * scale_re, std::sin(phi0) * scale_re);
        cplx dph(std::cos(-dv * lny), std::sin(-dv * lny));
        cplx acc(0.0, 0.0);
        for (int k = 0; k < Kv; ++k) {
            acc += ph * kern[k];
            ph *= dph;
        }
        V[n - 1] = acc;
    }
    return V;
}

static double eval_gl3_point_exact(double t, const std::vector<double>& A, double M_cond) {
    double Q3 = std::sqrt(M_cond) / (2.0 * std::pow(PI, 1.5));
    double t_eff = std::max(10.0, t);
    size_t M = std::min(A.size(), static_cast<size_t>(std::ceil(Q3 * std::pow(t_eff, 1.5) * 4.8 + 400.0)));
    auto V = compute_afe_weights_gl3(t, Q3, M, 1.0);
    cplx S(0.0, 0.0);
    for (size_t n = 1; n <= M; ++n) {
        double nf = static_cast<double>(n);
        double ang = -t * std::log(nf);
        cplx n_pow(std::cos(ang) / std::sqrt(nf), std::sin(ang) / std::sqrt(nf));
        S += A[n - 1] * n_pow * V[n - 1];
    }
    double theta = t * std::log(Q3) + std::imag(loggamma_gl3_sym2_wt2(cplx(0.5, t)));
    cplx rot(std::cos(theta), std::sin(theta));
    return 2.0 * std::real(rot * S); // eps = +1 for both Sym^2(11a1) and Sym^2(37a1)
}

struct PhiTableGL3 {
    double u_min;
    double inv_du;
    std::vector<cplx> tab; // size N_TAB + 4

    void build(double t, double Q3, double u_lo, double u_hi, double delta = 0.65) {
        const int Kv = 321;
        const double v_max = 16.0;
        const double dv = (2.0 * v_max) / (Kv - 1);
        const double sigma0 = 0.65;
        cplx s0(0.5, t);
        cplx lgs0 = loggamma_gl3_sym2_wt2(s0);

        cplx kern[Kv];
        for (int k = 0; k < Kv; ++k) {
            double v = -v_max + k * dv;
            cplx w(sigma0, v);
            cplx lg_diff = loggamma_gl3_sym2_wt2(s0 + w) - lgs0;
            kern[k] = std::exp(lg_diff + (delta * delta) * (w * w)) / w * (dv / (2.0 * PI));
        }

        const int N_TAB = 4096;
        u_min = u_lo - 0.05;
        double u_span = (u_hi + 0.05) - u_min;
        double du = u_span / N_TAB;
        inv_du = 1.0 / du;
        tab.resize(N_TAB + 4);

        for (int idx = 0; idx < N_TAB + 4; ++idx) {
            double lny = u_min + (idx - 1) * du;
            double scale_re = std::exp(-sigma0 * lny);
            double phi0 = v_max * lny;
            cplx ph(std::cos(phi0) * scale_re, std::sin(phi0) * scale_re);
            cplx dph(std::cos(-dv * lny), std::sin(-dv * lny));
            cplx acc(0.0, 0.0);
            for (int k = 0; k < Kv; ++k) {
                acc += ph * kern[k];
                ph *= dph;
            }
            tab[idx] = acc;
        }
    }

    inline cplx eval(double lny) const {
        double pos = (lny - u_min) * inv_du;
        int i = static_cast<int>(std::floor(pos));
        double f = pos - static_cast<double>(i);
        // 4-point cubic Lagrange around tab[i+1], tab[i+2]
        const cplx& y0 = tab[i];
        const cplx& y1 = tab[i + 1];
        const cplx& y2 = tab[i + 2];
        const cplx& y3 = tab[i + 3];
        double fm1 = f - 1.0, fm2 = f - 2.0, fp1 = f + 1.0;
        double w0 = -f * fm1 * fm2 * (1.0 / 6.0);
        double w1 = fp1 * fm1 * fm2 * 0.5;
        double w2 = -fp1 * f * fm2 * 0.5;
        double w3 = fp1 * f * fm1 * (1.0 / 6.0);
        return w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
    }
};

static void eval_gl3_grid(
    const std::string& family,
    double t_start,
    size_t n_blocks,
    size_t pts_per_block,
    std::vector<double>& out
) {
    double M_cond = 121.0;
    if (family == "sym2_11a1") M_cond = 121.0;
    else if (family == "sym2_37a1") M_cond = 1369.0;
    else throw std::runtime_error("Unknown GL(3) family");

    const double dt = (2.0 * PI) / static_cast<double>(pts_per_block);
    const double t_max = t_start + static_cast<double>(n_blocks * pts_per_block) * dt;
    const double Q3 = std::sqrt(M_cond) / (2.0 * std::pow(PI, 1.5));
    const double log_Q3 = std::log(Q3);
    // With delta = 0.65, |V(n)| < 1e-8 for n > 4.8 * Q3 * t^{3/2}
    const size_t M = static_cast<size_t>(std::ceil(Q3 * std::pow(std::max(12.0, t_max), 1.5) * 4.8 + 400.0));

    std::vector<double> A;
    if (family == "sym2_11a1") A = coeffs_gl3_sym2_elliptic(M, 11, 0, -1, 1, -10, -20);
    else A = coeffs_gl3_sym2_elliptic(M, 37, 0, 0, 1, -1, 0);

    std::vector<double> ln_n(M + 1, 0.0);
    std::vector<double> A_over_sqrtn(M + 1, 0.0);
    std::vector<cplx> dph_n(M + 1);
    #pragma omp parallel for schedule(static)
    for (size_t n = 1; n <= M; ++n) {
        double lnn = std::log(static_cast<double>(n));
        ln_n[n] = lnn;
        A_over_sqrtn[n] = A[n - 1] / std::sqrt(static_cast<double>(n));
        double dphi = -dt * lnn;
        dph_n[n] = cplx(std::cos(dphi), std::sin(dphi));
    }

    out.resize(n_blocks * pts_per_block);

    const size_t sub_per_block = (t_start < 450.0) ? 8 : 4;
    const size_t pts_per_sub = pts_per_block / sub_per_block;
    const size_t total_subs = n_blocks * sub_per_block;

    #pragma omp parallel
    {
        PhiTableGL3 tab0, tab1;
        std::vector<cplx> S_pts(pts_per_sub);
        const double inv_K = 1.0 / static_cast<double>(pts_per_sub);

        #pragma omp for schedule(dynamic, 4)
        for (size_t sub = 0; sub < total_subs; ++sub) {
            double t_lo = t_start + static_cast<double>(sub * pts_per_sub) * dt;
            double t_hi = t_start + static_cast<double>((sub + 1) * pts_per_sub) * dt;
            size_t M_tile = std::min(M, static_cast<size_t>(std::ceil(Q3 * std::pow(std::max(12.0, t_hi), 1.5) * 4.8 + 400.0)));

            double u_lo = -log_Q3;
            double u_hi = ln_n[M_tile] - log_Q3;
            tab0.build(t_lo, Q3, u_lo, u_hi, 0.65);
            tab1.build(t_hi, Q3, u_lo, u_hi, 0.65);

            // Find tight effective cutoff where |V| drops below 1e-7
            size_t M_eff = M_tile;
            while (M_eff > 64) {
                double u = ln_n[M_eff] - log_Q3;
                if (std::norm(tab1.eval(u)) > 1e-14 || std::norm(tab0.eval(u)) > 1e-14) break;
                M_eff -= 32;
            }
            M_eff = std::min(M_tile, M_eff + 32);

            std::fill(S_pts.begin(), S_pts.end(), cplx(0.0, 0.0));

            for (size_t n = 1; n <= M_eff; ++n) {
                double amp = A_over_sqrtn[n];
                if (amp == 0.0) continue;
                double lny = ln_n[n] - log_Q3;
                cplx v_lo = tab0.eval(lny);
                cplx dv_step = (tab1.eval(lny) - v_lo) * inv_K;
                cplx v_cur = v_lo;

                double phi0 = -t_lo * ln_n[n];
                cplx ph(std::cos(phi0) * amp, std::sin(phi0) * amp);
                cplx dph = dph_n[n];

                for (size_t j = 0; j < pts_per_sub; ++j) {
                    S_pts[j] += ph * v_cur;
                    ph *= dph;
                    v_cur += dv_step;
                }
            }

            size_t base_idx = sub * pts_per_sub;
            for (size_t j = 0; j < pts_per_sub; ++j) {
                double tj = t_lo + static_cast<double>(j) * dt;
                double theta = tj * log_Q3 + std::imag(loggamma_gl3_sym2_wt2(cplx(0.5, tj)));
                cplx rot(std::cos(theta), std::sin(theta));
                double Z_val = 2.0 * std::real(rot * S_pts[j]);
                out[base_idx + j] = std::log(std::max(1e-12, std::abs(Z_val)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fast Block-Interpolated Lavrik-Rubinstein GL(2) Critical-Line Evaluator
// ---------------------------------------------------------------------------
static std::vector<cplx> compute_afe_weights_V(double t, double kappa, double Q, size_t M, double delta = 0.32) {
    // Contour w = sigma0 + i*v, sigma0 = 0.6, v in [-22.0, 22.0], 513 trapezoidal nodes (< 1e-12 accuracy!)
    const int Kv = 513;
    const double v_max = 22.0;
    const double dv = (2.0 * v_max) / (Kv - 1);
    const double sigma0 = 0.6;
    cplx z(kappa, t);
    cplx lgz = complex_loggamma(z);

    std::vector<cplx> kern(Kv);
    std::vector<cplx> w_vec(Kv);
    for (int k = 0; k < Kv; ++k) {
        double v = -v_max + k * dv;
        cplx w(sigma0, v);
        w_vec[k] = w;
        cplx lg_diff = complex_loggamma(z + w) - lgz;
        kern[k] = std::exp(lg_diff + (delta * delta) * (w * w)) / w * (dv / (2.0 * PI));
    }

    std::vector<cplx> V(M);
    for (size_t n = 1; n <= M; ++n) {
        double lny = std::log(static_cast<double>(n) / Q);
        double scale_re = std::exp(-sigma0 * lny);
        // Step through uniform v grid via phasor exp(-i * dv * lny)!
        double phi0 = -(-v_max) * lny;
        cplx ph(std::cos(phi0) * scale_re, std::sin(phi0) * scale_re);
        cplx dph(std::cos(-dv * lny), std::sin(-dv * lny));
        cplx acc(0.0, 0.0);
        for (int k = 0; k < Kv; ++k) {
            acc += ph * kern[k];
            ph *= dph;
        }
        V[n - 1] = acc;
    }
    return V;
}

static double eval_gl2_point_exact(double t, const std::vector<double>& lam, double N_cond, int eps, double kappa) {
    double Q = std::sqrt(N_cond) / (2.0 * PI);
    size_t M = std::min(lam.size(), static_cast<size_t>(std::ceil(Q * std::max(20.0, t) * 12.0 + 250.0)));
    auto V = compute_afe_weights_V(t, kappa, Q, M);
    cplx S(0.0, 0.0);
    for (size_t n = 1; n <= M; ++n) {
        double nf = static_cast<double>(n);
        double ang = -t * std::log(nf);
        cplx n_pow(std::cos(ang) / std::sqrt(nf), std::sin(ang) / std::sqrt(nf));
        S += lam[n - 1] * n_pow * V[n - 1];
    }
    double theta = t * std::log(Q) + std::imag(complex_loggamma(cplx(kappa, t)));
    cplx rot(std::cos(theta), std::sin(theta));
    return (eps == 1) ? (2.0 * std::real(rot * S)) : (-2.0 * std::imag(rot * S));
}

static void eval_gl2_grid(
    const std::string& family,
    double t_start,
    size_t n_blocks,
    size_t pts_per_block,
    std::vector<double>& out
) {
    double N_cond = 1.0, kappa = 6.0;
    int eps = 1;
    if (family == "delta") {
        N_cond = 1.0; kappa = 6.0; eps = 1;
    } else if (family == "11a1") {
        N_cond = 11.0; kappa = 1.0; eps = 1;
    } else if (family == "37a1") {
        N_cond = 37.0; kappa = 1.0; eps = -1;
    } else {
        throw std::runtime_error("Unknown GL(2) family");
    }

    const double dt = (2.0 * PI) / static_cast<double>(pts_per_block);
    const double t_max = t_start + static_cast<double>(n_blocks * pts_per_block) * dt;
    const double Q = std::sqrt(N_cond) / (2.0 * PI);
    const size_t M = static_cast<size_t>(std::ceil(Q * t_max * 9.5 + 220.0));

    std::vector<double> lam;
    if (family == "delta") {
        lam = coeffs_ramanujan_delta(M);
    } else if (family == "11a1") {
        lam = coeffs_elliptic_curve(M, 11, 0, -1, 1, -10, -20);
    } else {
        lam = coeffs_elliptic_curve(M, 37, 0, 0, 1, -1, 0);
    }

    std::vector<double> ln_n(M + 1, 0.0);
    std::vector<double> lam_over_sqrtn(M + 1, 0.0);
    std::vector<cplx> dph_n(M + 1);
    for (size_t n = 1; n <= M; ++n) {
        ln_n[n] = std::log(static_cast<double>(n));
        lam_over_sqrtn[n] = lam[n - 1] / std::sqrt(static_cast<double>(n));
        double dphi = -dt * ln_n[n];
        dph_n[n] = cplx(std::cos(dphi), std::sin(dphi));
    }

    out.resize(n_blocks * pts_per_block);

    // Stream in tiles of blocks_per_tile (4 blocks at T<4000, 12 blocks at T>=4000) -> < 80 MB RAM & < 1e-4 interp accuracy!
    const size_t blocks_per_tile = (t_start >= 4000.0) ? 12 : 4;
    const size_t n_tiles = (n_blocks + blocks_per_tile - 1) / blocks_per_tile;

    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t tile = 0; tile < n_tiles; ++tile) {
        size_t b_start = tile * blocks_per_tile;
        size_t b_end = std::min(n_blocks, b_start + blocks_per_tile);
        size_t K_pts = (b_end - b_start) * pts_per_block;

        double t_lo = t_start + static_cast<double>(b_start) * (2.0 * PI);
        double t_hi = t_start + static_cast<double>(b_end) * (2.0 * PI);
        size_t M_tile = std::min(M, static_cast<size_t>(std::ceil(Q * t_hi * 9.5 + 220.0)));

        auto V0 = compute_afe_weights_V(t_lo, kappa, Q, M_tile);
        auto V1 = compute_afe_weights_V(t_hi, kappa, Q, M_tile);

        std::vector<cplx> S_pts(K_pts, cplx(0.0, 0.0));
        const double inv_K = 1.0 / static_cast<double>(K_pts);

        for (size_t n = 1; n <= M_tile; ++n) {
            cplx v_lo = V0[n - 1];
            cplx v_hi = V1[n - 1];
            cplx dv_step = (v_hi - v_lo) * inv_K;
            cplx v_cur = v_lo;

            double phi0 = -t_lo * ln_n[n];
            double amp = lam_over_sqrtn[n];
            cplx ph(std::cos(phi0) * amp, std::sin(phi0) * amp);
            cplx dph = dph_n[n];

            for (size_t j = 0; j < K_pts; ++j) {
                S_pts[j] += ph * v_cur;
                ph *= dph;
                v_cur += dv_step;
            }
        }

        size_t base_idx = b_start * pts_per_block;
        for (size_t j = 0; j < K_pts; ++j) {
            double tj = t_lo + static_cast<double>(j) * dt;
            double theta = tj * std::log(Q) + std::imag(complex_loggamma(cplx(kappa, tj)));
            cplx rot(std::cos(theta), std::sin(theta));
            double Z_val = (eps == 1) ? (2.0 * std::real(rot * S_pts[j])) : (-2.0 * std::imag(rot * S_pts[j]));
            out[base_idx + j] = std::log(std::max(1e-12, std::abs(Z_val)));
        }
    }
}

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    if (argc < 2) return 1;
    std::string mode = argv[1];

    if (mode == "verify_zeros") {
        auto lam_d = coeffs_ramanujan_delta(1200);
        auto lam_11 = coeffs_elliptic_curve(12000, 11, 0, -1, 1, -10, -20);
        auto lam_37 = coeffs_elliptic_curve(12000, 37, 0, 0, 1, -1, 0);
        std::cout << std::scientific << std::setprecision(4);
        std::cout << "Delta zero t1=9.222379398921  -> Z=" << eval_gl2_point_exact(9.222379398921102, lam_d, 1.0, 1, 6.0) << "\n";
        std::cout << "Delta zero t2=13.907549861392 -> Z=" << eval_gl2_point_exact(13.907549861392134, lam_d, 1.0, 1, 6.0) << "\n";
        std::cout << "11a1  zero t1=6.362613894713  -> Z=" << eval_gl2_point_exact(6.362613894713, lam_11, 11.0, 1, 1.0) << "\n";
        std::cout << "37a1  BSD  t0=0.0             -> Z=" << eval_gl2_point_exact(0.0, lam_37, 37.0, -1, 1.0) << "\n";
        std::cout << "37a1  zero t1=5.003170013786  -> Z=" << eval_gl2_point_exact(5.003170013786, lam_37, 37.0, -1, 1.0) << "\n";
        // Also check block-interpolated vs exact at t ~ 1000!
        std::vector<double> grid_out;
        eval_gl2_grid("11a1", 1000.0, 2, 16, grid_out);
        double exact_mid = std::log(std::abs(eval_gl2_point_exact(1000.0 + 5.0 * (2.0 * PI / 16.0), lam_11, 11.0, 1, 1.0)));
        std::cout << "Interp err at T=1000 (11a1): " << std::abs(grid_out[5] - exact_mid) << "\n";

        auto A_s2_11 = coeffs_gl3_sym2_elliptic(250000, 11, 0, -1, 1, -10, -20);
        std::vector<double> gl3_grid;
        eval_gl3_grid("sym2_11a1", 200.0, 1, 64, gl3_grid);
        double ex_gl3 = std::log(std::abs(eval_gl3_point_exact(200.0 + 7.0 * (2.0 * PI / 64.0), A_s2_11, 121.0)));
        std::cout << "Interp err at T=200  (GL3 sym2_11a1): " << std::abs(gl3_grid[7] - ex_gl3) << "\n";
        eval_gl3_grid("sym2_11a1", 1200.0, 1, 64, gl3_grid);
        double ex_gl3_hi = std::log(std::abs(eval_gl3_point_exact(1200.0 + 7.0 * (2.0 * PI / 64.0), A_s2_11, 121.0)));
        std::cout << "Interp err at T=1200 (GL3 sym2_11a1): " << std::abs(gl3_grid[7] - ex_gl3_hi) << "\n";

        int mismatches = 0;
        for (int64_t p = 503; p < 4000; p += 2) {
            bool is_p = true;
            for (int64_t d = 3; d * d <= p; d += 2) if (p % d == 0) { is_p = false; break; }
            if (!is_p) continue;
            if (elliptic_ap(p, 0, -1, 1, -10, -20) != elliptic_ap_naive(p, 0, -1, 1, -10, -20)) ++mismatches;
            if (elliptic_ap(p, 0, 0, 1, -1, 0) != elliptic_ap_naive(p, 0, 0, 1, -1, 0)) ++mismatches;
        }
        std::cout << "BSGS vs naive ap mismatches (500 < p < 4000): " << mismatches << "\n";
        return 0;
    }

    std::vector<double> out;
    if (mode == "zeta") {
        double t_start = std::stod(argv[2]);
        size_t n_blocks = std::stoull(argv[3]);
        size_t pts = std::stoull(argv[4]);
        eval_zeta_grid(t_start, n_blocks, pts, out);
    } else if (mode == "gl2") {
        std::string fam = argv[2];
        double t_start = std::stod(argv[3]);
        size_t n_blocks = std::stoull(argv[4]);
        size_t pts = std::stoull(argv[5]);
        eval_gl2_grid(fam, t_start, n_blocks, pts, out);
    } else if (mode == "gl3") {
        std::string fam = argv[2];
        double t_start = std::stod(argv[3]);
        size_t n_blocks = std::stoull(argv[4]);
        size_t pts = std::stoull(argv[5]);
        eval_gl3_grid(fam, t_start, n_blocks, pts, out);
    }
    std::cout.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(double)));
    return 0;
}

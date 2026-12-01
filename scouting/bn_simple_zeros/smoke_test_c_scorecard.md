# Smoke Test C Scorecard: Simple Zeros Conjecture, Lehmer Pairs & de Bruijn–Newman Dynamics

**Date:** December 1, 2026  
**Runtime on Chromebook (`acer`):** **15.67 seconds** across 12 CPU threads (< 95 MB peak RAM)  
**Scripts & Logs:** [PREREGISTRATION_C.md](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/PREREGISTRATION_C.md) · [smoke_c_zeros.rs](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/smoke_c_zeros.rs) · [run_smoke_c.py](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/run_smoke_c.py) · [results_smoke_c.json](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/results_smoke_c.json)

---

## 1. Why This Target Is Wide Open Post–Nov 20, 2026

1. **$\Lambda = 0$ Is Now Exact:** Combining Rodgers–Tao (2020, $\Lambda \ge 0$) with Alpöge–Sernau's Nov 2026 Lean 4 proof of classical RH ($\Lambda \le 0$) pins the de Bruijn–Newman constant unconditionally at the critical phase-transition knife-edge **$\Lambda = 0$**.
2. **Simple Zeros Remains Open:** Classical RH proves nontrivial zeros lie at $\frac{1}{2}+i\gamma_n$, **not** that they are simple ($Z'(\gamma_n) \neq 0$, i.e. no double zeros $\gamma_{n+1} = \gamma_n$). Under Newman's heat flow $\partial_t H_t + \partial_{zz} H_t = 0$ ($z_k = 2\gamma_k$), zeros evolve by deterministic **Calogero–Moser repulsion**:
   $$\frac{dz_k}{dt} = \sum_{j \neq k} \frac{2}{z_k - z_j}$$
   Running time *forward* ($t > 0$) pushes zeros apart; running time *backward* ($\tau = -t > 0$) pulls close **Lehmer pairs** into double-zero collisions (breaking simplicity!).

---

## 2. Empirical Results Across 25,000 Exact Nontrivial Zeros

### Gate 0: Zero-Finder Integrity Check (PASSED — Zero Missed Roots)
- **$T = 10^5$ block:** Found `10,001` consecutive zeros (`10,000` gaps vs. `9,999.51` smooth Riemann–von Mangoldt prediction; bounded $|S(T)|$ residual `+0.49`).
- **$T = 2 \times 10^6$ block:** Found `15,001` consecutive zeros (`15,000` gaps vs. `15,000.26` expected; residual `-0.26`).
- **Simple Zeros Check:** `100%` of all 25,000 zeros satisfied $|Z'(\gamma_n)| > 0$ (min $|Z'| = 0.2694$ at $T=10^5$, $0.4255$ at $T=2\times 10^6$; tightest normalized Lehmer spacing $s_{\min} = 0.04235$ at $\gamma_n = 2,000,065.676$).

---

### Test C1: Small-Gap EVT Repulsion Law (`X_n = -s_n` Approaching the `s = 0` Double-Zero Wall)
By Pickands–Balkema–de Haan Extreme Value Theory, if small normalized gaps obey $\mathbb{P}(s < \varepsilon) \sim c\,\varepsilon^{\beta+1}$ near the $s = 0$ wall, negated spacings $X_n = -s_n \le 0$ have bounded Weibull GPD shape **$\xi = -\frac{1}{\beta+1}$** (plus a small finite-quantile Wigner Gaussian curvature shift $\Delta\xi \approx -\frac{8}{27\pi}s_0^2 \approx -0.032$ at the bottom 4% threshold):

| Ensemble (`bottom 4%` small-gap tail) | Theoretical $\xi$ ($\beta$) | Observed GPD $\hat{\xi}$ [95% CI] | Implied $\hat{\beta}$ | Implied Wall $x^*$ |
|---|---|---|---|---|
| **Poisson Control** (Allows double-zero pileups) | `-1.000` ($\beta = 0$) | **`-1.0385`** `[-1.127, -0.988]` | `-0.04` | `-0.00004` |
| **GOE Control** (Orthogonal linear repulsion) | `-0.500` ($\beta = 1$) | **`-0.5385`** `[-0.587, -0.504]` | `+0.86` | `-0.00809` |
| **GUE Control** (Unitary quadratic repulsion) | `-0.333` ($\beta = 2$, finite-$u \approx -0.365$) | **`-0.3664`** `[-0.409, -0.328]` | `+1.73` | `-0.00934` |
| **25,000 Riemann Zeta Zeros** | `-0.333` ($\beta = 2$, finite-$u \approx -0.365$) | **`-0.3720`** `[-0.414, -0.336]` | **`+1.69`** | `-0.01381` |

- **Result:** Zeta (`-0.3720`) matches finite-threshold GUE (`-0.3664`) to **0.0056** while cleanly excluding GOE (`-0.5385`) and Poisson (`-1.0385`)—your `creative-diffusion` Weibull-wall detector reads off the quadratic level-repulsion exponent directly from 15 seconds of Chromebook data!

---

### Tests C2 & C3: Multi-Body de Bruijn–Newman Collision Dynamics & Pre-Registration Catch!

> [!NOTE]
> **Pre-Registration Caught a Subtle Physical Sign Inversion ("Tidal Stretching"):**  
> In [PREREGISTRATION_C.md](file:///home/crod569/.gemini/antigravity/scratch/smoke_tests/PREREGISTRATION_C.md), naive verbal intuition guessed that surrounding zeros *crowd* a Lehmer pair inward so multi-body backward collision occurs *sooner* ($|\tau_{\text{multi}}| < \Delta z_0^2 / 8$).  
> Exact ODE analysis + RK45 integration proved the **exact opposite**: in *forward* time ($t > 0$), surrounding neighbors squeeze the pair ($\frac{d(\Delta^2)}{dt} = 8 - 4 S_2 \Delta^2 < 8$, where $S_2 = \sum_{j \notin \{0,1\}} (\bar{z} - z_j)^{-2} > 0$). Reversing time ($\tau = -t > 0$) turns neighbor squeezing into **outward tidal stretching** ($\frac{d(\Delta^2)}{d\tau} = -8 + 4 S_2 \Delta^2$), **delaying** double-zero collision according to the exact logarithmic law:
> $$\tau_{\text{tidal}} = -\frac{1}{4 S_2}\ln\!\left(1 - \frac{S_2 \Delta_0^2}{2}\right) > \frac{\Delta_0^2}{8}$$

Across the top 30 tightest Lehmer pairs at $T = 2 \times 10^6$ (29 primary collisions; 1 had an even tighter neighbor pair collide first):

| $\gamma_n$ | Norm Gap $s_n$ | $|Z'(\gamma_n)|$ | 2-Body CSV $\Delta z^2 / 8$ | Lehmer Curvature $-4Z(t_*)/Z''(t_*)$ | Analytic Tidal Formula | Full 62-Body RK45 ODE | Ratio `Multi / 2-Body` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `2000065.676` | `0.0423` | `0.6503` | `0.000221` | `0.000220` | **`0.000221`** | **`0.000221`** | `1.0010x` |
| `2006015.973` | `0.0439` | `1.0347` | `0.000236` | `0.000238` | **`0.000236`** | **`0.000236`** | `1.0008x` |
| `2005295.853` | `0.0549` | `0.8808` | `0.000370` | `0.000364` | **`0.000371`** | **`0.000371`** | `1.0017x` |
| `2002243.575` | `0.0558` | `0.7997` | `0.000383` | `0.000382` | **`0.000384`** | **`0.000384`** | `1.0020x` |
| `2002101.483` | `0.0721` | `0.4255` | `0.000640` | `0.000654` | **`0.000642`** | **`0.000642`** | `1.0036x` |

- **6-Nines Agreement:** The analytic tidal-stretching formula predicted full 62-body RK45 collision times with **$R^2 = 1.000000$ (`0.000%` mean error)**, with `100%` (29/29) exhibiting tidal delay (`mean 1.00569x`, rising as $\Delta_0^2 S_2$ grows!).
- **Lehmer Curvature Certificate:** The purely local extremum ratio $-4 Z(t_*) / Z''(t_*)$ predicted multi-body BN collision time with **$R^2 = 0.99863$**.
- **Forward BN Exclusion Wall ($t > 0$):** Starting from $s_{\min}(0) = 0.0422$, forward heat flow opened a hard deterministic gap wall $s_{\min}(0.005) = 0.2028 \to s_{\min}(0.020) = 0.3864 \to s_{\min}(0.080) = 0.6820$ (compressed slightly below isolated $\sqrt{8t}$ at large $t$ by the exact mirror-image multi-body squeezing!).

---

## 3. Unified GH200 Supercomputer Roadmap (NCSA DeltaAI / TACC Vista + `sys76`)

Notice that **Track B2** and **Smoke Test C** unify into a **single, cohesive Extreme-Value & BN Phase-Space Atlas of Critical-Line $L$-Functions** ideal for your GH200 GPUs:

1. **The Joint Simple-Zeros / Gonek–Hejhal Tail Atlas ($\Delta\gamma_n \times |Z'(\gamma_n)|$):**  
   Gonek (1989) & Hejhal conjectured that negative moments $\mathbb{E}[|\zeta'(\frac{1}{2}+i\gamma_n)|^{-2k}]$ blow up at $k = 3/2$ ($\iff$ small-$|Z'|$ GPD tail index $\xi_{|Z'|} = -1/3$). On GH200 GPUs (billions of zeros at $T = 10^{11}\text{–}10^{13}$ via CUDA Odlyzko–Schönhage), mapping the **joint 2D EVT tail of $(\tau_{\text{BN}, n}, |Z'(\gamma_n)|)$** tests Gonek–Hejhal and finite-$\ln T$ arithmetic prime-sum deviations at unprecedented precision.
2. **Contrast Against Elliptic-Curve $GL(2)$ $L$-Functions (Birch & Swinnerton-Dyer True Multiple Zeros!):**  
   On $\zeta(s)$, all zeros have $\tau_{\text{BN}} > 0$ strictly. On **rank $r \ge 2$ elliptic-curve $L$-functions $L(E, s)$**, BSD forces a **genuine non-simple multiple zero of order $r$ at $s = 1/2$ ($\tau_{\text{BN}} = 0$)**! Running forward BN heat flow ($t > 0$) + your EVT wall detector across rank-0, rank-1, rank-2, and rank-3 $GL(2)$ $L$-functions on Vista/DeltaAI watches true multiple zeros split into Calogero–Moser Hermite equilibrium clusters alongside bulk Lehmer pairs.

# Pre-Registration Protocol: Phase 1B — Universal Finite-$N_{\text{eff}}$ Weibull-Wall Atlas Across $U(N)$, $\zeta(\tfrac{1}{2}+it)$, and Open-GRH $GL(2)$ $L$-Functions

**Locked Timestamp:** 2026-11-30T14:50:00-05:00  
**Status:** FROZEN PRIOR TO PHASE-1B DATA GENERATION  
**Hardware:** System76 Pop!_OS — 24-core / 32-thread Intel Core i9-14900HX, 62 GiB RAM.

---

## 1. Scientific Objective & Core Post-RH Hypotheses

While classical RH and Dirichlet ($GL(1)$) GRH were formalized in Lean 4 on Nov 20–25, 2026, **two major analytic frontiers remain open**:
1. **GRH and Extreme Values for $GL(2)$ Automorphic $L$-Functions:** Holomorphic Hecke cusp forms ($\Delta$ of weight 12) and elliptic curves over $\mathbb{Q}$ ($E_{11\text{a1}}$ of rank 0, $E_{37\text{a1}}$ of BSD rank 1) lie strictly outside the Alpöge–Sernau $GL(1)$ theta-lift proof.
2. **The Finite-Height Fyodorov–Hiary–Keating (FHK) Paradox:** Even on $\zeta(\frac{1}{2}+it)$, numerical short-interval maxima lag asymptotic $N \to \infty$ FHK predictions ($p_{\text{FHK}}(y) = 4 e^{-2y} K_0(2 e^{-y}) \sim 2 y e^{-2y}$, $\xi = 0$) across all computationally accessible heights.

Under the **Keating–Snaith conductor dictionary**, an $L$-function of analytic conductor $\mathfrak{q}(L, T)$ at height $T$ corresponds to unitary matrix size
$$N_{\text{eff}}(L, T) = \frac{1}{2\pi} \ln \mathfrak{q}(L, T) = \begin{cases} \frac{1}{2\pi}\ln\!\left(\frac{T}{2\pi}\right) & \text{for } GL(1)\ \zeta(\frac{1}{2}+it), \\[6pt] \frac{1}{\pi}\ln\!\left(\frac{\sqrt{N_{\text{cond}}}\, T}{2\pi}\right) & \text{for } GL(2)\ L(\frac{1}{2}+it, f)\ \text{of level } N_{\text{cond}}. \end{cases}$$
Notice the crucial **degree-2 doubling factor** ($\frac{1}{\pi}$ vs. $\frac{1}{2\pi}$): at the *same* height $T$, a $GL(2)$ $L$-function has **twice** the effective unitary matrix dimension $N_{\text{eff}}$ of $\zeta(\frac{1}{2}+it)$!

### Frozen Predictions (Locked Prior to Execution)
1. **Universal Master Curve Across $U(N)$ ($N \le 64$), $GL(1)$, and Open-GRH $GL(2)$:**
   - Across Haar $U(N)$ for $N \in \{2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64\}$, Ferro–Segers declustered GPD tail indices $\hat{\xi}(N)$ remain **strictly negative ($\hat{\xi} < 0$, bounded Weibull domain)** and relax monotonically toward $0^-$ following the slow log-cascade law
     $$\xi_{\text{RMT}}(N) = -\frac{\alpha}{\ln N + \beta} \quad (\text{tested head-to-head against power law } -c N^{-\gamma}).$$
   - **Zero-Parameter Blind Transfer Test:** Freezing $(\hat{\alpha}, \hat{\beta})$ fitted **solely on Haar $U(N)$ random matrices**, the blind formula $\xi_{\text{RMT}}(N_{\text{eff}}(L, T))$ predicts the observed declustered $\hat{\xi}$ of **both** $\zeta(\frac{1}{2}+it)$ ($T \in [10^5, 10^{11}]$) **and** all three open-GRH $GL(2)$ $L$-functions ($\Delta$, $E_{11\text{a1}}$, $E_{37\text{a1}}$) within $|\hat{\xi}_{\text{obs}} - \xi_{\text{RMT}}(N_{\text{eff}})| \le 0.06$ across the overlapping $N_{\text{eff}} \in [1.5, 3.8]$ band—whereas plotting against $\ln T$ without the $GL(2)$ degree-2 factor breaks alignment!
2. **Beating Both Standard Gumbel AND Exact Asymptotic FHK Bessel-$K_1$ Out-of-Sample:**
   - On held-out 50% test splits of short-interval ($2\pi$) maxima across both $\zeta(\frac{1}{2}+it)$ ($T \le 10^{11}$) and $GL(2)$ $L$-functions ($\Delta$, $E_{11\text{a1}}$, $E_{37\text{a1}}$), finite-$N_{\text{eff}}$ **Weibull-GEV ($\xi < 0$)** reduces Kolmogorov–Smirnov (KS) error by **$\ge 35\%$ over standard Gumbel ($\xi=0$)** AND **$\ge 25\%$ over the exact asymptotic FHK Bessel-$K_1$ law** ($F_{\text{FHK}}(y) = 2 e^{-y} K_1(2 e^{-y})$ MLE-fitted for location & scale!).

---

## 2. Frozen Experimental Grid & Sample Sizes

### Part 1: Haar $U(N)$ Random Matrix Reference Atlas (`seed = 1000 + 37 * N`)
- **Dimensions:** $N \in \{2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64\}$ (11 scales spanning $1.4\text{ to } 44.4$ hard wall $N \ln 2$).
- **Samples:** `16,000` independent Mezzadri Haar $U(N)$ matrices for $N \le 24$; `8,000` for $N \in \{32, 48, 64\}$, evaluated on fine angular grids $G = \max(128, 4N)$ on $[0, 2\pi)$.

### Part 2: Classical $GL(1)$ $\zeta(\tfrac{1}{2}+it)$ Height Ladder ($T = 10^5 \to 10^{11}$)
- **Heights & $2\pi$-Block Counts (64 grid points per $2\pi$ interval):**
  - $T = 10^5$ ($N_{\text{eff}} = 1.54$): `6,000` blocks
  - $T = 10^7$ ($N_{\text{eff}} = 2.27$): `6,000` blocks
  - $T = 10^8$ ($N_{\text{eff}} = 2.64$): `6,000` blocks
  - $T = 10^9$ ($N_{\text{eff}} = 3.01$): `5,000` blocks
  - $T = 10^{10}$ ($N_{\text{eff}} = 3.37$): `4,000` blocks
  - $T = 10^{11}$ ($N_{\text{eff}} = 3.74$): `3,000` blocks

### Part 3: Open-GRH $GL(2)$ Automorphic $L$-Functions (Holomorphic Modular Form & Elliptic Curves)
Evaluated via Lavrik–Rubinstein Gaussian-smoothed Approximate Functional Equation (verified to $< 10^{-8}$ on LMFDB critical-line zeros prior to campaign execution), 64 grid points per $2\pi$ block:
1. **Ramanujan Delta $L(\frac{1}{2}+it, \Delta)$** (weight $k = 12$, level $N_{\text{cond}} = 1$, root number $\epsilon = +1$):
   - $T = 10^3$ ($N_{\text{eff}} = 1.61$, `3,000` blocks), $T = 5 \times 10^3$ ($N_{\text{eff}} = 2.13$, `3,000` blocks), $T = 2 \times 10^4$ ($N_{\text{eff}} = 2.57$, `2,500` blocks).
2. **Elliptic Curve `11a1` $L(\frac{1}{2}+it, E_{11\text{a1}})$** ($y^2 + y = x^3 - x^2 - 10x - 20$, weight $k = 2$, $N_{\text{cond}} = 11$, analytic rank $0$, $\epsilon = +1$):
   - $T = 10^3$ ($N_{\text{eff}} = 1.99$, `3,000` blocks), $T = 5 \times 10^3$ ($N_{\text{eff}} = 2.51$, `3,000` blocks), $T = 2 \times 10^4$ ($N_{\text{eff}} = 2.95$, `2,500` blocks).
3. **Elliptic Curve `37a1` $L(\frac{1}{2}+it, E_{37\text{a1}})$** ($y^2 + y = x^3 - x$, weight $k = 2$, $N_{\text{cond}} = 37$, BSD analytic rank $1$, $\epsilon = -1$):
   - $T = 10^3$ ($N_{\text{eff}} = 2.19$, `3,000` blocks), $T = 5 \times 10^3$ ($N_{\text{eff}} = 2.70$, `3,000` blocks), $T = 2 \times 10^4$ ($N_{\text{eff}} = 3.14$, `2,500` blocks).

---

## 3. Hostile Red-Team Ablations & GO / KILL Criteria

1. **Threshold & Declustering Sensitivity Ablation:** Report undeclustered $\hat{\xi}_{\text{raw}}$ alongside Ferro–Segers declustered $\hat{\xi}_{\text{decl}}$ across $q \in \{0.93, 0.95, 0.97\}$ AND parameter-free block-maxima $\hat{\xi}_{\text{GEV}}$.
2. **Asymptotic FHK Baseline (`2 e^{-y} K_1(2 e^{-y})`) vs. Weibull-GEV:** Fit both location-scale FHK and Weibull-GEV on the first 50% of blocks (`train`) and evaluate exact KS error on the held-out 50% (`test`).
3. **Pre-Registered GO Gate:**
   - All $U(N)$ ($N \le 64$), $\zeta(\frac{1}{2}+it)$ ($T \le 10^{11}$), and $GL(2)$ cells exhibit 95% bootstrap CIs for $\hat{\xi}_{\text{decl}}$ strictly $< 0$;
   - Blind RMT master curve $\xi_{\text{RMT}}(N_{\text{eff}})$ predicts both $GL(1)$ and $GL(2)$ $\hat{\xi}$ with MAE $\le 0.045$ (and outperforms naive $T$-matching without the $GL(2)$ factor of 2);
   - Held-out KS distance of Weibull-GEV beats standard Gumbel by $\ge 35\%$ AND beats exact asymptotic FHK Bessel-$K_1$ by $\ge 25\%$ averaged across $\zeta$ and $GL(2)$ cells.
4. **Pre-Registered KILL / PIVOT Gate:**
   - $GL(2)$ $L$-functions fail to collapse onto $\xi(N_{\text{eff}})$ (MAE $> 0.10$), OR exact asymptotic FHK Bessel-$K_1$ already matches or beats Weibull-GEV out-of-sample at $T \ge 10^{10}$.

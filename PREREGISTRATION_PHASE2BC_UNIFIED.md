# Pre-Registration Protocol: Phase 2B & 2C — Unified Curved-Hemisphere Free-$\nu$ TOI Droplet & $GL(2)$ Euler-Product Mechanism

**Locked Timestamp:** 2026-11-30T16:41:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION  
**Target Repository:** [`github.com/zeugirdoR/zeta-weibull-evt`](https://github.com/zeugirdoR/zeta-weibull-evt)

---

## 1. Phase 2B: Unifying Curved $I_{1/2}$ Hellinger Geometry + Free $\nu > 0$ + Secular FHK Detrending

Phase 2 ([`PHASE2_TOI_SCORECARD.md`](PHASE2_TOI_SCORECARD.md)) uncovered two sharp structural facts:
1. **Curved $I_{1/2}$ Beats Flat Parabola:** 2-parameter `TOI_SelfDual_2P` (which used the curved Hellinger separation $I_{1/2}(z) = 4(1 - e^{-z^2/8})$ at the hemisphere cutoff $I_{\max} = 2$) cut 3-parameter GEV's error in half on Ramanujan $\Delta_{12}$ (`0.0451 -> 0.0220`), whereas 3-parameter `TOI_FreeNu_3P` had used a flat quadratic $[1 - \frac{\nu}{2}z^2]_+^{1/\nu}$.
2. **Secular Drift at Low Heights ($T_0 = 1,000$):** Across 3,000 blocks starting at $T_0 = 1,000$, $t$ spans $[1{,}000,\ 19{,}850]$ (a $20\times$ height change), shifting the deterministic FHK leading trend $\mu_{\text{FHK}}(t) = \ln N_{\text{KS}}(t) - \frac{3}{4}\ln\ln N_{\text{KS}}(t)$ between the first-half training split and second-half test split.

### Unified Curved-Hemisphere Free-$\nu$ TOI Droplet ($\psi_{\text{Hemi}}(z; \nu)$)
Setting the Droplet horizon at the **exact Fisher–Rao Hellinger Equator** ($I_{\max} = 2$, $90^\circ$ orthogonality on the $I_{1/2} \in [0, 4)$ sphere, $z_{\max} = \sqrt{8\ln 2}$) and matching second derivatives $\psi''(0^-) = \psi''(0^+)$ yields a **$C^2$-smooth Curved TOI Droplet valid for ALL $\nu \in (0, \infty)$**:
$$\psi_{\text{Hemi}}(z; \nu) = \begin{cases} \exp\!\left(-\frac{z^2}{4\nu}\right), & z \le 0, \\[6pt] \left[1 - \frac{I_{1/2}(z)}{2}\right]_+^{1/\nu} = \left[2 e^{-z^2 / 8} - 1\right]_+^{1/\nu}, & 0 < z < \sqrt{8\ln 2}, \end{cases}$$
which **reduces identically to `TOI_SelfDual_2P` at $\nu = \frac{1}{2}$** while allowing $\nu \to 0^+$ smoothly at high $\zeta(s)$ heights and satisfying $\xi(\nu) = -\frac{\nu}{1+\nu}$ for every $\nu > 0$.

**Hostile Fairness Rule:** Subtract the parameter-free deterministic FHK drift $\mu_{\text{FHK}}(t_b) = \ln N_{\text{KS}}(t_b) - \frac{3}{4}\ln\ln N_{\text{KS}}(t_b)$ from **every block maximum identically before fitting ALL competing models** (`Gumbel_2P`, `FHK_2P`, `Weibull_GEV_3P`, `TOI_Curved_SelfDual_2P`, and `TOI_Curved_FreeNu_3P`).

---

## 2. Phase 2C: First-Principles Dissection of the $GL(2)$ Weibull Ceiling

Why did Phase 1B find that $GL(2)$ $L$-functions (`11a1`, `37a1`: $\hat{\xi} \approx -0.36$) exhibit a **stronger bounded Weibull index** than $U(N_{\text{KS}})$ and $\zeta(s)$ ($\hat{\xi} \to -0.22$)?

### Two Competing / Complementary Mechanisms at Good Primes $p$
For a degree-2 $L$-function, each good prime $p \nmid N_{\text{cond}}$ contributes conjugate $SU(2)$ Frobenius roots $e^{\pm i\alpha_p}$ ($\lambda_p = 2\cos\alpha_p$, governed by Sato–Tate $\frac{2}{\pi}\sin^2\alpha_p\,d\alpha_p$, which satisfies the Rankin–Selberg unit-variance identity $\mathbb{E}_{\text{ST}}[(2\cos\alpha_p)^2] = 1$):
$$\ell_p^{(2)}(\psi_p) = -\ln\left|\left(1 - p^{-1/2} e^{i(\psi_p + \alpha_p)}\right)\left(1 - p^{-1/2} e^{i(\psi_p - \alpha_p)}\right)\right|, \qquad \psi_p = t\ln p \bmod 2\pi.$$
Minimizing $(1 - 2r\cos(\psi+\alpha_p) + r^2)(1 - 2r\cos(\psi-\alpha_p) + r^2)$ with $r = p^{-1/2}$ reveals an **exact intra-prime bifurcation** at $|\cos\alpha_p| = \frac{2r}{1+r^2}$:
- Whenever $|\cos\alpha_p| < \frac{2p^{-1/2}}{1 + p^{-1}}$ (which holds for **86% of Sato–Tate mass at $p=2$**, and holds for **all three smallest primes $p=2, 3, 5$ of elliptic curve `11a1`**: $a_2=-2, a_3=-1, a_5=1$), the two conjugate roots cannot align with $+1$ and the per-prime maximum is capped at
  $$\max_{\psi \in [0, 2\pi)} \ell_p^{(2)}(\psi) = -\ln\!\big((1 - p^{-1})\sin\alpha_p\big),$$
  eliminating the $O(p^{-1/2})$ pole completely when $\alpha_p = \pi/2$ ($a_p = 0$)!
- Simultaneously, unlike an RMT matrix of double dimension $U(2K)$ (which has $2K$ independent eigenangles), both roots $e^{\pm i\alpha_p}$ of a $GL(2)$ prime are **phase-locked to the single time oscillator $\psi_p = t\ln p$**.

### Frozen Euler-Product Simulation Grid (`seed = 88000 + K_P`)
Across prime cutoffs $K_P \in \{12, 25, 50, 100\}$ primes, evaluate four fixed-curve Kronecker–Weyl Euler-product ensembles (`64` grid points per $2\pi$ block):
1. `GL1_Riemann`: $-\sum_{k=1}^{K_P} \ln|1 - p_k^{-1/2} e^{-i(\theta_k + t\ln p_k)}|$ (`6,000` blocks).
2. `GL2_Indep2_Control` (**Hostile RMT-Surrogate Control**): Two *independent* random phases $\theta_{k,1}, \theta_{k,2}$ per prime, scaled by $1/\sqrt{2}$ to match bulk variance $\frac{1}{2}\sum p^{-1}$ (`6,000` blocks) — isolates $2K_P$ independent oscillators vs. $K_P$ phase-locked prime oscillators.
3. `GL2_SatoTate_SU2`: Fixed-curve $SU(2)$ Sato–Tate conjugate pairs $e^{\pm i\alpha_p}$ sharing phase $\theta_k + t\ln p_k$ (`12` independent fixed Sato–Tate curves $\times\ 1,500$ blocks each, reporting mean $\hat{\xi}$ across curves so $\alpha_p$ is strictly constant along $t$!).
4. `GL2_11a1_Exact_Euler`: Exact arithmetic Frobenius angles $\alpha_p(11\text{a1})$ of elliptic curve $y^2 + y = x^3 - x^2 - 10x - 20$ (`6,000` blocks, skipping bad prime $p=11$ with $(1 - 11^{-1} e^{-i\psi})^{-1}$).

---

## 3. Pre-Registered GO / KILL Falsifiers

- **GO 2B:** On detrended $L$-function maxima across all 15 cells ($\zeta + GL(2)$), `TOI_Curved_FreeNu_3P` achieves the **lowest mean held-out KS error of all 5 models**, beating `FHK_2P` by **$\ge +45\%$** and outperforming `Weibull_GEV_3P`!
- **GO 2C:** Across $K_P \in \{12, 25, 50, 100\}$, both `GL2_SatoTate_SU2` and `GL2_11a1_Exact_Euler` exhibit a **strictly stronger Weibull ceiling** ($|\hat{\xi}|$ larger by $\ge 0.04$) than the $2K_P$-oscillator surrogate `GL2_Indep2_Control`, and `GL2_11a1_Exact_Euler` sits near the self-dual TOI regime $\hat{\xi} \in [-0.38, -0.30]$!
- **KILL:** If `GL2_SatoTate_SU2` and `GL2_11a1_Exact_Euler` collapse onto `GL2_Indep2_Control` (showing no excess Weibull compression from phase-locked $SU(2)$ prime factors), record the negative result cleanly.

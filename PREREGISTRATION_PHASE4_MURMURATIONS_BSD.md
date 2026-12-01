# Pre-Registration Protocol: Phase 4 — White-Box Unmasking of Elliptic-Curve Murmurations, Single-Curve BSD Rank Spectrometry ($r \in \{0, 1, 2, 3\}$), and Mestre–TOI Conductor Bounds

**Locked Timestamp:** 2026-11-30T20:42:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION (SHA-256 Manifest Locked Before Execution)  
**Target Repository:** [`github.com/zeugirdoR/zeta-weibull-evt`](https://github.com/zeugirdoR/zeta-weibull-evt)

---

## 1. Scientific Hypothesis & Theoretical Architecture

In 2022, He, Lee, Oliver, and Pozdnyakov (*"Murmurations of elliptic curves"*, `arXiv:2204.10140`) discovered that supervised machine-learning models trained on vectors of small-prime Frobenius traces $(a_2, a_3, \dots, a_{P_{\max}})$ accurately classify the Birch–Swinnerton-Dyer (BSD) rank of elliptic curves $E/\mathbb{Q}$, while conductor-window averages $\mathbb{E}[a_p \mid \mathrm{rank}(E)=r]$ form rank-dependent oscillating waves ("murmurations").

Building on Theorem 5.2 of [`paper/zeta_weibull_toi_preprint.pdf`](paper/zeta_weibull_toi_preprint.pdf), we pre-register a direct white-box analytical explanation and single-curve rank spectrometer:

### Proposition 4.1 (Zero-Training TOI–Weil BSD Rank Spectrometer & Mestre–TOI Conductor Bound)
For any modular elliptic curve $E/\mathbb{Q}$ of conductor $N_E$ and analytic rank $r_{\mathrm{an}}(E) = \operatorname{ord}_{s=1/2} L(s, E)$, let $G_\nu = w_\nu * w_\nu$ on $[-U, U]$ be the compact-support TOI Droplet convolution kernel with $w_\nu(u) = [1 - (2u/U)^2]_+^{1/\nu}$.
1. **Single-Curve Prime-Only Rank Estimator (Zero Training Parameters):** Evaluating the Riemann–Weil explicit formula at $t_0 = 0$ defines
   $$\hat{r}_{\nu, U}(E) \;:=\; \frac{\mathcal{W}_{\nu, U}(E; 0)}{\widehat{G}_\nu(0)} \;=\; \frac{G_\nu(0)\ln\!\bigl(\frac{N_E}{4\pi^2}\bigr) + \mathcal{I}_\infty(G_\nu) - 2\sum_{p^k \le e^U} \frac{\ln p}{p^{k/2}}\,\lambda_E(p^k)\,G_\nu(k\ln p)}{\widehat{G}_\nu(0)}.$$
   Under GRH for $L(s, E)$, $\hat{r}_{\nu, U}(E) = r_{\mathrm{an}}(E) + \sum_{\gamma_j \neq 0} \frac{\widehat{G}_\nu(\gamma_j)}{\widehat{G}_\nu(0)} \ge r_{\mathrm{an}}(E)$, where at the **self-dual TOI point $\nu = 1/2$**, off-central zero leakage $\widehat{G}_{1/2}(\gamma_j)/\widehat{G}_{1/2}(0)$ decays at **$O(\gamma_j^{-6})$** (vs. $O(\gamma_j^{-2})$ for classical Fejér $\nu = \infty$).
2. **White-Box Origin of ML Murmuration Weights:** At fixed conductor scale $\ln N_E$, $\hat{r}_{1/2, U}(E)$ is an exact linear functional of normalized Frobenius traces $\frac{a_p}{\sqrt{p}}$ ($p \le e^U$) with analytical weights
   $$w_p^{\mathrm{TOI}}(U) \;=\; -\frac{2\ln p}{\widehat{G}_{1/2}(0)}\,G_{1/2}(\ln p).$$
   Consequently, a supervised linear/ridge regressor $\hat{r}_{\mathrm{ML}}(E) = b_0 + b_N \ln N_E + \sum_{p \le P_{\max}} \beta_p \frac{a_p}{\sqrt{p}}$ trained to predict $r_{\mathrm{an}}(E)$ must recover $\beta_p \approx w_p^{\mathrm{TOI}}(\ln P_{\max})$ without any free shape tuning.
3. **Conditional Mestre–TOI Minimum-Conductor Bound:** Under GRH for $L(s, E)$, maximizing over $(U, \nu)$ subject to integer Hasse bounds $|a_p| \le \lfloor 2\sqrt{p}\rfloor$ yields a closed-form lower bound $N_{\min}^{\mathrm{TOI}}(r)$ on the conductor of any elliptic curve of analytic rank $\ge r$.

---

## 2. Frozen Three-Part Empirical Campaign

1. **Part 4A (Mestre–TOI Minimum-Conductor Bounds Across $r \in \{0, 1, 2, 3, 4\}$):** Compare conditional explicit-formula conductor lower bounds $N_{\min}(r)$ from Fejér ($\nu = \infty$) vs. Self-Dual TOI ($\nu = 1/2$) and Free-$\nu$ TOI against true minimal conductors (`11, 37, 389, 5077, 234446`).
2. **Part 4B (`600+` Dokchitser-Certified Semistable Isogeny Classes Spanning BSD Ranks $r \in \{0, 1, 2, 3\}$):**
   - Deterministically scan minimal semistable Weierstrass equations ($\gcd(|c_4|, |\Delta|) = 1$, exact conductor $N_E = \operatorname{rad}(|\Delta|) \le 60{,}000$), certify every curve via Dokchitser AFE $X$-invariance ($< 10^{-11}$) and exact central derivatives $L^{(k)}(\frac{1}{2}, E)$ ($k = 0,1,2,3$), and deduplicate by isogeny class $(N_E, a_2, \dots, a_{97})$.
   - Across prime budgets $P_{\max} \in \{23, 53, 97, 199\}$ ($U \in \{3.20, 4.00, 4.60, 5.30\}$) on a stratified 50% train / 50% held-out test split (`seed = 20261201`), compare zero-training `Fejer_Explicit_0P`, `Gaussian_Explicit_0P`, and **`TOI_SelfDual_0P` ($\nu = 1/2$)** head-to-head against supervised **`Murmuration_Ridge_ML`** and **`Murmuration_MLP_Neural`** (2-layer GELU PyTorch MLP) on held-out rank MAE, parity-blind exact accuracy, and root-number-parity-aware exact accuracy.
3. **Part 4C (Murmuration Wave & ML Weight Alignment Audit):** Compute empirical murmuration curves $\mathbb{E}[a_p \mid r_{\mathrm{an}}(E)=r]$ across $p \le 293$ and measure Pearson correlation between the supervised ML feature weights $\hat{\beta}_p$ (on $\frac{a_p}{\sqrt{p}}$) and our zero-training analytical profile $w_p^{\mathrm{TOI}}(U)$.

---

## 3. Pre-Registered GO / KILL Criteria

- **GO 4A (Single-Curve BSD Spectrometry vs. Classical Explicit Kernels):** Across held-out test curves spanning $r \in \{0, 1, 2, 3\}$ at $P_{\max} = 97$ ($25$ primes, $U = 4.60$), zero-training `TOI_SelfDual_0P` achieves **$\ge 2.0\times$ lower rank MAE than `Fejer_Explicit_0P`** AND **$\ge 90\%$ parity-blind exact integer rank accuracy** ($\ge 97\%$ with root-number parity).
- **GO 4B (Zero-Training White-Box TOI vs. Trained Black-Box Murmuration Neural Net):** Zero-training `TOI_SelfDual_0P` matches or beats the held-out rank MAE and exact classification accuracy of the supervised 2-layer `Murmuration_MLP_Neural` trained on the 50% training set at $P_{\max} \in \{53, 97\}$.
- **GO 4C (White-Box Weight Recovery):** Supervised ridge weights $\hat{\beta}_p$ learned solely from empirical $(N_E, a_p, r_{\mathrm{an}})$ training data correlate with the zero-parameter theoretical TOI–Weil kernel $w_p^{\mathrm{TOI}}(U)$ at **Pearson $r \ge 0.88$**.
- **KILL:** If any GO criterion fails, report the exact discrepancy without retuning horizons, seeds, or network architectures.

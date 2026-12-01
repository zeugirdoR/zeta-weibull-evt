# Pre-Registration Protocol: Phase 3 — All-$d$ Langlands Symmetric-Power Wall Theorem, Open-GRH $GL(3)$ Critical-Line Atlas, and the TOI–Weil Positivity Criterion

**Locked Timestamp:** 2026-11-30T19:08:00-05:00  
**Status:** FROZEN PRIOR TO DATA GENERATION  
**Target Repository:** [`github.com/zeugirdoR/zeta-weibull-evt`](https://github.com/zeugirdoR/zeta-weibull-evt)

---

## 1. Two Exact Analytic Theorems Across $GL(d)$ ($d \ge 1$)

### Theorem 1 (Unconditional All-$d$ Langlands Symmetric-Power Wall Contraction)
Let $E/\mathbb{Q}$ be any non-CM elliptic curve (such as `11a1` or `37a1`). By Newton–Thorne (2021), the symmetric powers $L(s, \operatorname{Sym}^{d-1} E)$ are cuspidal automorphic $GL(d)$ $L$-functions for all $d \ge 1$, with unramified Frobenius trace $\lambda_p^{(d)} = U_{d-1}(\cos\alpha_p) = \frac{\sin(d\alpha_p)}{\sin\alpha_p}$. By Barnet-Lamb–Geraghty–Harris–Taylor Sato–Tate equidistribution ($\frac{2}{\pi}\sin^2\alpha\,d\alpha$) and Kronecker–Weyl linear independence of $\{\ln p\}$, the truncated Euler log-polynomial $\mathcal{L}_X^{(d)}(t)$ satisfies **unconditionally for every $d \ge 1$**:
1. **Rank-Invariant Bulk Variance:** $\lim_{X \to \infty} \frac{\operatorname{Var}_t(\mathcal{L}_X^{(d)})}{\frac{1}{2}\ln\ln X} = \frac{2}{\pi}\int_0^\pi \sin^2(d\alpha)\,d\alpha = 1$.
2. **Closed-Form Monotonic Contraction of the Deterministic Hard Wall:**
   $$\lim_{X \to \infty} \frac{\sup_{t \in \mathbb{R}} \mathcal{L}_X(\tfrac{1}{2}+it, \operatorname{Sym}^{d-1} E)}{\sup_{t \in \mathbb{R}} \mathcal{L}_X(\tfrac{1}{2}+it, \zeta)} \;=\; \kappa_d \;=\; \begin{cases} 1, & d = 1, \\[6pt] \dfrac{4d}{\pi(d^2 - 1)}\cot\!\left(\dfrac{\pi}{2d}\right), & d \ge 2, \end{cases}$$
   strictly decreasing $1 \searrow \frac{8}{3\pi} \approx 0.84883 \searrow \frac{3\sqrt{3}}{2\pi} \approx 0.82699 \searrow \dots \searrow \frac{8}{\pi^2} \approx 0.81057$, tighter even than generic complex Haar $SU(d)$ ($\to \frac{\sqrt{\pi}}{2} \approx 0.88623$).

### Theorem 2 (The TOI Droplet–Weil Positivity Criterion for the Grand Riemann Hypothesis on $GL(d)$)
For any self-dual cuspidal automorphic representation $\pi$ on $GL(d)$, let $w_\nu(u) = [1 - (2u/U)^2]_+^{1/\nu}$ be the compact-support TOI Droplet amplitude on $[-U/2, U/2]$ and $g_\nu = w_\nu * w_\nu$ on $[-U, U]$. Then $g_\nu(\ln n)$ restricts the Guinand–Weil explicit formula to a **strictly finite sum over prime powers $p^k \le e^U$** while its Fourier–Mellin transform is a pure square on the critical line:
$$\widehat{g}_\nu(\gamma) \;=\; \pi\,\Gamma\!\left(1 + \frac{1}{\nu}\right)^{\!2} \frac{U^2}{4}\left(\frac{4}{U\gamma}\right)^{\!\frac{2}{\nu}+1} \Bigl[J_{\frac{1}{\nu}+\frac{1}{2}}\!\Bigl(\frac{U\gamma}{2}\Bigr)\Bigr]^2 \;\ge\; 0 \qquad (\forall \gamma \in \mathbb{R}).$$
At the self-dual point $\nu = 1/2$, $\widehat{g}_{1/2}(\gamma)$ is elementary with $O(\gamma^{-6})$ spectral tail decay ($10^4\times$ faster leakage suppression at $U\gamma/2 = 10$ than Fejér's $\nu=\infty$ triangle kernel $O(\gamma^{-2})$). The **Grand Riemann Hypothesis** holds for $L(s, \pi)$ if and only if the shifted TOI–Weil functional $\mathcal{W}_{\nu, U}(\pi; t_0) = \sum_{\rho} \widehat{g}_\nu(\gamma_\rho - t_0)$ (computed purely from finite primes $p^k \le e^U$ plus the archimedean Gamma integral) is $\ge 0$ for all $U > 0$ and $t_0 \in \mathbb{R}$.

---

## 2. Frozen Three-Part Empirical Campaign

1. **Part 3A (Langlands Tower $d \in \{1, 2, 3, 4, 6\}$ Euler Simulation, `seed = 99000 + d`):** Across $K_P = 60$ primes ($p \le 281$), evaluate $\kappa_d$, bulk std, and declustered $\hat{\xi}_{0.95}$ across (i) $\operatorname{Sym}^{d-1}$ Sato–Tate (`12` curves $\times\ 1,500$ blocks), (ii) exact `11a1` Langlands tower $\operatorname{Sym}^{d-1}(\texttt{11a1})$ (`6,000` blocks), and (iii) generic Haar $SU(d)$ (`12` curves $\times\ 1,500$ blocks).
2. **Part 3B (True Critical-Line Open-GRH $GL(3)$ Automorphic Evaluation):** Extend `fast_lfunc_evt.cpp` with Dokchitser-verified ($< 10^{-11}$ $X$-invariance) Lavrik AFE evaluation for degree-3 Gelbart–Jacquet lifts **`gl3_11a1` ($L(s, \operatorname{Sym}^2(\texttt{11a1}))$, conductor $121$)** and **`gl3_37a1` ($L(s, \operatorname{Sym}^2(\texttt{37a1}))$, conductor $1369$)** across `2,000` $2\pi$-blocks at $T_0 \in \{200, 800\}$, testing declustered $\hat{\xi}$ and held-out KS error of `TOI_Curved_SelfDual_2P` & `TOI_Curved_FreeNu_3P` vs. `Gumbel_2P` and `FHK_2P`.
3. **Part 3C (Explicit TOI–Weil Positivity & Rogue-Zero Injection Audit):** Compute $\mathcal{W}_{1/2, U}(\pi; t_0)$ purely from finite primes + archimedean Gamma integrals across $\zeta(s)$, `11a1` ($GL(2)$), and $\operatorname{Sym}^2(\texttt{11a1})$ ($GL(3)$), and benchmark off-line rogue-zero detection sensitivity ($\rho_{\text{rogue}} = \frac{1}{2} \pm 0.22 + i t_0$) of Self-Dual TOI ($\nu=1/2$, $O(\gamma^{-6})$) vs. classical Fejér ($\nu=\infty$, $O(\gamma^{-2})$).

---

## 3. Pre-Registered GO / KILL Criteria

- **GO 3A:** Empirical $\hat{\kappa}_d$ matches theoretical $\frac{4d}{\pi(d^2-1)}\cot(\frac{\pi}{2d})$ within $0.015$ across $d \in \{2,3,4,6\}$, and all $\operatorname{Sym}^{d-1}$ ($d \ge 2$) sit strictly deeper in the Weibull domain than $GL(1)$ by $\ge 0.05$.
- **GO 3B:** On true critical-line open-GRH $GL(3)$ $L$-functions (`Sym^2(11a1)` and `Sym^2(37a1)`), 95% CIs of $\hat{\xi}$ sit strictly $< -0.20$, and `TOI_Curved_FreeNu_3P` (and 2P Self-Dual TOI) beat `FHK_2P` and `Gumbel_2P` by $\ge +35\%$ out-of-sample KS error.
- **GO 3C:** Finite-prime $\mathcal{W}_{1/2, U}(\pi; t_0)$ remains strictly $> 0$ across all tested real shifts $t_0$ on $\zeta$, `11a1`, and $\operatorname{Sym}^2(\texttt{11a1})$, while achieving $\ge 3\times$ sharper spectral concentration (sidelobe suppression) than Fejér in the off-line rogue-zero test.

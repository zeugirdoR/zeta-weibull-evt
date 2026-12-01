# `zeta-weibull-evt`: Finite-Conductor Weibull Walls & Arithmetic Excess Across $U(N)$, $\zeta(\tfrac{1}{2}+it)$, and Open-GRH $GL(2)$ $L$-Functions

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Pre-Registered](https://img.shields.io/badge/Methodology-Pre--Registered%20%26%20Red--Teamed-success.svg)](PREREGISTRATION_PHASE1B_EVT.md)

**Author:** Carlos C. Rodríguez ([omega0.xyz/omega8008](https://omega0.xyz/omega8008) · [github.com/zeugirdoR](https://github.com/zeugirdoR))  
**Methodological Lineage:** [`creative-diffusion`](https://github.com/zeugirdoR/creative-diffusion) · [`wall-tail-selection`](https://github.com/zeugirdoR/wall-tail-selection) · Companion PQC Repo: [`droplet-lwe`](https://github.com/zeugirdoR/droplet-lwe)  
**Manuscript Preprint (PDF & LaTeX):** [`paper/zeta_weibull_toi_preprint.pdf`](paper/zeta_weibull_toi_preprint.pdf) · [`paper/zeta_weibull_toi_preprint.tex`](paper/zeta_weibull_toi_preprint.tex)

![Convergence of zeta(1/2+it) onto Haar U(N_KS), Open-GRH GL(2) Arithmetic Excess, and Hostile Threshold Ablations](keating_snaith_arithmetic_excess.png)

---

## 1. Scientific Motivation: Resolving the Finite-Height FHK Paradox in the Post-RH Landscape

Even following the November 2026 formalization of classical RH and Dirichlet ($GL(1)$) GRH, **two central problems on critical-line $L$-function landscapes remain open**:
1. **Open-GRH $GL(2)$ Automorphic $L$-Functions:** Holomorphic Hecke cusp forms (such as Ramanujan's weight-12 $\Delta$) and elliptic curves over $\mathbb{Q}$ (`11a1` of rank 0; `37a1` of Birch–Swinnerton-Dyer analytic rank 1) lie outside the $GL(1)$ theta-lift formalization.
2. **The Computational Fyodorov–Hiary–Keating (FHK) Paradox:** Asymptotically ($N \to \infty$), short-interval ($2\pi$) maxima of $\log|\zeta(\frac{1}{2}+it)|$ follow the FHK Gaussian Multiplicative Chaos freezing law
   $$F_{\text{FHK}}(y) = 2 e^{-y} K_1(2 e^{-y}), \qquad 1 - F_{\text{FHK}}(y) \sim 2 y e^{-2y} \quad (\text{tail index } \xi = 0).$$
   Yet across all accessible numerical heights ($T \le 10^{20}+$), raw empirical maxima systematically lag asymptotic Gumbel/FHK predictions and exhibit severe local excursion clustering.

Using **Ferro–Segers extremal-index declustering** ($\hat{\theta} \in [0.05, 0.38]$) paired with multi-threshold Generalized Pareto Distribution (GPD) tail-index auditing (`152,000` Haar $U(N)$ matrices across $N \in [2, 64]$ and `53,500` critical-line $2\pi$ blocks across $\zeta(s)$ up to $T = 10^{11}$ and three open-GRH $GL(2)$ families), this repository establishes a **two-component finite-conductor Weibull law**:

$$\xi_L(T) = \underbrace{-\frac{\alpha}{\ln N_{\text{KS}}(L, T) + \beta}}_{\text{Universal RMT Log-Cascade Wall}} + \underbrace{\Delta\xi_{\text{arith}}(L, T)}_{\text{Euler-Product / Sato–Tate Excess} < 0}, \qquad N_{\text{KS}}(L, T) = \ln\mathfrak{q}(L, T).$$

![Out-of-Sample KS Error Comparison Against Both Standard Gumbel and Exact MLE-Fitted FHK Bessel-K1](universal_weibull_collapse.png)

---

## 2. Headline Empirical Findings (All Pre-Registered Before Execution)

1. **Universal Bounded Weibull Domain (`26 / 26` Scales Strictly $\hat{\xi} < 0$):**
   - Across Haar $U(N)$ ($N \in [2, 64]$), $\hat{\xi}(N)$ relaxes **logarithmically** rather than algebraically ($\xi_{\text{RMT}}(N) = -\frac{0.876}{\ln N + 1.739}$ for $N \ge 4$, beating power-law $-c N^{-\gamma}$ by $2.2\times$ lower RMSE). Even at $N = 64$ (hard deterministic wall $64 \ln 2 = 44.36$), $\hat{\xi}(64) = -0.155\ [-0.180, -0.135]$ remains deeply Weibull-bounded because $\ln N$ grows glacially.
2. **Crushes Both Standard Gumbel AND Exact Asymptotic FHK Bessel-$K_1$ Out-of-Sample (`15 / 15` Cells):**
   - Evaluated strictly on held-out 50% block-maxima test splits, finite-scale **Weibull-GEV ($\xi < 0$)** cuts Kolmogorov–Smirnov error by **`+51.5%` vs. Standard Gumbel** and **`+43.6%` vs. exact MLE-fitted FHK Bessel-$K_1$** (`+29.5%` to `+73.0%` on $\zeta(\frac{1}{2}+it)$ up to $T = 10^{11}$; `+15.2%` to `+57.7%` across Ramanujan $\Delta_{12}$, `11a1`, and `37a1`).
3. **Monotonic Convergence of $\zeta(\frac{1}{2}+it)$ onto $U(N_{\text{KS}})$ & $GL(2)$ Sato–Tate Ordering:**
   - Honest pre-registration auditing caught both the Keating–Snaith $2\pi$ spacing cancellation ($N_{\text{KS}} = \ln\mathfrak{q}$ rather than $\frac{1}{2\pi}\ln\mathfrak{q}$) and a real **arithmetic Weibull excess** $\Delta\xi_{\text{arith}}(L, T) < 0$:
   - On $\zeta(\frac{1}{2}+it)$, $\Delta\xi_{\text{arith}}$ shrinks by **$2.5\times$** from `-0.123` ($T = 10^5$) down to **`-0.039` / `-0.049`** ($T = 10^{10}\text{–}10^{11}$), visibly converging onto the Haar $U(N_{\text{KS}})$ curve
   - Across $GL(2)$ families at $T \in [10^3, 2 \times 10^4]$, $\hat{\xi}$ orders systematically by small-prime Euler / Sato–Tate rigidity: $\zeta(s)$ (`-0.25`) $>$ Ramanujan $\Delta_{12}$ (`-0.29`) $>$ Elliptic `11a1` (`-0.35`, rank 0) $\approx$ Elliptic `37a1` (`-0.37`, BSD rank 1).

| Family & GRH Status | $T$ Range | $N_{\text{KS}} = \ln\mathfrak{q}$ | Declustered $\hat{\xi}_{0.95}$ | RMT $\xi_{\text{RMT}}(N_{\text{KS}})$ | Arithmetic Excess $\Delta\xi_{\text{arith}}$ | Held-Out KS Gain vs. FHK |
|---|---|---:|---:|---:|---:|---:|
| **Haar $U(N)$** *(RMT Reference)* | $N = 4 \to 64$ | $4.00 \to 64.00$ | `-0.288 -> -0.155` | `-0.280 -> -0.149` | `0.000` *(reference)* | Up to `+30.2%` |
| **$GL(1)$ $\zeta(\frac{1}{2}+it)$** *(RH proved)* | $10^5 \to 10^{11}$ | $9.67 \to 23.49$ | `-0.342 -> -0.228` | `-0.219 -> -0.179` | **`-0.123 -> -0.039`** | **`+29.5%` to `+73.0%`** |
| **$GL(2)$ Ramanujan $\Delta_{12}$** *(GRH Open)* | $10^3 \to 2\times 10^4$ | $10.13 \to 16.12$ | `-0.283 -> -0.284` | `-0.216 -> -0.194` | `-0.067 -> -0.090` | **`+15.2%` to `+37.0%`** |
| **$GL(2)$ Elliptic `11a1` (rk 0)** *(GRH Open)* | $10^3 \to 2\times 10^4$ | $12.53 \to 18.52$ | `-0.350 -> -0.351` | `-0.205 -> -0.188` | `-0.145 -> -0.163` | **`+28.9%` to `+50.8%`** |
| **$GL(2)$ Elliptic `37a1` (BSD rk 1)** *(GRH Open)* | $10^3 \to 2\times 10^4$ | $13.74 \to 19.73$ | `-0.368 -> -0.377` | `-0.201 -> -0.186` | `-0.167 -> -0.191` | **`+35.6%` to `+57.7%`** |

---

## 3. Phase 2: Direct TOI Droplet ($\eta_\nu$) & Fair 2-Parameter Self-Dual ($\nu = \tfrac{1}{2}$) Validation

Under the **Theory of Ignorance / Bounded Information Geometry** (`arXiv:2603.13613`), integrating the compact-support Droplet measure $\eta_\nu(x) \propto [1 - \beta \nu I_\delta(x:t_0)]_+^{1/\nu}$ near its horizon yields an **exact bijection between the TOI deformation parameter $\nu$ and the Weibull tail index $\xi$**:
$$\xi(\nu) = -\frac{\nu}{1 + \nu} \qquad \left(\text{at self-dual } \nu = \tfrac{1}{2} \iff \xi = -\tfrac{1}{3} \approx -0.3333\right).$$

To refute the objection that 3-parameter Weibull-GEV beat 2-parameter Gumbel/FHK merely via an extra free shape parameter, [Phase 2](PHASE2_TOI_SCORECARD.md) ([`PREREGISTRATION_PHASE2_TOI_DROPLET.md`](PREREGISTRATION_PHASE2_TOI_DROPLET.md)) locked **$\nu = \frac{1}{2}$** (leaving **only 2 free parameters**: mode $t_0$ and scale $s$, fitted via bounded $I_{1/2}$ Hellinger separation):
- **Fair 2-Parameter Fight Won (`+35.5%` vs. 2P Gumbel, `+27.8%` vs. 2P FHK):** Across all 15 $L$-function cells, 2-parameter Curved Self-Dual TOI (`0.0616` mean KS) decisively beat both 2-parameter Gumbel (`0.0955`) and 2-parameter FHK (`0.0853`).
- **2-Parameter Curved $I_{1/2}$ TOI Even Beats 3-Parameter GEV on Open-GRH $GL(2)$:** On **6 out of 9** $GL(2)$ cells (`Ramanujan_Delta` and `Elliptic_11a1`), 2-parameter Curved Self-Dual TOI outperformed 3-parameter `Weibull-GEV`, **cutting KS error in half on Ramanujan $\Delta_{12}$** (`0.0854 -> 0.0479` at $T=5\text{k}$; `0.0451 -> 0.0220` at $T=20\text{k}$), while 3-parameter Free-$\nu$ TOI beat GEV at high zeta heights ($T = 10^{11}$: `0.0172` vs. `0.0221`) and tracked GPD $\hat{\xi}$ across all 26 scales at **$r = 0.80$**.

![Phase-2 Fair 2-Parameter Self-Dual TOI Droplet Validation & TOI-EVT Bijection Check](phase2_toi_droplet_validation.png)

### Phase 2B & 2C: Unified Curved-Hemisphere Free-$\nu$ TOI & First-Principles $SU(2)$ Sato–Tate Frustration ([`PHASE2BC_SCORECARD.md`](PHASE2BC_SCORECARD.md))
- **Phase 2B (Secular FHK Detrending + Curved Hemisphere `[2 exp(-z^2/8) - 1]_+^(1/nu)`):** Subtracting the parameter-free deterministic FHK secular drift $\mu_{\text{FHK}}(t) = \ln N_{\text{KS}}(t) - \frac{3}{4}\ln\ln N_{\text{KS}}(t)$ identically for all models cuts mean held-out KS error of `TOI_Curved_FreeNu_3P` to **`0.0261` across all 15 cells** (**`+58.4%` vs. Gumbel**, **`+49.3%` vs. exact FHK Bessel-$K_1$**, beating 3-parameter GEV on `11a1(5k, 20k)` and `zeta(10^9, 10^11)`, and recovering $\xi(\hat{\nu}) = \mathbf{-0.333}$ on `11a1(20k)`).
- **Phase 2C (Intra-Prime $SU(2)$ Sato–Tate Spike Bifurcation):** Whenever $|\cos\alpha_p| < \frac{2p^{-1/2}}{1+p^{-1}}$ (86% of Sato–Tate mass at $p=2$, and all three smallest primes $p=2,3,5$ on `11a1`), conjugate Frobenius roots $e^{\pm i\alpha_p}$ repel across $+1$, capping the per-prime spike at $-\ln((1 - p^{-1})\sin\alpha_p)$ and driving fixed-curve $SU(2)$ (`-0.308`) and exact `11a1` (`-0.363`) Euler products far deeper into the Weibull regime than matched-variance $GL(1)$ (`-0.219`) and $2K_P$-oscillator controls (`-0.168`).

![Phase 2B Unified Curved-I1/2 TOI & Phase 2C First-Principles SU(2) Sato-Tate Dissection](phase2bc_unified_sato_tate.png)

### Phase 3: Climbing the Langlands Tower ($GL(d)$), Open-GRH $GL(3)$, and the TOI–Weil Positivity Criterion ([`PHASE3_GLD_SCORECARD.md`](PHASE3_GLD_SCORECARD.md))
- **Theorem 1 (Unconditional All-$d$ Langlands Symmetric-Power Wall Contraction):** By Newton–Thorne functoriality ($L(s, \operatorname{Sym}^{d-1} E)$ cuspidal on $GL(d)$ for all $d \ge 1$) and Sato–Tate equidistribution, bulk critical-line variance $\frac{1}{2}\ln\ln X$ is strictly $d$-invariant while the deterministic Euler-product supremum contracts monotonically in closed form:
  $$\kappa_d = \frac{4d}{\pi(d^2 - 1)}\cot\!\left(\frac{\pi}{2d}\right) \qquad \left(1 \searrow \frac{8}{3\pi} \approx 0.8488 \searrow \frac{3\sqrt{3}}{2\pi} \approx 0.8270 \searrow \dots \searrow \frac{8}{\pi^2} \approx 0.8106\right).$$
- **Open-GRH $GL(3)$ Critical-Line Automorphic Atlas (`Sym^2(11a1)` & `Sym^2(37a1)`):** Across `6,100` critical-line $2\pi$-blocks ($N_{\mathrm{KS}} \in [25.2, 27.2]$), upper $95\%$ CIs of $\hat{\xi}$ sit $\le -0.200$, and `TOI_Curved_FreeNu_3P` cuts held-out KS error by **`+38.0%` vs. FHK Bessel-$K_1$** (`0.0513 -> 0.0318`) and **`+51.5%` vs. Gumbel** (`0.0655 -> 0.0318`), cutting FHK error by **`67.0%`** on `Sym^2(37a1)` (`0.0722 -> 0.0238`).
- **Theorem 2 (Self-Dual TOI Droplet–Weil Positivity Criterion & Prime-Only BSD Rank Tomography):** Self-convolving $w_{1/2}(u) = [1 - (2u/U)^2]_+^2$ yields an entire pure-square spherical-Bessel spectral filter $\widehat{G}_{1/2}(\gamma) = O(\gamma^{-6}) \ge 0$ (`22.6x` sidelobe suppression over Fejér's $O(\gamma^{-2})$ kernel). Using **only the 9 primes $p \le 23$** ($U = 3.2$), $\mathcal{W}_{1/2, U}(\pi; t_0)/\widehat{G}_{1/2}(0)$ stays strictly positive across $GL(1), GL(2), GL(3)$ and reads off Birch–Swinnerton-Dyer central rank to three-digit accuracy (`0.0000` on $\zeta$, `0.0004` on `11a1`, `0.0044` on `Sym^2(11a1)`, and **`1.0016`** on BSD rank-1 `37a1`).

![Phase 3 All-d Langlands Tower, Open-GRH GL(3) Critical-Line Atlas, and TOI-Weil Prime-Only Zero Tomography](phase3_gld_tower_and_weil.png)

### Phase 4: Unmasking Elliptic-Curve Murmurations, Single-Curve BSD Spectrometry ($r \in \{0,1,2,3\}$), and Mestre–TOI Conductor Bounds ([`PHASE4_MURMURATIONS_SCORECARD.md`](PHASE4_MURMURATIONS_SCORECARD.md))
- **Exact Integer Mestre–TOI Minimal Conductors (`1.48x–2.20x` Tighter Than Fejér):** With zero free shape parameters, Self-Dual TOI ($\nu = 1/2$) proves conditional minimal conductors $N_{\min}(0) \ge \mathbf{10.39} \implies N_E \ge \mathbf{11}$ (`11a1`) and $N_{\min}(1) \ge \mathbf{36.09} \implies N_E \ge \mathbf{37}$ (`37a1`), tight to the exact integer minimal conductors over $\mathbb{Q}$, and improves Fejér up to $2.20\times$ at rank $4$ (`71,787` vs. `32,569`).
- **Zero-Training Single-Curve BSD Rank Spectrometry (`771` Certified Semistable Isogeny Classes, $r \in \{0,1,2,3\}$):** At $p \le 199$ ($46$ primes, $U = 5.3$), zero-training `TOI_SelfDual_0P` achieves **`MAE = 0.0812`** (`95.9%` parity-blind / **`99.74%` parity-aware accuracy**), outperforming classical Fejér (`0.1115`), supervised Ridge ML (`0.1084`), and a 2-layer GELU neural network (`0.1620`).
- **White-Box Origin of Murmurations (`r = 0.937`):** Supervised ML prime weights learned purely from $(N_E, a_p, r)$ training data recover the zero-parameter analytical TOI–Weil kernel $w_p^{\mathrm{TOI}}(U)$ at **Pearson $r = 0.908$ ($p \le 97$) and $r = 0.937$ ($p \le 199$)**.

![Phase 4 White-Box Unmasking of Elliptic-Curve Murmurations & Single-Curve BSD Spectrometry](phase4_murmurations_and_bsd.png)

---

## 4. Repository Contents & Reproducing Everything (~6 Minutes Total on 24 Cores)

- [`PREREGISTRATION_PHASE1B_EVT.md`](PREREGISTRATION_PHASE1B_EVT.md) — Frozen Phase-1B protocol, hypotheses, and Go/Kill criteria committed before data generation.
- [`fast_lfunc_evt.cpp`](fast_lfunc_evt.cpp) — Multi-threaded AVX2/OpenMP C++17 critical-line engine:
  - Block phasor-recurrence Riemann–Siegel evaluator for $\zeta(\frac{1}{2}+it)$ up to $T = 10^{12}$.
  - Tile-streamed Lavrik–Rubinstein Gaussian Approximate Functional Equation for Ramanujan $\Delta_{12}$ (via Jacobi's sparse cube identity in `__int128`) and Weierstrass elliptic curves $E/\mathbb{Q}$, verified to $10^{-10}\text{–}10^{-17}$ on LMFDB critical-line zeros (`./fast_lfunc_evt verify_zeros`).
- [`run_phase1b_atlas.py`](run_phase1b_atlas.py) & [`plot_keating_snaith_excess.py`](plot_keating_snaith_excess.py) — Full atlas runner, exact FHK Bessel-$K_0/K_1$ MLE fitter, multi-threshold declustering ablations, and figure generators.
- [`PHASE1B_SCORECARD.md`](PHASE1B_SCORECARD.md) & [`results_phase1b_atlas.json`](results_phase1b_atlas.json) — Complete empirical tables and raw JSON outputs.
- [`smoke_test_b2/`](smoke_test_b2/) — Initial scouting Smoke Test B2 (`T = 10^5..10^8`, `U(4..12)`).

### Quickstart
```bash
# 1. Compile the OpenMP C++17 GL(1)/GL(2) L-function engine & verify LMFDB zeros
g++ -O3 -march=native -fopenmp -std=c++17 fast_lfunc_evt.cpp -o fast_lfunc_evt
./fast_lfunc_evt verify_zeros

# 2. Run the full 26-scale Haar U(N), Zeta(10^5..10^11), and Open-GRH GL(2) Atlas (~3.3 minutes)
python3 run_phase1b_atlas.py
python3 plot_keating_snaith_excess.py
```

---

## License
MIT License — see [`LICENSE`](LICENSE).

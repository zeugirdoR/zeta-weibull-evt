# Pre-Registration Protocol: Phase 2 — Direct TOI Droplet ($\eta_{\nu}$) & Bounded $I_{1/2}$ Estimation on $L$-Function Maxima

**Locked Timestamp:** 2026-11-30T16:00:00-05:00  
**Status:** FROZEN PRIOR TO PHASE-2 EXECUTION  
**Target Repository:** [`github.com/zeugirdoR/zeta-weibull-evt`](https://github.com/zeugirdoR/zeta-weibull-evt)

---

## 1. Mathematical Foundation: Exact TOI–EVT Bijection & Why Unbounded KL-MLE Distorts $GL(2)$ Maxima

In the **Theory of Ignorance / Bounded Information Geometry** (`arXiv:2603.13613`), finite-information inference deforms unbounded exponential families ($\nu = 0$) into compact-support **Droplet measures** ($\nu > 0$):
$$\eta_\nu(x) \propto \left[1 - \beta \nu \, I_\delta(x : t_0)\right]_+^{1/\nu}.$$
Integrating $\eta_\nu(x)$ near its upper information horizon $x_{\max}$ yields the exact Pickands–TOI dictionary:
$$1 - F_{\text{TOI}}(x) \propto (x_{\max} - x)^{\frac{1+\nu}{\nu}} \iff \boxed{\xi(\nu) = -\frac{\nu}{1 + \nu} \quad \left(\text{at self-dual } \nu = \tfrac{1}{2}:\ \xi = -\tfrac{1}{3} \approx -0.3333\right)}.$$

### Two Flaws in Classical Phase-1B `Weibull_GEV_KL` That TOI Solves Directly
1. **The "Extra Parameter" Hostile Objection:** Both `Gumbel` ($\xi=0$) and `FHK Bessel-K1` ($\xi=0$) fit **2 parameters** (location, scale), whereas `Weibull_GEV` fits **3 parameters** ($\mu, \sigma, \xi$). Locking TOI to its canonical **self-dual point $\nu = 1/2$** (and locking cluster multiplicity $M_{\text{cl}} = 64 \hat{\theta}_{\text{train}}$ from the Ferro–Segers extremal index) creates a **strictly 2-parameter TOI Droplet model** (`TOI_SelfDual_2P`) with *zero* free shape parameters!
2. **Non-Regular Boundary & Left-Tail Zero-Dip Sensitivity of Unbounded KL-MLE:** On $GL(2)$ curves at $T \in [10^3, 5\times 10^3]$, Phase-1B `Weibull_GEV_KL` still suffered `0.08–0.14` held-out KS error because unbounded KL divergence ($-\sum \ln q_\theta(x_i)$) blows up whenever a training peak touches the movable upper wall $x_{\max}(\theta)$ or when deep critical-line zero dips pull the left tail. Fitting via **bounded $\delta = 1/2$ Hellinger separation** $I_{1/2}(\hat{p}_{\text{train}} : q_\theta) \in [0, 4]$ is strictly bounded, smooth across movable compact boundaries, and immune to left-tail zero-dip outliers.

---

## 2. Models & Hostile 2×2 Ablation Suite (All Evaluated on Held-Out 50% Test Splits)

For an individual wave crest above mode $t_0$ with scale $s$, requiring $C^2$ continuity ($\psi(0)=1, \psi'(0)=0, \psi''(0)=-1$) uniquely fixes the coupling $\beta = 1$ with zero extra parameters:
- **Curved Self-Dual Hellinger TOI Droplet ($\nu = 1/2$ locked, 2 free params $t_0, s$):**
  $$\psi_{I_{1/2}}(z) = \begin{cases} e^{-z^2/2}, & z \le 0, \\ \left[1 - 2\left(1 - e^{-z^2/8}\right)\right]_+^2, & 0 < z < \sqrt{8\ln 2}. \end{cases}$$
- **General-$\nu$ Geodesic TOI Droplet ($\nu > 0$, 2P locked at $\nu = 1/2$ OR 3P free $\nu$):**
  $$\psi_{\nu}(z) = \begin{cases} e^{-z^2/2}, & z \le 0, \\ \left[1 - \tfrac{\nu}{2} z^2\right]_+^{1/\nu}, & 0 < z < \sqrt{2/\nu}, \end{cases}$$
  producing the finite-cluster block-maximum distribution $F_{\text{TOI-Max}}(x) = [F_{\text{crest}}((x - t_0)/s; \nu)]^{M_{\text{cl}}}$.

### Six Estimators Compared Across All 15 $L$-Function Cells ($\zeta$ + Open-GRH $GL(2)$) & 11 $U(N)$ Scales
1. `Gumbel_2P_KL` (2 params, $\xi = 0$, unbounded KL-MLE)
2. `FHK_Bessel_2P_KL` (2 params, $\xi = 0$, exact $2 e^{-y} K_1(2 e^{-y})$ KL-MLE)
3. `Weibull_GEV_3P_KL` (3 params, $\xi < 0$, unbounded `scipy` KL-MLE — Phase-1B baseline)
4. `Weibull_GEV_3P_Ihalf` (**Hostile Ablation:** same 3-param GEV law, fitted via bounded $I_{1/2}$ Hellinger divergence!)
5. `TOI_SelfDual_Curved_2P_Ihalf` (**2 params ONLY!** $\nu = 1/2 \iff \xi = -1/3$ locked, curved $I_{1/2}$ Droplet fitted via bounded $I_{1/2}$ divergence)
6. `TOI_Droplet_FreeNu_3P_Ihalf` (3 params: $(t_0, s, \nu)$ fitted via bounded $I_{1/2}$ divergence)

---

## 3. Pre-Registered Quantitative GO / KILL Falsifiers

- **GO Criterion 1 (2-Parameter Fair Fight):** `TOI_SelfDual_Curved_2P_Ihalf` (strictly **2 free parameters**, $\nu = 1/2$ locked!) beats both 2-parameter `Gumbel_2P_KL` AND 2-parameter `FHK_Bessel_2P_KL` by **$\ge +25\%$ lower mean held-out KS error** across the 15 $L$-function cells.
- **GO Criterion 2 (Fixing Low-Height $GL(2)$ Distortion via Bounded $I_{1/2}$):** `TOI_Droplet_FreeNu_3P_Ihalf` reduces mean held-out KS error on the 9 open-GRH $GL(2)$ cells by **$\ge +30\%$ relative to Phase-1B `Weibull_GEV_3P_KL`** (dropping the ~`0.078` Phase-1B $GL(2)$ mean KS error below `0.054`).
- **GO Criterion 3 (TOI–EVT Dictionary Consistency):** Across all 26 scales ($U(N) + \zeta + GL(2)$), $-\frac{\hat{\nu}}{1+\hat{\nu}}$ correlates positively ($r \ge 0.70$) with fine-grid declustered $\hat{\xi}_{\text{GPD}}$ and $\hat{\nu}(N)$ decreases toward $0^+$ on $U(N)$ as $N = 2 \to 64$.
- **KILL / NEGATIVE:** If 2-parameter `TOI_SelfDual_2P` fails to beat 2-parameter `FHK_Bessel_2P_KL` (`< 10%` gain), OR bounded $I_{1/2}$ fitting fails to improve over `Weibull_GEV_3P_KL` on $GL(2)$ cells, publish the negative ablation cleanly.

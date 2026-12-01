# Pre-Registration Protocol: Smoke Test C (Simple Zeros, Lehmer Pairs & de Bruijn–Newman Dynamics)

**Locked Timestamp:** 2026-12-01T08:06:30-05:00  
**Status:** FROZEN BEFORE DATA GENERATION & EXECUTION  
**Hardware Envelope:** 12-core Chromebook (`acer`), Peak RAM $\le 150\text{ MB}$, Target Runtime $\le 45\text{ s}$.

---

## Scientific Context (Post–Nov 2026 RH Proof)
Combining Rodgers–Tao (2020, $\Lambda \ge 0$) with Alpöge–Sernau's Nov 2026 Lean 4 proof of RH ($\Lambda \le 0$) pins the de Bruijn–Newman constant unconditionally at the critical phase boundary **$\Lambda = 0$**, while leaving the **Simple Zeros Conjecture** ($Z'(\gamma_n) \neq 0$ for all $n$) **open**.

## Hypotheses & Frozen Tests

### C1. Universal EVT Small-Gap Repulsion Law ($\xi_{\text{GUE}} = -1/3$)
Near the double-zero boundary $s = 0$ of normalized spacings $s_n = \frac{\gamma_{n+1}-\gamma_n}{2\pi / \ln(\gamma_n/2\pi)}$, negated spacings $X_n = -s_n \le 0$ follow a bounded Weibull GPD tail whose index $\xi = -1/\alpha$ directly measures the level-repulsion exponent $\mathbb{P}(s < \varepsilon) \sim c\varepsilon^\alpha$:
- Poisson (no repulsion, $\alpha=1 \implies \xi = -1.000$)
- GOE orthogonal ($\alpha=2 \implies \xi = -0.500$)
- **GUE unitary / Simple Zeros quadratic repulsion ($\alpha=3 \implies \xi = -1/3 \approx -0.3333$)**

**Test:** Extract $25,000$ consecutive exact zeros of $\zeta(\frac{1}{2}+it)$ ($10,000$ at $T_1 = 10^5$ and $15,000$ at $T_2 = 2 \times 10^6$) in Rust (`10^-11` root tolerance, Turing count verified), alongside synthetic Poisson, GOE, and Haar $U(64)$ controls.

### C2. Exact Multi-Body de Bruijn–Newman (BN) Forward/Backward Dynamics
Under Newman's heat deformation $\partial_t H_t + \partial_{zz} H_t = 0$ ($z_k = 2\gamma_k$), zeros evolve via Calogero–Moser repulsion $\frac{dz_k}{dt} = \sum_{j \neq k} \frac{2}{z_k - z_j}$:
- **Forward flow ($t > 0$):** Opens a hard minimum-spacing exclusion wall $s_{\min}(t) \propto \sqrt{t}$.
- **Backward flow ($t < 0$):** Drives close **Lehmer pairs** into double-zero collisions at $t_{\text{crit}} < 0$. Because surrounding zeros compress a Lehmer pair inward ("crowding pressure"), we test whether exact multi-body collision occurs **strictly earlier** ($|t_{\text{crit}}^{\text{multi}}| < \frac{(\Delta z_0)^2}{8}$) than the isolated 2-body Csordas–Smith–Varga bound $-\frac{(\Delta z_0)^2}{8}$!

### C3. Lehmer Extremum Curvature Invariant
Between consecutive zeros $\gamma_n, \gamma_{n+1}$ with interior extremum $t_{*,n}$ ($Z'(t_{*,n}) = 0$), test whether the local curvature ratio $\mathcal{L}_n = -2 Z(t_{*,n}) / Z''(t_{*,n})$ (scaled to $z = 2\gamma$) predicts the exact multi-body backward BN collision time $|t_{\text{crit}, n}|$ across the 30 tightest Lehmer pairs.

---

## Pre-Registered Go / Kill Criteria
1. **Zero-Finder Integrity Gate:** Missing zero rate vs. Riemann–von Mangoldt / Turing count must be $< 0.05\%$, with $100\%$ of observed zeros satisfying $|Z'(\gamma_n)| > 0$.
2. **GO Criterion:**
   - Empirical zeta small-gap GPD index $\hat{\xi}_\zeta$ 95% bootstrap CI contains **$-1/3$** (`-0.333`) and cleanly excludes both GOE (`-0.50`) and Poisson (`-1.00`); **AND**
   - Multi-body backward BN ODE integration across the top 30 Lehmer pairs confirms systematic collective crowding acceleration ($|t_{\text{crit}}^{\text{multi}}| < \frac{(\Delta z_0)^2}{8}$) and achieves $R^2 \ge 0.90$ against the local Lehmer curvature invariant $\mathcal{L}_n$.
3. **KILL / PIVOT Criterion:** Small-gap GPD estimates at $N = 25,000$ zeros have CIs too wide to separate GUE (`-0.333`) from GOE (`-0.500`), or truncated $K$-body BN ODE boundary artifacts swamp local Lehmer collision times.

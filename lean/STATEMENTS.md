# Statements proved in Lean

All names are in the namespace `EventJepa`. Lean verifies these lemmas. It does not verify the Python code or any empirical result.

General choices: scalars are real numbers (not floating point); vectors are indexed by `Fin d`. In Lean, division by zero gives 0, so a hypothesis such as $n \ge 1$ is sometimes not needed; where a hypothesis from the paper is dropped, the Lean theorem is the stronger one.

## 1. Collapse is a global minimiser (`EventJepa/Collapse.lean`)

Definition `predLoss`, for $f : X \to \mathbb{R}^d$, $g : \mathbb{R}^d \times A \to \mathbb{R}^d$ and transitions $(x_i, a_i, x'_i)_{i=1}^n$:

```latex
L(f,g) = \frac{1}{n} \sum_{i=1}^{n} \left\lVert g(f(x_i), a_i) - f(x'_i) \right\rVert_2^2
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `predLoss_nonneg` | The loss is never negative. | `L(f,g) \ge 0 \quad \text{for all } f, g` |
| `predLoss_const_eq_zero` | A constant encoder with a predictor that fixes the constant has zero loss. | `f \equiv c,\ g(c,a) = c\ \forall a \implies L(f,g) = 0` |
| `predLoss_const_le` | So that pair attains the global minimum. | `f \equiv c,\ g(c,a) = c\ \forall a \implies L(f,g) \le L(\tilde f, \tilde g) \quad \text{for all } \tilde f, \tilde g` |

Choices:
- States and actions are arbitrary types; embeddings use `EuclideanSpace ℝ (Fin d)`, so the norm is Euclidean.
- $n \ge 1$ is not assumed (for $n = 0$ the Lean loss is 0).
- As in the brief, the same $f$ gives both the input and the target embedding. A target encoder with separate EMA weights is not modelled. The theorems therefore cover the case where online and target encoders are the same function.
- `f` and `g` range over all functions, not only those a given network can represent. Nothing is claimed about whether training reaches this minimum.

## 2. Variance penalty (`EventJepa/VariancePenalty.lean`)

Definition `varPenalty`:

```latex
v(s) = \frac{1}{d} \sum_{j=1}^{d} \max(0,\, 1 - s_j)
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `varPenalty_nonneg` | The penalty is never negative. | `v(s) \ge 0` |
| `varPenalty_eq_zero_iff` | For $d \ge 1$ it is zero exactly when every standard deviation is at least 1. | `v(s) = 0 \iff s_j \ge 1 \ \forall j` |
| `varPenalty_sqrt` | The corollary for $s_j = \sqrt{\sigma_j^2 + \varepsilon}$, with $d \ge 1$, $\sigma_j^2 \ge 0$, $\varepsilon \ge 0$. | `v(s) \ge 0 \ \text{ and } \ \bigl( v(s) = 0 \iff \sigma_j^2 + \varepsilon \ge 1 \ \forall j \bigr)` |

Choices: `s` is any real vector. In the corollary the Lean variable `v j` is the variance $\sigma_j^2$, given directly as a non-negative number and not computed from data. The two non-negativity hypotheses are kept to match the paper, but the proof does not use them (hence the leading underscores).

## 3. Covariance penalty (`EventJepa/CovariancePenalty.lean`)

Definition `covPenalty`:

```latex
c(C) = \frac{1}{d} \sum_{i \ne j} C_{ij}^2
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `covPenalty_nonneg` | The penalty is never negative. | `c(C) \ge 0` |
| `covPenalty_eq_zero_iff` | For $d \ge 1$ it is zero exactly when all off-diagonal entries are zero. | `c(C) = 0 \iff C_{ij} = 0 \ \forall i \ne j` |

Choices: the sum is over ordered pairs $(i, j)$, so each unordered pair counts twice. `C` is any real matrix; symmetry is not assumed.

## 4. EMA (`EventJepa/Ema.lean`)

Definitions `ema` and `emaIter`, for weight vectors in $\mathbb{R}^m$:

```latex
\theta' = \tau \theta + (1 - \tau) \varphi, \qquad
\theta_{t+1} = \tau \theta_t + (1 - \tau) \varphi_t
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `ema_mem_segment` | For $\tau \in [0,1]$ the update is in the segment between the two vectors. | `\theta' \in [\theta, \varphi]` |
| `ema_coord_bounds` | For $\tau \in [0,1]$ each coordinate is between the two inputs. | `\min(\theta_j, \varphi_j) \le \theta'_j \le \max(\theta_j, \varphi_j) \ \forall j` |
| `ema_one` | $\tau = 1$ changes nothing. | `\tau = 1 \implies \theta' = \theta` |
| `ema_zero` | $\tau = 0$ copies the online weights. | `\tau = 0 \implies \theta' = \varphi` |
| `emaIter_unrolled` | The form after $T$ updates. | `\theta_T = \tau^T \theta_0 + (1 - \tau) \sum_{k=0}^{T-1} \tau^{T-1-k} \varphi_k` |
| `ema_coeff_nonneg` | For $\tau \in [0,1]$ the coefficients are non-negative. | `\tau^T \ge 0, \quad (1-\tau)\tau^{T-1-k} \ge 0 \ \text{ for } 0 \le k < T` |
| `ema_coeff_sum` | The coefficients sum to one. | `\tau^T + \sum_{k=0}^{T-1} (1-\tau)\tau^{T-1-k} = 1` |

Choices: `emaIter_unrolled` and `ema_coeff_sum` are proved for every real $\tau$, which includes $[0,1]$. Online weights are an infinite sequence `φ : ℕ → _`, of which only the first $T$ are used. In Lean $0^0 = 1$, as is usual.

## 5. AUC (`EventJepa/Auc.lean`)

Definition `auc`:

```latex
\mathrm{AUC}(p, n) = \frac{1}{|P|\,|N|} \sum_{i \in P} \sum_{j \in N}
  \left[ \mathbf{1}(p_i > n_j) + \tfrac{1}{2} \mathbf{1}(p_i = n_j) \right]
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `auc_comp_strictMono` | A strictly increasing transform of the scores leaves AUC unchanged. | `h : \mathbb{R} \to \mathbb{R} \text{ strictly increasing} \implies \mathrm{AUC}(h \circ p, h \circ n) = \mathrm{AUC}(p, n)` |
| `auc_mem_Icc` | For non-empty families AUC is between 0 and 1. | `0 \le \mathrm{AUC}(p, n) \le 1` |

Choices: $P$ and $N$ are arbitrary finite types. The invariance theorem does not assume they are non-empty. `h` acts on exact reals: a floating-point transform can create ties, which this does not cover.

## 6. Speed-up bound (`EventJepa/Speedup.lean`)

Definitions `newTime` and `speedup`:

```latex
T_{\mathrm{new}}(k) = T \left( (1 - p) + \frac{p}{k} \right), \qquad
S(k) = \frac{1}{(1 - p) + p/k}
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `speedup_eq_time_ratio` | For $T > 0$ the speed-up is old time over new time. | `T / T_{\mathrm{new}}(k) = S(k)` |
| `speedup_le` | For $0 \le p < 1$ and $k \ge 1$ the speed-up is bounded. | `S(k) \le \frac{1}{1 - p}` |
| `speedup_mono` | For $0 \le p < 1$ the speed-up is non-decreasing in $k$. | `1 \le k_1 \le k_2 \implies S(k_1) \le S(k_2)` |
| `speedup_tenth` | A 10% routing share gives the bound 10/9. | `\frac{1}{1 - 1/10} = \frac{10}{9} \ \text{ and } \ S(k) \le \frac{10}{9} \text{ for } p = \tfrac{1}{10},\ k \ge 1` |

Choices: $k$ is a real number, not only an integer. That the bound is approached as $k \to \infty$ is not proved.

## 7. Participation ratio (`EventJepa/ParticipationRatio.lean`)

Definition `participationRatio`:

```latex
\mathrm{PR}(\lambda) = \frac{\left( \sum_{j=1}^{d} \lambda_j \right)^2}{\sum_{j=1}^{d} \lambda_j^2}
```

| Lean name | Informal statement | LaTeX |
|---|---|---|
| `participationRatio_bounds` | For $\lambda_j \ge 0$, not all zero, the ratio is between 1 and $d$. | `1 \le \mathrm{PR}(\lambda) \le d` |

Choices: the $\lambda_j$ are given directly as non-negative reals; they are not derived as eigenvalues of a matrix.

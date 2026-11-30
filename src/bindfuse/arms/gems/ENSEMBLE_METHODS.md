# Combining four affinity predictors: method and mathematics

LaTeX throughout is standard `amsmath`.

---

## 1. Notation

| symbol | meaning |
|---|---|
| $n$ | number of complexes (rows) in a split half |
| $K$ | number of models being combined |
| $y_i$ | experimental affinity of row $i$, as pAff |
| $p_{ik}$ | prediction of model $k$ for row $i$, converted to pAff |
| $z_{ik}$ | standardised prediction |
| $a(i)$ | assay identifier of row $i$ |
| $g(i)$ | group label of row $i$ (for a gated combiner) |
| $\hat y_i$ | combined prediction |

Fitting always uses the **validation** half; the **test** half is scored once.

---

## 2. Units

All models predict the same physical quantity on a negative-log10
concentration scale:

$$\mathrm{pAff} \;=\; -\log_{10}\!\left(\frac{K_{\mathrm{d}}}{1\,\mathrm{M}}\right)$$

so $+1$ pAff means binding ten times tighter. Native conventions:

$$
\begin{aligned}
\text{GEMS18d:}&\quad \mathrm{pAff} = 16\,\hat h,
 &&\hat h \text{ the raw head output (trained on } pK/16)\\[2pt]
\text{Boltz-2:}&\quad \mathrm{pAff} = 6 - v,
 &&v = \log_{10}\!\left(\mathrm{IC}_{50}/1\,\mu\mathrm{M}\right)\\[2pt]
\text{PLM:}&\quad \mathrm{pAff} = \hat h &&\text{(direct)}
\end{aligned}
$$

The constant $6$ is exact, not fitted:

$$\log_{10}\!\left(\frac{K}{1\,\mu\mathrm{M}}\right)
= \log_{10}\!\left(\frac{K}{1\,\mathrm{M}}\right) + 6 = -\,\mathrm{pAff} + 6 .$$

**Free energy.** At standard state $c^\circ = 1\,\mathrm{M}$,

$$\Delta G^\circ = RT\ln\!\left(\frac{K_{\mathrm{d}}}{c^\circ}\right)
= -\,RT\ln(10)\;\mathrm{pAff}$$

At $T = 298.15\,\mathrm{K}$: $RT\ln 10 = 1.3642\ \mathrm{kcal\,mol^{-1}}
= 5.7080\ \mathrm{kJ\,mol^{-1}}$ per pAff unit.

Rigorous for $K_{\mathrm d}$; approximate for $K_{\mathrm i}$; **not**
thermodynamic for $\mathrm{IC}_{50}$ (Cheng-Prusoff:
$K_{\mathrm i} = \mathrm{IC}_{50}/(1+[S]/K_{\mathrm m})$) or $\mathrm{EC}_{50}$.
The test half is 52.4 % $K_{\mathrm d}$, 12.6 % $K_{\mathrm i}$,
34.1 % $\mathrm{IC}_{50}$, 0.9 % $\mathrm{EC}_{50}$.

**Verification.** Each pipeline built its own dataset and carried its own copy of
the experimental label. After conversion,
$\max_i |y_i^{(j)} - y_i^{(k)}| = 5.0\times10^{-5}$ for every pair of pipelines
$j,k$: the residual is 4-decimal rounding in one source, not a unit error.

---

## 3. Standardisation

Models differ in mean and spread even after conversion, so an unweighted mean
would implicitly favour the widest-spread model. With statistics taken on
validation only:

$$z_{ik} = \frac{p_{ik} - \hat\mu_k}{\hat\sigma_k},\qquad
\hat\mu_k = \frac{1}{n_{\mathrm{val}}}\sum_{i \in \mathrm{val}} p_{ik},\qquad
\hat\sigma_k^2 = \frac{1}{n_{\mathrm{val}}}\sum_{i \in \mathrm{val}}
 (p_{ik}-\hat\mu_k)^2 .$$

Measured: $\hat\mu = (6.219,\,6.633,\,6.658)$,
$\hat\sigma = (0.999,\,0.992,\,1.029)$ for (GEMS, Boltz-ligand, Boltz-residue).

---

## 4. Combiner 1: equal-weight average

$$\hat y_i^{\mathrm{avg}} = \frac{1}{K}\sum_{k=1}^{K} z_{ik}$$

Zero fitted parameters.

**Why it gains.** Model each standardised prediction as signal plus error,

$$z_{ik} = \alpha\, y_i + e_{ik},\qquad
\operatorname{Var}(e_{k}) = \sigma_e^2,\qquad
\operatorname{Corr}(e_j, e_k) = \rho \ \ (j \neq k),$$

with $e$ independent of $y$. The averaged error has variance

$$\operatorname{Var}\!\left[\frac{1}{K}\sum_k e_k\right]
= \frac{\sigma_e^2}{K^2}\Big(K + K(K-1)\rho\Big)
= \sigma_e^2 \underbrace{\frac{1 + (K-1)\rho}{K}}_{\textstyle f}$$

Writing $A = \alpha^2\sigma_y^2$ and $B = \sigma_e^2$, the single-model
correlation is $r_1^2 = A/(A+B)$ and the average's is $A/(A+fB)$, so

$$\boxed{\;r_{\mathrm{avg}} = \frac{r_1}{\sqrt{r_1^2 + f\,(1-r_1^2)}},
\qquad f = \frac{1+(K-1)\rho}{K}\;}$$

$f = 1/K$ for independent errors, $f = 1$ for identical ones. Measured:
$K=3$, $\rho = 0.5154$, so $f = 0.6770$ and the error standard deviation falls
by $\sqrt{f} = 0.823$. With $r_1 = 0.3924$ this predicts
$r_{\mathrm{avg}} = 0.4604$; observed on validation, $0.4770$.

($\rho$ is estimated from the correlation between *predictions*, which upper-bounds
the error correlation, so the formula is mildly conservative.)

---

## 5. Combiner 2: ridge

$$(\hat w, \hat b) = \arg\min_{w,b}\;
\sum_{i \in \mathrm{val}} \big(y_i - z_i^{\top} w - b\big)^2
\;+\; \alpha\lVert w \rVert_2^2$$

On centred data $Z_c = Z - \bar z^\top$, $y_c = y - \bar y$, the solution is
closed-form:

$$\hat w = \left(Z_c^{\top} Z_c + \alpha I_K\right)^{-1} Z_c^{\top} y_c,
\qquad \hat b = \bar y - \bar z^{\top}\hat w .$$

The penalty $\alpha$ is chosen by cross-validation; it prevents collinear models
from receiving large opposing weights. On validation ($n=995$, each column
standardised so the diagonal equals $n$):

$$Z_c^{\top}Z_c=\begin{pmatrix}
995.00 & 582.41 & 465.18\\
582.41 & 995.00 & 490.96\\
465.18 & 490.96 & 995.00
\end{pmatrix},\qquad \alpha = 56.23,$$

$$\hat w = (0.2629,\; 0.3030,\; 0.3264),\qquad \hat b = 6.2429 .$$

The fitted weights are close to $1/K = 0.333$, which is why ridge and the plain
average agree to $0.001$ on test. Sweeping $\alpha$ from $0$ to $100$ moves test
$r$ by $10^{-4}$.

---

## 6. Combiner 3: group-wise ridge (a "gate")

Partition rows by a property $g(i)\in\{1,\dots,G\}$ and fit separate
coefficients in each group:

$$\hat y_i = z_i^{\top} w^{(g(i))} + b^{(g(i))}$$

with $G(K{+}1)$ parameters. Equivalently, a single linear model on the
interaction features $\mathbb{1}[g(i)=g]\otimes[z_i,1]$: a gate is a linear
model permitted to change its weights according to a property of the row.

Two distinct effects are bundled together:

$$\underbrace{b^{(g)}\ \text{differs}}_{\textbf{calibration}}
\qquad\qquad
\underbrace{w^{(g)}\ \text{differs}}_{\textbf{gating proper}}$$

Fitted on validation with $g$ = canonical / non-canonical:

| group | $n$ | $w_{\text{gems}}$ | $w_{\text{b-lig}}$ | $w_{\text{b-res}}$ | $b$ |
|---|---:|---:|---:|---:|---:|
| canonical | 617 | 0.2476 | 0.3087 | 0.2322 | 6.2916 |
| non-canonical | 378 | 0.3363 | 0.2568 | 0.5622 | 6.0500 |

The gate finds a genuine difference (Boltz-residue weighted $0.56$ against
$0.23$), yet on held-out data it is the worst of the three: test
$r = 0.5332$ against $0.5510$ for global ridge and $0.5508$ for the average.

---

## 7. Combiners 4 and 5: multilayer perceptron

$$\hat y_i = W_2\,\phi\!\left(W_1 x_i + b_1\right) + b_2,
\qquad \phi(u) = \max(u, 0)$$

trained by minimising
$\sum_i (y_i - \hat y_i)^2 + \alpha\big(\lVert W_1\rVert_F^2 + \lVert W_2\rVert_F^2\big)$
with $\alpha = 10$, one hidden layer of 32 units (or two), and predictions
averaged over 5 random initialisations. Input $x_i = z_i$, or
$x_i = [z_i,\ \mathrm{MW}_i,\ \ell_i,\ \mathbb{1}[\text{cyclic}],\ \mathbb{1}[\text{canonical}]]$
for the covariate variant, which is the learned analogue of §6.

---

## 8. Calibration back to physical units

A z-scored combination has mean $0$ and unit variance: it is a **ranking score,
not an affinity**. Pearson and Spearman are valid on it; MAE and RMSE are not.
Two maps, both fitted on validation:

$$\textbf{least squares:}\quad
(\hat a, \hat b) = \arg\min_{a,b}\sum_{i\in\mathrm{val}} \big(y_i - a\hat y_i - b\big)^2
\;\Longrightarrow\; a = 0.9159,\; b = 6.2429$$

$$\textbf{variance matching:}\quad
a = \frac{\sigma_y}{\sigma_{\hat y}},\qquad b = \bar y - a\,\bar{\hat y}
\;\Longrightarrow\; a = 1.9203,\; b = 6.2429$$

Pearson correlation is invariant under $\hat y \mapsto a\hat y + b$ for $a>0$, so
the two differ only in error metrics and dynamic range:

| calibration | $r$ | MAE | RMSE | $\sigma_{\hat y}/\sigma_y$ |
|---|---:|---:|---:|---:|
| least squares | 0.5508 | 1.101 | 1.343 | 0.466 |
| variance matched | 0.5508 | 1.202 | 1.500 | 0.977 |

Least squares minimises error by shrinking toward the mean; variance matching
preserves the true spread. Ridge fitted on raw pAff inputs already outputs pAff
and needs neither.

---

## 9. Metrics

$$r = \frac{\sum_i (y_i-\bar y)(\hat y_i - \bar{\hat y})}
{\sqrt{\sum_i (y_i-\bar y)^2}\sqrt{\sum_i (\hat y_i-\bar{\hat y})^2}}
\qquad
\mathrm{MAE} = \frac{1}{n}\sum_i |y_i - \hat y_i|$$

$$\mathrm{RMSE} = \sqrt{\frac{1}{n}\sum_i (y_i-\hat y_i)^2}
\qquad
\mathrm{bias} = \frac{1}{n}\sum_i (\hat y_i - y_i)
\qquad
\text{spread} = \frac{\sigma_{\hat y}}{\sigma_y}$$

The spread ratio guards against a degenerate predictor: a constant $\hat y=\bar y$
attains a low MAE while carrying no information (observed in the
`shrink-init` arm, spread $6\times10^{-4}$).

---

## 10. Selection protocol

**Every choice is made on validation.** Combiners are ranked by assay-grouped
$5$-fold cross-validation *inside* the validation half, repeated over $5$
shuffles of the assay ordering:

$$\hat r_{\mathrm{CV}}(m) = \frac{1}{S}\sum_{s=1}^{S}
r\!\left(y,\ \hat y^{(m,s)}\right),\qquad
\hat y^{(m,s)}_i = f_m\!\left(z_i;\ \mathcal{D}_{\mathrm{val}}
\setminus \mathcal{F}_{s,\kappa(i)}\right)$$

where $\mathcal{F}_{s,\kappa}$ is fold $\kappa$ of shuffle $s$ and folds are
split on **assays**, never rows: rows sharing an assay share a receptor and a
protocol and are not independent.

---

## 11. Ceilings (post-hoc, never used for selection)

**Linear oracle**: ordinary least squares refit on the rows being scored:

$$r^{\star} = r\!\left(y,\ Z\hat w^{\star} + \hat b^{\star}\right),\qquad
(\hat w^{\star}, \hat b^{\star}) = \arg\min_{w,b}\lVert y - Zw - b\rVert_2^2$$

No linear combination can exceed it. **Perfect gate**: the same, refit within
each group of a partition; an upper bound for any gating scheme.

These use the labels they are judged on. They are reported only to bound what is
achievable, and are labelled post-hoc everywhere they appear. Their validation
and test values disagree materially (perfect canonical gate: $+0.016$ on
validation, $+0.049$ on test), which is itself the argument for the rule in §10.

---

## 12. Uncertainty

Assay-clustered bootstrap. Let $\mathcal{A}$ be the set of assays. For
$b = 1,\dots,B$ ($B = 4000$), draw $|\mathcal{A}|$ assays with replacement and
take the union of their rows $\mathcal{I}_b$:

$$\Delta_b = r\!\left(y_{\mathcal{I}_b}, \hat y_{\mathcal{I}_b}\right)
- r\!\left(y_{\mathcal{I}_b}, \hat y^{\,\mathrm{base}}_{\mathcal{I}_b}\right)$$

The interval is the $2.5$th and $97.5$th percentiles of $\{\Delta_b\}$. Both
models are evaluated on the same resample, so shared sampling noise cancels.
Resampling **rows** would give intervals several times too narrow.

---

## 13. Protocol

| step | decision |
|---|---|
| 1 | Select each architecture's checkpoint/arm by validation $r$ (§10). |
| 2 | Convert all predictions to pAff (§2); verify label agreement. |
| 3 | Standardise on validation statistics (§3). |
| 4 | Fit all five combiners on validation; rank by grouped CV inside validation. |
| 5 | Score the selected combiner on test **once**. |
| 6 | Calibrate to pAff (§8): least squares for error metrics, variance matched if the claim is absolute prediction. |
| 7 | Report per subset (linear / cyclic / canonical / non-canonical) with assay-clustered intervals, and quote both ceilings as post-hoc. |

**Arenas.** Full: three structure models, $995$ validation / $675$ test rows.
Canonical: all four models, $617$ / $446$ (the PLM covers canonical peptides only).
**Variants.** As-is, and leak-free (validation rows sharing a $\geq 90\,\%$
receptor cluster with test removed from the fit; test rows sharing one with
validation removed from the score).

**Outcome under this protocol.** The equal-weight average ranks first on
validation CV in the full arena and reaches test $r = 0.5508$ (leak-free
$0.5477$), against $0.4425$ for the best single model, an improvement of
$+0.110$, 95 % CI $[+0.053,+0.178]$,
$P(\Delta>0) = 100\,\%$. Ridge and both MLPs land within $0.002$ and are reported
as such: with $319$ independent assays there is nothing for a learned combiner to
add over equal weighting.

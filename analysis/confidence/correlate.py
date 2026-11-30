#!/usr/bin/env python3
"""
Correlate structural-confidence metrics against experimental ΔG.

Produces analysis/correlations_confidence_vs_dg.csv, a long-format source table
(metric x stratification x r/rho/p/n), plus the composite multi-metric result,
the confidence-threshold sweep, the outlier check, and the exclusion bias check.

Sign convention: ΔG is negative = stronger binding. A metric that is HIGHER for
stronger binders correlates NEGATIVELY with ΔG. Correlations are reported raw
(metric vs ΔG); interpretation notes live in the markdown summary.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

BASE = Path("/home/nilsbeham/Desktop/ppikb_structural_confidence_vs_affinity")
OUT = BASE / "analysis"
CONF = ["confidence", "ptm", "iptm", "plddt", "complex_iplddt",
        "receptor_ptm", "peptide_ptm", "receptor_plddt", "peptide_plddt"]

# appendix peptide-length bins (from boltz2_results.pdf Fig A1); receptor bins stated here
PEP_EDGES = [-np.inf, 5, 8, 10, 15, 20, 30, np.inf]
PEP_LABELS = ["<=5", "6-8", "9-10", "11-15", "16-20", "21-30", ">30"]
REC_EDGES = [-np.inf, 200, 400, 600, 1000, np.inf]
REC_LABELS = ["<=200", "201-400", "401-600", "601-1000", ">1000"]

m = pd.read_csv(OUT / "joined_data.csv")
m = m[m["experimental_dg"].notna()].copy()
dg = "experimental_dg"


def corr(sub: pd.DataFrame, metric: str) -> dict:
    d = sub[[metric, dg]].dropna()
    n = len(d)
    if n < 3 or d[metric].nunique() < 2:
        return dict(n=n, pearson_r=np.nan, pearson_p=np.nan, spearman_rho=np.nan, spearman_p=np.nan)
    r, pr = stats.pearsonr(d[metric], d[dg])
    rho, prho = stats.spearmanr(d[metric], d[dg])
    return dict(n=n, pearson_r=r, pearson_p=pr, spearman_rho=rho, spearman_p=prho)


rows = []
def add(stratification, stratum, metric, sub):
    c = corr(sub, metric)
    rows.append(dict(stratification=stratification, stratum=stratum, metric=metric, **c))


# 1. overall
for met in CONF:
    add("overall", "all", met, m)

# 2. linear vs cyclic
for grp, sub in m.groupby("linear_cyclic"):
    for met in CONF:
        add("linear_cyclic", grp, met, sub)

# 3. bond type (cyclic subset)
cyc = m[m["linear_cyclic"] == "Cyclic"]
for bt, sub in cyc.groupby("bond_type"):
    for met in CONF:
        add("bond_type_cyclic", bt, met, sub)

# 4a. peptide length bins
m["pep_bin"] = pd.cut(m["peptide_len"], bins=PEP_EDGES, labels=PEP_LABELS)
for b, sub in m.groupby("pep_bin", observed=True):
    for met in CONF:
        add("peptide_len_bin", str(b), met, sub)

# 4b. receptor length bins
m["rec_bin"] = pd.cut(m["receptor_len"], bins=REC_EDGES, labels=REC_LABELS)
for b, sub in m.groupby("rec_bin", observed=True):
    for met in CONF:
        add("receptor_len_bin", str(b), met, sub)

# extra stratifier the appendix uses: confidence quartile (of the 'confidence' metric)
m["conf_q"] = pd.qcut(m["confidence"], 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
for q, sub in m.groupby("conf_q", observed=True):
    for met in CONF:
        add("confidence_quartile", str(q), met, sub)

res = pd.DataFrame(rows)
res.to_csv(OUT / "correlations_confidence_vs_dg.csv", index=False)
print(f"[corr] wrote {len(res)} rows -> correlations_confidence_vs_dg.csv")


# 5. confidence-threshold sweep (per metric: filter to metric >= cutoff, recompute)
sweep_rows = []
for met in CONF:
    lo, hi = m[met].quantile(0.0), m[met].quantile(0.95)
    for thr in np.linspace(lo, hi, 25):
        sub = m[m[met] >= thr]
        c = corr(sub, met)
        sweep_rows.append(dict(metric=met, threshold=float(thr), frac_retained=len(sub) / len(m), **c))
sweep = pd.DataFrame(sweep_rows)
sweep.to_csv(OUT / "threshold_sweep.csv", index=False)
print(f"[sweep] wrote {len(sweep)} rows -> threshold_sweep.csv")


# 6. composite multi-metric view: standardized multiple linear regression + 5-fold CV
def zscore(df):
    return (df - df.mean()) / df.std(ddof=0)

X = m[CONF].dropna()
y = m.loc[X.index, dg]
Xz = zscore(X).values
Xd = np.column_stack([np.ones(len(Xz)), Xz])
# The confidence metrics are strongly collinear (all derived from the same
# pLDDT/pTM signals), so plain OLS coefficients are unstable. Report a small-ridge
# fit for interpretable standardized coefficients; the fit/CV R below is unaffected.
lam = 1.0
p = Xd.shape[1]
reg = lam * np.eye(p); reg[0, 0] = 0.0
beta = np.linalg.solve(Xd.T @ Xd + reg, Xd.T @ y.values)
yhat = Xd @ beta
r_insample = stats.pearsonr(yhat, y.values)[0]
# collinearity matrix among the metrics (Pearson), for honest reporting
m[CONF].corr().round(3).to_csv(OUT / "metric_collinearity.csv")

# 5-fold CV (deterministic contiguous folds; data order is arbitrary PDB order)
n = len(y)
idx = np.arange(n)
folds = np.array_split(idx, 5)
cv_pred = np.full(n, np.nan)
for k in range(5):
    te = folds[k]
    tr = np.concatenate([folds[j] for j in range(5) if j != k])
    Xtr, Xte = Xd[tr], Xd[te]
    b, *_ = np.linalg.lstsq(Xtr, y.values[tr], rcond=None)
    cv_pred[te] = Xte @ b
r_cv = stats.pearsonr(cv_pred, y.values)[0]

# best single metric (overall) for comparison
overall = res[res["stratification"] == "overall"].set_index("metric")
best_single = overall["pearson_r"].abs().idxmax()
best_single_r = overall.loc[best_single, "pearson_r"]

coef = pd.Series(beta[1:], index=CONF).sort_values(key=np.abs, ascending=False)
composite = {
    "multi_linreg_insample_pearson_r": float(r_insample),
    "multi_linreg_5foldCV_pearson_r": float(r_cv),
    "best_single_metric": best_single,
    "best_single_metric_pearson_r": float(best_single_r),
    "standardized_coefficients": {k: float(v) for k, v in coef.items()},
}
pd.DataFrame([composite]).to_json(OUT / "composite_multimetric.json", orient="records", indent=2)
print(f"[composite] in-sample R={r_insample:+.3f}  5foldCV R={r_cv:+.3f}  "
      f"best single={best_single} r={best_single_r:+.3f}")
print("  standardized coefs:", {k: round(v, 3) for k, v in coef.items()})


# outlier check on the headline metric: drop most extreme 1% then 2% by |ΔG|
def robust_check(metric):
    out = []
    d = m[[metric, dg]].dropna()
    for frac in [0.0, 0.01, 0.02]:
        if frac == 0:
            sub = d
        else:
            lo, hiq = d[dg].quantile(frac / 2), d[dg].quantile(1 - frac / 2)
            sub = d[(d[dg] >= lo) & (d[dg] <= hiq)]
        r, p = stats.pearsonr(sub[metric], sub[dg])
        rho, _ = stats.spearmanr(sub[metric], sub[dg])
        out.append(dict(metric=metric, trim_frac=frac, n=len(sub), pearson_r=r, spearman_rho=rho))
    return out

outlier_rows = []
for met in ["confidence", "iptm", best_single]:
    outlier_rows += robust_check(met)
pd.DataFrame(outlier_rows).drop_duplicates().to_csv(OUT / "outlier_check.csv", index=False)
print("[outlier] wrote outlier_check.csv")


# ── exclusion bias check: 115 ERROR-only vs 1524 DONE ─────────────────────────
err = pd.read_csv(OUT / "error_only_entries.csv")
done = pd.read_csv(OUT / "joined_data.csv")
err["receptor_len"] = pd.to_numeric(err["receptor_len"], errors="coerce")
err["peptide_len"] = pd.to_numeric(err["peptide_len"], errors="coerce")

def dist(df, col):
    return df[col].value_counts(normalize=True).mul(100).round(1)

bias_lines = []
bias_lines.append("=== EXCLUSION BIAS CHECK: 115 ERROR-only vs 1524 DONE ===")
bias_lines.append(f"linear/cyclic  DONE: {dict(dist(done,'linear_cyclic'))}")
bias_lines.append(f"linear/cyclic  ERR : {dict(dist(err,'linear_cyclic'))}")
bias_lines.append(f"cyclic fraction DONE={ (done.linear_cyclic=='Cyclic').mean()*100:.1f}%  "
                  f"ERR={(err.linear_cyclic=='Cyclic').mean()*100:.1f}%")
bias_lines.append("")
bias_lines.append(f"bond_type DONE: {dict(dist(done,'bond_type'))}")
bias_lines.append(f"bond_type ERR : {dict(dist(err,'bond_type'))}")
bias_lines.append("")
for col in ["peptide_len", "receptor_len"]:
    bias_lines.append(f"{col}: DONE median={done[col].median():.0f} mean={done[col].mean():.0f} | "
                      f"ERR median={err[col].median():.0f} mean={err[col].mean():.0f}")
    # Mann-Whitney U for a length-skew test
    a = done[col].dropna(); b = err[col].dropna()
    if len(b) > 5:
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        bias_lines.append(f"   Mann-Whitney U p={p:.3g} (DONE vs ERR {col})")
bias_lines.append("")
bias_lines.append("error_message categories (ERROR-only):")
for msg, c in err["error_message"].fillna("NA").apply(lambda s: str(s)[:60]).value_counts().head(10).items():
    bias_lines.append(f"  {c:4d}  {msg}")

bias_txt = "\n".join(bias_lines)
(OUT / "bias_check.txt").write_text(bias_txt + "\n")
print(bias_txt)
print("\n[done] all analysis outputs written to", OUT)

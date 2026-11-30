#!/usr/bin/env python3
"""
Does fusing the two arms with an MLP + (NCAA, cyclic, MW) beat the single arms?

Honesty rules, all of them load-bearing at n=683:
  * folds are ASSAY-CLUSTERED -- rows sharing an assay share a receptor and a
    protocol; a random split would leak them across the fold boundary.
  * every scaler / model is fit INSIDE the training fold only.
  * 5-fold x 10 repeats with different seeds; we report mean +- sd across repeats,
    because a single CV draw on 322 assays is itself noisy.
  * size-controlled r is reported next to overall r, because MW is one of the
    offered features and the untuned head is already an MW proxy -- a gain that
    shows up only in overall r is the size signal, not new skill.
"""
import numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import GradientBoostingRegressor

R = Path(__file__).resolve().parents[1]
J = pd.read_csv(R / "results/run2/cross_arm_joined.csv").set_index("sample_id")
CY = pd.read_csv(R / "results/run2/test_v2_cyclic_flags.csv").set_index("sample_id")
J = J.join(CY[["cyclic", "ss_macro"]])
J["assay_id"] = J.assay_id.fillna("NA").astype(str)
J["ncaa"] = (J.cls == "eval2 non-canonical").astype(float)
J["cyc"] = J.cyclic.astype(float)
J["logmw"] = np.log10(J.mw)
y = J.affinity_target.values
assay = J.assay_id.values

def r_(a, b):
    return np.nan if np.std(a) == 0 else float(stats.pearsonr(a, b)[0])

def size_ctrl(pred, mw, target, nb=8):
    d = pd.DataFrame(dict(p=pred, mw=mw, t=target))
    d["b"] = pd.qcut(d.mw, nb, labels=False, duplicates="drop")
    a, b = [], []
    for _, g in d.groupby("b"):
        if len(g) < 2: continue
        a += list(g.p - g.p.mean()); b += list(g.t - g.t.mean())
    return r_(np.array(a), np.array(b))

FEATSETS = {
    "A only (ours ep4)":        ["poseA_ep4"],
    "B only (theirs ep13)":     ["res_ep13"],
    "MW only":                  ["logmw"],
    "A+B":                      ["poseA_ep4", "res_ep13"],
    "A+B+flags":                ["poseA_ep4", "res_ep13", "ncaa", "cyc"],
    "A+B+flags+MW":             ["poseA_ep4", "res_ep13", "ncaa", "cyc", "logmw"],
}
MODELS = {
    "ridge": lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
    "mlp16": lambda: make_pipeline(StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(16,), alpha=1.0, max_iter=3000,
                             early_stopping=True, n_iter_no_change=25, random_state=0)),
    "mlp32x16": lambda: make_pipeline(StandardScaler(),
                MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, max_iter=3000,
                             early_stopping=True, n_iter_no_change=25, random_state=0)),
    "gbt": lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2,
                                             learning_rate=0.05, random_state=0),
}
NREP, NFOLD = 10, 5
uniq = pd.unique(assay)

def cv_oos(feats, mk, seed):
    X = J[feats].values
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(uniq)), NFOLD)
    oos = np.zeros(len(J))
    for f in folds:
        te = np.isin(assay, uniq[f]); tr = ~te
        m = mk(); m.fit(X[tr], y[tr]); oos[te] = m.predict(X[te])
    return oos

print(f"n={len(J)}  assays={len(uniq)}  cyclic={int(J.cyc.sum())}  ncaa={int(J.ncaa.sum())}")
print(f"\n{'features':22s} {'model':9s} {'overall r':>18s} {'size-ctrl r':>18s}")
print("-" * 72)
best = {}
for fname, feats in FEATSETS.items():
    for mname, mk in MODELS.items():
        if len(feats) == 1 and mname != "ridge":
            continue
        ov, sc = [], []
        for s in range(NREP):
            o = cv_oos(feats, mk, s)
            ov.append(r_(o, y)); sc.append(size_ctrl(o, J.mw.values, y))
        ov, sc = np.array(ov), np.array(sc)
        best[(fname, mname)] = ov
        print(f"{fname:22s} {mname:9s} {ov.mean():9.3f} +- {ov.std():.3f}  "
              f"{sc.mean():12.3f} +- {sc.std():.3f}")

# paired comparison against the better single arm, same folds
print("\npaired gain over the better single arm (same folds, 10 repeats):")
base = np.maximum(best[("A only (ours ep4)", "ridge")], best[("B only (theirs ep13)", "ridge")])
for k, v in best.items():
    if "only" in k[0]: continue
    d = v - base
    print(f"  {k[0]:22s} {k[1]:9s} {d.mean():+.3f} +- {d.std():.3f}   "
          f"repeats better: {int((d>0).sum())}/{NREP}")

#!/usr/bin/env python3
"""
Join the Pose-A embedding arm (this repo) with the residue arm (Downloads/
per_complex_test.csv) on the shared test complexes and ask two questions:

  1. how correlated are the two arms' PREDICTIONS with each other?
  2. how does each arm score on subsets (peptide class, measurement type,
     val-cluster overlap, MW, confidence)?

Both arms predict `value = 6 - pAff = log10(IC50/uM)`; lower = stronger.
"""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

R = Path(__file__).resolve().parents[1]
C = R / "data/vanilla/consolidated"
OTHER = Path("/home/nilsbeham/Downloads/per_complex_test.csv")

def pep_class(sid):
    t = os.path.realpath(C / "embeddings" / f"embeddings_{sid}.npz")
    if "/runs/" not in t: return "?"
    s = t.split("/runs/")[1].split("/")[0]
    return {"pose_a_eval1": "eval1 canonical", "pose_a_eval2": "eval2 non-canonical"}.get(s, s)

def mine(tag, col):
    d = pd.read_csv(next((R / tag / "validation_predictions").glob("*.csv")))
    return d.drop_duplicates("sample_id").set_index("sample_id")[["affinity_pred", "affinity_target"]] \
            .rename(columns={"affinity_pred": col})

A = mine("ckpt_score_vanilla_test", "poseA_untuned")
for t, c in (("ckpt_score_run2_ep4_test", "poseA_ep4"), ("ckpt_score_run2_ep40_test", "poseA_ep40")):
    A = A.join(mine(t, c).drop(columns="affinity_target"))

B = pd.read_csv(OTHER).drop_duplicates("sample_id").set_index("sample_id")
B = B.rename(columns={"pred_stock": "res_stock", "pred_shrinkinit": "res_shrinkinit",
                      "pred_epoch13": "res_ep13", "pred_epoch50": "res_ep50"})

J = A.join(B[["res_stock", "res_shrinkinit", "res_ep13", "res_ep50", "target",
              "measurement_type", "val_cluster_shared", "confidence", "mw",
              "receptor_name", "assay_id"]], how="inner")
J["cls"] = [pep_class(i) for i in J.index]
print(f"shared complexes: {len(J)}   (poseA {len(A)}, residue {len(B)})")

d = (J.affinity_target - J.target).abs()
print(f"target agreement between arms: max |diff| = {d.max():.2e}   -> same labels\n")

PRED = ["poseA_untuned", "poseA_ep4", "poseA_ep40",
        "res_stock", "res_shrinkinit", "res_ep13", "res_ep50"]

# ---------------------------------------------------------------- 1. agreement
print("=" * 78)
print("1. HOW RELATED ARE THE PREDICTIONS  (Pearson r between model outputs)")
print("=" * 78)
M = J[PRED].corr()
print(f"{'':16s}" + "".join(f"{c.replace('poseA_','A:').replace('res_','R:'):>15s}" for c in PRED))
for a in PRED:
    print(f"{a.replace('poseA_','A:').replace('res_','R:'):16s}" +
          "".join(f"{M.loc[a,b]:15.3f}" for b in PRED))

print("\nkey cross-arm pairs (same role, different input encoding):")
for a, b, why in (("poseA_untuned", "res_stock", "both untuned Boltz-2"),
                  ("poseA_ep40", "res_ep13", "each arm's selected checkpoint"),
                  ("poseA_ep4", "res_ep13", "early-stop vs selected"),
                  ("poseA_ep40", "res_ep50", "each arm's final epoch")):
    r = stats.pearsonr(J[a], J[b])[0]; rho = stats.spearmanr(J[a], J[b])[0]
    print(f"  {a:14s} vs {b:14s}  r={r:+.3f}  rho={rho:+.3f}   ({why})")

print("\nagreement WITHIN each arm (how much did fine-tuning move the output?):")
for a, b in (("poseA_untuned", "poseA_ep40"), ("poseA_ep4", "poseA_ep40"),
             ("res_stock", "res_ep13"), ("res_ep13", "res_ep50")):
    print(f"  {a:14s} vs {b:14s}  r={stats.pearsonr(J[a],J[b])[0]:+.3f}")

# ---------------------------------------------------------------- 2. subsets
def r_(p, y):
    return np.nan if len(p) < 3 or np.std(p) == 0 else float(stats.pearsonr(p, y)[0])

def mae(p, y): return float(np.abs(p - y).mean())

def subset(mask, name):
    s = J[mask]
    if len(s) < 15:
        print(f"\n--- {name}: n={len(s)}, skipped ---"); return
    y = s.affinity_target
    print(f"\n=== {name}   n={len(s)}  {s.assay_id.nunique()} assays  "
          f"corr(MW,aff) {r_(s.mw, y):+.3f} ===")
    print(f"{'model':18s} {'r':>8s} {'rho':>8s} {'MAE':>8s}")
    for c in PRED:
        print(f"{c:18s} {r_(s[c], y):8.3f} "
              f"{stats.spearmanr(s[c], y)[0]:8.3f} {mae(s[c], y):8.3f}")

print("\n" + "=" * 78)
print("2. PERFORMANCE BY SUBSET")
print("=" * 78)
subset(J.index == J.index, "ALL SHARED COMPLEXES")
for c in sorted(J.cls.unique()):
    if c != "?": subset(J.cls == c, f"peptide class: {c}")
for m in J.measurement_type.value_counts().index:
    subset(J.measurement_type == m, f"measurement type: {m}")
subset(J.val_cluster_shared == 0, "val-cluster overlap REMOVED (>=90% id to a val receptor)")
subset(J.val_cluster_shared == 1, "val-cluster overlap ONLY (the leaked rows)")
q = pd.qcut(J.mw, 3, labels=["MW low", "MW mid", "MW high"])
for b in ["MW low", "MW mid", "MW high"]:
    subset(q == b, f"{b}  ({J.mw[q==b].min():.0f}-{J.mw[q==b].max():.0f} Da)")

J.to_csv(R / "results/run2/cross_arm_joined.csv")
print(f"\nwrote {R}/results/run2/cross_arm_joined.csv")

#!/usr/bin/env python3
"""
Compare two scored checkpoints on the same rows, with honest uncertainty.

    tools/compare_ckpts.py <dirA> <dirB> [--label-a X --label-b Y]

Each dir is a `tools/score_ckpt.sh` output (ckpt_score_*/), or anything with
validation_predictions/*.csv. Only rows present in BOTH are used, so the two
models are compared on identical data.

Reports, for the pooled rows and split by peptide class:

  overall r    Pearson r(pred, target), assay ignored -- THE PROJECT OBJECTIVE
  within MW    the same correlation computed inside molecular-weight octiles and
               pooled. Untuned Boltz-2's affinity head is largely a size readout
               (corr(pred,MW) = -0.86), so a gain in `overall` that does not show
               up here is not new skill, it is the size signal being re-expressed.
  MAE          mean |pred - target|, log10 IC50 (uM)

Confidence intervals resample ASSAYS with replacement, not rows: rows sharing an
assay share a receptor and a measurement protocol and are not independent.
Both models see the same resample each iteration, so the comparison is paired and
the shared sampling noise cancels.

eval1 = canonical peptides, eval2 = non-canonical (NCAA). Class is read from where
the embeddings symlink points, the same way tools/rebuild_eval_split.py reads it.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "data/vanilla/consolidated"
NBOOT = 4000


def meta():
    m = {}
    for mf in ("manifest_v2.json", "manifest_val_v2.json", "manifest_test_v2.json"):
        f = C / mf
        if not f.is_file():
            continue
        for r in json.loads(f.read_text())["records"]:
            a = r.get("affinity") or {}
            if "mw" in a:
                m.setdefault(r["id"], (a["mw"], a.get("assay_id"), a.get("measurement_type")))
    return m


def pep_class(sid):
    t = os.path.realpath(C / "embeddings" / f"embeddings_{sid}.npz")
    if "/runs/" not in t:
        return "?"
    s = t.split("/runs/")[1].split("/")[0]
    return {"pose_a_eval1": "eval1 (canonical)",
            "pose_a_eval2": "eval2 (non-canonical)"}.get(s, s)


def load(d: Path, M):
    csvs = sorted(d.glob("validation_predictions/*.csv")) or sorted(d.glob("*.csv"))
    if not csvs:
        sys.exit(f"no prediction CSV under {d}")
    x = pd.read_csv(csvs[0]).drop_duplicates("sample_id").set_index("sample_id")
    keep = [i for i in x.index if i in M]
    if len(keep) < len(x):
        print(f"  note: {len(x)-len(keep)} of {len(x)} rows in {d.name} "
              f"are not in the v2 manifests and are dropped", file=sys.stderr)
    x = x.loc[keep]
    x["mw"] = [M[i][0] for i in x.index]
    x["assay"] = [M[i][1] for i in x.index]
    x["cls"] = [pep_class(i) for i in x.index]
    return x


def r_(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(stats.pearsonr(a, b)[0])


def within_mw(d, nb=8):
    if len(d) < 3 * nb:
        nb = max(2, len(d) // 12)
    d = d.copy()
    try:
        d["b"] = pd.qcut(d.mw, nb, labels=False, duplicates="drop")
    except ValueError:
        return float("nan")
    a, b = [], []
    for _, g in d.groupby("b"):
        if len(g) < 2:
            continue
        a += list(g.affinity_pred - g.affinity_pred.mean())
        b += list(g.affinity_target - g.affinity_target.mean())
    return r_(a, b)


def block(tag, A, B, la, lb, boot=True):
    k = A.index.intersection(B.index)
    if len(k) < 20:
        print(f"\n=== {tag}: only {len(k)} shared rows, skipped ===")
        return
    A, B = A.loc[k], B.loc[k]
    y = A.affinity_target
    print(f"\n=== {tag}   n={len(k)}  {A.assay.nunique()} assays  "
          f"corr(MW,affinity) {r_(A.mw, y):+.3f} ===")
    print(f"{'':16s} {'overall r':>10s} {'within MW':>10s} {'MAE':>8s}")
    for nm, d in ((la, A), (lb, B)):
        print(f"{nm:16.16s} {r_(d.affinity_pred, y):10.3f} {within_mw(d):10.3f} "
              f"{float((d.affinity_pred - y).abs().mean()):8.3f}")
    if not boot:
        return
    g = {a: i.values for a, i in A.groupby("assay").groups.items()}
    ks = list(g)
    rng = np.random.default_rng(0)
    do, dw = [], []
    for _ in range(NBOOT):
        p = np.concatenate([g[ks[i]] for i in rng.integers(0, len(ks), len(ks))])
        do.append(r_(B.affinity_pred.loc[p], y.loc[p]) - r_(A.affinity_pred.loc[p], y.loc[p]))
        dw.append(within_mw(B.loc[p]) - within_mw(A.loc[p]))
    for nm, arr in (("overall", np.array(do)), ("within MW", np.array(dw))):
        arr = arr[np.isfinite(arr)]
        if not len(arr):
            continue
        lo, hi = np.percentile(arr, [2.5, 97.5])
        verdict = "" if (lo < 0 < hi) else "   <- excludes zero"
        print(f"  delta {nm:10s} {arr.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
              f"P(B>A) {100*(arr > 0).mean():.1f}%{verdict}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir_a", type=Path)
    ap.add_argument("dir_b", type=Path)
    ap.add_argument("--label-a", default=None)
    ap.add_argument("--label-b", default=None)
    a = ap.parse_args()
    la = a.label_a or a.dir_a.name.replace("ckpt_score_", "")
    lb = a.label_b or a.dir_b.name.replace("ckpt_score_", "")

    M = meta()
    A, B = load(a.dir_a, M), load(a.dir_b, M)
    print(f"A = {la}   ({a.dir_a})")
    print(f"B = {lb}   ({a.dir_b})")

    block("ALL ROWS", A, B, la, lb)
    for cls in sorted(set(A.cls)):
        if cls == "?":
            continue
        block(cls, A[A.cls == cls], B[B.cls == cls], la, lb)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
Full metric panel for every scored checkpoint on the shared TEST rows, with a
paired assay-level bootstrap against the reference model.

    tools/ab_table.py 4 40              # models to include
    tools/ab_table.py 4 40 --ref 40     # bootstrap everything against epoch 40

Metrics -- all of them, because they disagree and the disagreement is the finding:

  overall r        Pearson(pred, target), assay ignored.  THE DECLARED TARGET.
  Spearman rho     rank version of the same, robust to the log-scale tail.
  size-ctrl r      Pearson inside molecular-weight octiles, pooled.  Strips the
                   size readout the untuned head leans on (corr(pred,MW) -0.78).
  within-assay r   assay-mean-centred residuals pooled over assays with n>=2.
                   THE RANKING OBJECTIVE -- "can it order compounds in one assay".
  within-assay r*  mean of per-assay Pearson over assays with n>=3.  The other
                   definition used in this project (tools/epoch_index.py); it
                   weights small assays equally and reads lower.
  between-assay r  Pearson over per-assay means.  How much of `overall` is just
                   getting assay difficulty right rather than ranking within it.
  pairs ordered    % of within-assay compound pairs ranked in the right order.
                   50% = coin flip.
  w-spread         sd(predicted within-assay spread) / sd(true).  <1 = the model
                   compresses the dynamic range inside an assay.
  MAE              mean |pred - target|, log10 IC50 (uM).  "typical error".

Bootstrap resamples ASSAYS with replacement (rows in an assay share a receptor and
a protocol, so they are not independent). Both models see the same resample each
iteration, so the comparison is paired and shared noise cancels.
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
                m.setdefault(r["id"], (a["mw"], a.get("assay_id")))
    return m


def pep_class(sid):
    t = os.path.realpath(C / "embeddings" / f"embeddings_{sid}.npz")
    if "/runs/" not in t:
        return "?"
    s = t.split("/runs/")[1].split("/")[0]
    return {"pose_a_eval1": "eval1 canonical",
            "pose_a_eval2": "eval2 non-canonical"}.get(s, s)


def load(d, M):
    csvs = sorted(Path(d).glob("validation_predictions/*.csv"))
    if not csvs:
        sys.exit(f"no prediction CSV under {d}")
    x = pd.read_csv(csvs[0]).drop_duplicates("sample_id").set_index("sample_id")
    x = x.loc[[i for i in x.index if i in M]]
    x["mw"] = [M[i][0] for i in x.index]
    x["assay"] = [M[i][1] for i in x.index]
    x["cls"] = [pep_class(i) for i in x.index]
    return x


# ---------------------------------------------------------------- metrics
def r_(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.pearsonr(a, b)[0])


def rho_(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(stats.spearmanr(a, b)[0])


def size_ctrl(d, nb=8):
    if len(d) < 3 * nb:
        nb = max(2, len(d) // 12)
    d = d.copy()
    try:
        d["b"] = pd.qcut(d.mw, nb, labels=False, duplicates="drop")
    except ValueError:
        return np.nan
    a, b = [], []
    for _, g in d.groupby("b"):
        if len(g) < 2:
            continue
        a += list(g.affinity_pred - g.affinity_pred.mean())
        b += list(g.affinity_target - g.affinity_target.mean())
    return r_(a, b)


def _centred(d):
    """assay-mean-centred pred/target over assays with >=2 rows"""
    g = d.groupby("assay")
    keep = d[d.assay.isin(g.size()[g.size() >= 2].index)].copy()
    if len(keep) < 3:
        return None
    keep["pw"] = keep.affinity_pred - keep.groupby("assay").affinity_pred.transform("mean")
    keep["tw"] = keep.affinity_target - keep.groupby("assay").affinity_target.transform("mean")
    return keep


def within_pooled(d):
    k = _centred(d)
    return np.nan if k is None else r_(k.pw, k.tw)


def within_mean(d):
    rs = [np.corrcoef(g.affinity_pred, g.affinity_target)[0, 1]
          for _, g in d.groupby("assay")
          if len(g) >= 3 and g.affinity_pred.std() > 0 and g.affinity_target.std() > 0]
    return float(np.mean(rs)) if rs else np.nan


def between(d):
    m = d.groupby("assay").agg(p=("affinity_pred", "mean"), t=("affinity_target", "mean"))
    return r_(m.p, m.t)


def pairs_ok(d):
    k = _centred(d)
    if k is None:
        return np.nan
    ok = tot = 0
    for _, g in k.groupby("assay"):
        v, q = g.tw.values, g.pw.values
        n = len(g)
        for i in range(n):
            for j in range(i + 1, n):
                if v[i] == v[j]:
                    continue
                tot += 1
                ok += (np.sign(v[i] - v[j]) == np.sign(q[i] - q[j]))
    return 100.0 * ok / tot if tot else np.nan


def wspread(d):
    k = _centred(d)
    if k is None or k.tw.std() == 0:
        return np.nan
    return float(k.pw.std() / k.tw.std())


def mae(d):
    return float((d.affinity_pred - d.affinity_target).abs().mean())


METRICS = [
    ("overall r",       lambda d: r_(d.affinity_pred, d.affinity_target), "%9.3f"),
    ("Spearman rho",    lambda d: rho_(d.affinity_pred, d.affinity_target), "%9.3f"),
    ("size-ctrl r",     size_ctrl,      "%9.3f"),
    ("within-assay r",  within_pooled,  "%9.3f"),
    ("within-assay r*", within_mean,    "%9.3f"),
    ("between-assay r", between,        "%9.3f"),
    ("pairs ordered %", pairs_ok,       "%8.1f%%"),
    ("w-spread",        wspread,        "%9.2f"),
    ("MAE",             mae,            "%9.3f"),
]
# pairs_ok is O(n^2) per assay; bootstrapping it 4000x is too slow -> point estimate only
BOOT_METRICS = ["overall r", "Spearman rho", "size-ctrl r", "within-assay r",
                "between-assay r", "MAE"]


def panel(D, keys, title, ref, nboot):
    if len(keys) < 20:
        print(f"\n--- {title}: only {len(keys)} rows, skipped ---")
        return
    sub = {k: d.loc[keys] for k, d in D.items()}
    any_d = next(iter(sub.values()))
    y, mw = any_d.affinity_target, any_d.mw
    print(f"\n=== {title}   n={len(keys)}  {any_d.assay.nunique()} assays  "
          f"corr(MW,affinity) {r_(mw, y):+.3f}  "
          f"MW-only control r {abs(r_(mw, y)):.3f} ===")

    names = list(sub)
    w = max(len(n) for n in names) + 2
    print(f"{'metric':17s}" + "".join(f"{n:>{max(w,10)}s}" for n in names))
    vals = {}
    for label, fn, fmt in METRICS:
        row = []
        for n in names:
            v = fn(sub[n])
            vals[(label, n)] = v
            row.append("       nan" if not np.isfinite(v) else (fmt % v))
        print(f"{label:17s}" + "".join(f"{c:>{max(w,10)}s}" for c in row))

    if ref not in sub or len(names) < 2 or nboot == 0:
        return
    others = [n for n in names if n != ref]
    print(f"\n  paired assay-level bootstrap, {nboot} resamples, vs {ref}:")
    groups = {a: i.values for a, i in any_d.groupby("assay").groups.items()}
    ks = list(groups)
    rng = np.random.default_rng(0)
    draws = [np.concatenate([groups[ks[i]] for i in rng.integers(0, len(ks), len(ks))])
             for _ in range(nboot)]
    for label, fn, _ in METRICS:
        if label not in BOOT_METRICS:
            continue
        for n in others:
            arr = np.array([fn(sub[n].loc[p]) - fn(sub[ref].loc[p]) for p in draws])
            arr = arr[np.isfinite(arr)]
            if not len(arr):
                continue
            lo, hi = np.percentile(arr, [2.5, 97.5])
            mark = "" if (lo < 0 < hi) else "   <- excludes zero"
            print(f"    {label:16s} {n:>10s} - {ref:<10s} {arr.mean():+.3f}  "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]  P(>0) {100*(arr>0).mean():5.1f}%{mark}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", nargs="*", type=int, default=[4, 40])
    ap.add_argument("--ref", default="untuned", help="model to bootstrap against")
    ap.add_argument("--nboot", type=int, default=NBOOT)
    ap.add_argument("--exclude", default="none",
                    choices=["none", "leak", "near", "valtest90", "all"],
                    help="none = all rows; leak = drop exact receptor/assay overlap "
                         "with train; near = leak plus near-duplicate receptors; "
                         "valtest90 = drop test rows whose receptor is >=90%% identical "
                         "to a VAL receptor (selection leak); all = leak+near+valtest90")
    ap.add_argument("--near-thresh", type=float, default=0.5,
                    help="5-mer containment above which a test receptor counts as "
                         "a near-duplicate of a train receptor (--exclude near)")
    a = ap.parse_args()

    M = meta()
    models = {}
    v = ROOT / "ckpt_score_vanilla_test"
    if v.is_dir():
        models["untuned"] = v
    for e in sorted(set(a.epochs)):
        p = ROOT / f"ckpt_score_run2_ep{e}_test"
        if p.is_dir():
            models[f"ep{e}"] = p
        else:
            print(f"note: {p.name} not scored yet, skipping", file=sys.stderr)
    if len(models) < 2:
        sys.exit("need at least two scored models")
    ref = a.ref if a.ref in models else list(models)[0]

    D = {k: load(p, M) for k, p in models.items()}
    keys = sorted(set.intersection(*[set(d.index) for d in D.values()]))
    print(f"models: {', '.join(D)}    shared test rows: {len(keys)}    reference: {ref}")

    if a.exclude != "none":
        flags = ROOT / "results/run2/test_v2_leakage_flags.csv"
        if not flags.is_file():
            sys.exit(f"{flags} missing -- run tools/leak_flags.py first")
        F = pd.read_csv(flags).set_index("sample_id")
        drop, why = set(), []
        if a.exclude in ("leak", "near", "all"):
            drop |= set(F.index[F.receptor_in_train | F.assay_in_train])
            why.append("exact receptor or assay also in train")
        if a.exclude in ("near", "all"):
            drop |= set(F.index[F.near_train > a.near_thresh])
            why.append(f"receptor >{a.near_thresh:.2f} 5-mer containment in a train receptor")
        if a.exclude in ("valtest90", "all"):
            vt = ROOT / "results/run2/leak90_val-test_test_rows.csv"
            if not vt.is_file():
                sys.exit(f"{vt} missing -- run tools/identity_audit.py first")
            drop |= set(pd.read_csv(vt).sample_id)
            why.append("receptor >=90% identical to a VAL receptor")
        gone = [k for k in keys if k in drop]
        keys = [k for k in keys if k not in drop]
        print(f"LEAK FILTER '{a.exclude}': dropped {len(gone)} of "
              f"{len(gone)+len(keys)} rows  ({'; '.join(why)})")
        if a.exclude in ("leak", "near", "all"):
            print(f"  exact receptor overlap : {int(F.receptor_in_train.sum())} rows")
            print(f"  exact assay overlap    : {int(F.assay_in_train.sum())} rows")
        if a.exclude in ("near", "all"):
            print(f"  near-duplicate receptor: {int((F.near_train > a.near_thresh).sum())} rows")
        if a.exclude in ("valtest90", "all"):
            n = len(pd.read_csv(ROOT / "results/run2/leak90_val-test_test_rows.csv"))
            print(f"  >=90% identical to val : {n} rows")
        print(f"  remaining              : {len(keys)} rows")

    panel(D, keys, "TEST, all rows", ref, a.nboot)
    cls = D[ref].loc[keys].cls
    for c in sorted(set(cls)):
        if c == "?":
            continue
        panel(D, [k for k in keys if cls[k] == c], f"TEST, {c}", ref, a.nboot)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

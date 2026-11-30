#!/usr/bin/env python3
"""
Index every checkpoint run 2 saved, next to the metrics of the epoch that saved it.

Run 2 keeps every epoch (save_top_k=-1, val_check_interval=1.0), so the run leaves
behind ~50 four-gigabyte files named `epoch=N-step=M.ckpt` and ~50 prediction CSVs
named `val_predictions_epoch_N.csv`. This joins the two on epoch number and prints
one row per epoch, so you can pick a checkpoint by what it actually scored instead
of by filename.

Metrics are recomputed here from the raw per-epoch predictions rather than scraped
from the log, so they are reproducible:

  r          overall Pearson r(pred, target) -- THE PROJECT OBJECTIVE, assay ignored
  r_size     the same correlation with molecular weight partialled out. Untuned
             Boltz-2's affinity head is largely a size readout (corr(pred,MW)=-0.86),
             so a jump in `r` that is not matched in `r_size` is not new skill.
  within_r   mean within-assay Pearson over assays with >=3 rows (secondary metric)
  MAE        mean |pred - target| in log10 IC50 (uM) units

    tools/epoch_index.py                       # defaults to ckpt_run2
    tools/epoch_index.py --root ckpt_run2 --csv results/run2/epoch_index.csv
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONS = ROOT / "data/vanilla/consolidated"


def load_meta():
    """sample_id -> (assay_id, molecular weight). Both v2 manifests, val rows only."""
    assay, mw = {}, {}
    for name in ("manifest_v2.json", "manifest_val_v2.json", "manifest_test_v2.json"):
        f = CONS / name
        if not f.is_file():
            continue
        for rec in json.loads(f.read_text())["records"]:
            aff = rec.get("affinity") or {}
            rid = rec["id"]
            assay.setdefault(rid, aff.get("assay_id"))
            m = aff.get("mw") or aff.get("molecular_weight")
            if m is not None:
                mw.setdefault(rid, float(m))
    return assay, mw


def partial_r(x, y, z):
    """corr(x, y) with z partialled out of both."""
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 10:
        return float("nan")
    x, y, z = x[ok], y[ok], z[ok]
    if np.std(z) == 0:
        return float(np.corrcoef(x, y)[0, 1])
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def within_assay_r(d):
    rs = []
    for _, g in d.groupby("assay"):
        if len(g) >= 3 and g.affinity_pred.std() > 0 and g.affinity_target.std() > 0:
            rs.append(np.corrcoef(g.affinity_pred, g.affinity_target)[0, 1])
    return float(np.mean(rs)) if rs else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=ROOT / "ckpt_run2")
    ap.add_argument("--csv", type=Path, default=None, help="also write the table here")
    a = ap.parse_args()

    preds = sorted(a.root.rglob("val_predictions_epoch_*.csv"))
    ckpts = {}
    for c in a.root.rglob("*.ckpt"):
        m = re.search(r"epoch=(\d+)", c.name)
        if m:
            ckpts[int(m.group(1))] = c
    if not preds:
        print(f"no per-epoch predictions under {a.root} -- has run 2 started?",
              file=sys.stderr)
        return 1

    assay, mw = load_meta()
    rows = []
    for f in preds:
        ep = int(re.search(r"epoch_(\d+)", f.name).group(1))
        d = pd.read_csv(f)
        d["assay"] = d.sample_id.map(assay).fillna("__none__")
        d["mw"] = d.sample_id.map(mw)
        ck = ckpts.get(ep)
        rows.append({
            "epoch": ep,
            "n": len(d),
            "r": float(np.corrcoef(d.affinity_pred, d.affinity_target)[0, 1]),
            "r_size": partial_r(d.affinity_pred.to_numpy(float),
                                d.affinity_target.to_numpy(float),
                                d.mw.to_numpy(float)),
            "within_r": within_assay_r(d),
            "mae": float((d.affinity_pred - d.affinity_target).abs().mean()),
            "ckpt": str(ck.relative_to(ROOT)) if ck else "MISSING",
        })

    t = pd.DataFrame(rows).sort_values("epoch")
    have_mw = t.r_size.notna().any()
    print(f"{len(t)} epochs indexed from {a.root}")
    if not have_mw:
        print("NOTE: no molecular weight in the manifests -> r_size is blank.")
    print()
    print(f"{'ep':>3} {'n':>5} {'r':>7} {'r_size':>7} {'within':>7} {'MAE':>6}  ckpt")
    for _, x in t.iterrows():
        rs = f"{x.r_size:+.3f}" if np.isfinite(x.r_size) else "     --"
        flag = "  <-- MISSING CHECKPOINT" if x.ckpt == "MISSING" else ""
        print(f"{x.epoch:>3} {x.n:>5} {x.r:+.3f} {rs:>7} {x.within_r:+.3f} "
              f"{x.mae:6.3f}  {Path(x.ckpt).name}{flag}")

    best = t.loc[t.r.idxmax()]
    print(f"\nbest overall r: epoch {int(best.epoch)}  r={best.r:+.4f}  "
          f"MAE={best.mae:.3f}\n  {best.ckpt}")
    missing = (t.ckpt == "MISSING").sum()
    if missing:
        print(f"\nWARNING: {missing} epochs validated but have no checkpoint on disk.",
              file=sys.stderr)

    if a.csv:
        a.csv.parent.mkdir(parents=True, exist_ok=True)
        t.to_csv(a.csv, index=False)
        print(f"\nwrote {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

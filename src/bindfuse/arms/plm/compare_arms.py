#!/usr/bin/env python3
"""compare_arms.py -- PLM vs the Boltz residue arm on the SAME v2 test rows.

The two arms are not trained on matched rows and never have been -- the PLM
qualifies on 1127 rows with no usable structure -- so a comparison of the two
training sets is meaningless. What IS meaningful, and what this does, is compare
the two on identical EVALUATION rows: the 446 canonical rows of v2 test, which
verified here as an exact id-for-id match against the residue arm's per-complex
dump. Label conventions differ (PLM predicts pAff, Boltz predicts 6 - pAff) and
are reconciled, not assumed.

The paired bootstrap resamples ASSAYS, and resamples them ONCE per draw for both
arms, so the interval is on the DIFFERENCE between arms rather than on two
independent intervals that a reader would have to eyeball for overlap.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))
from .score_v2 import metrics, mw

HERE = Path(__file__).parent
RESIDUE = Path("/home/nilsbeham/boltz_residue_finetune_2026-08-20/results/per_complex_test.csv")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plm-preds", type=Path, required=True,
                    help="results/preds_test_<name>.csv from score_v2.py")
    ap.add_argument("--plm-col", required=True, help="prediction column to use")
    ap.add_argument("--boltz-cols", default="pred_stock,pred_shrinkinit,pred_epoch13,pred_epoch50")
    ap.add_argument("--n-boot", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=HERE / "results/arm_comparison_test.csv")
    a = ap.parse_args()

    plm = pd.read_csv(a.plm_preds)
    res = pd.read_csv(RESIDUE)
    j = plm.merge(res, left_on="dataset_row_id", right_on="sample_id", how="inner",
                  suffixes=("", "_res"))
    assert len(j) == len(plm), f"only {len(j)} of {len(plm)} PLM rows found in the residue dump"
    # Boltz predicts 6 - pAff. Convert to pAff so every column is on one scale and
    # the sign of a correlation means the same thing in every row of the table.
    lab = j.pAff.values
    assert np.abs(j.target.values + lab - 6).max() < 1e-4, "label conventions disagree"
    assay = j.assay_id.values.astype(str)
    size = j.mw.values

    cols = {"PLM (this arm)": j[a.plm_col].values}
    for c in a.boltz_cols.split(","):
        cols[f"boltz {c.replace('pred_', '')}"] = 6.0 - j[c].values

    print(f"\nv2 TEST, canonical, n={len(j)} rows / {len(set(assay))} assays "
          f"-- identical rows for every arm\n")
    hdr = (f"{'arm':<24s} {'r':>8s} {'rho':>8s} {'within':>8s} {'between':>8s} "
           f"{'sizectl':>8s} {'MAE':>7s} {'pairs':>7s} {'spread':>7s}")
    print(hdr); print("-" * len(hdr))
    M = {}
    for name, p in cols.items():
        m = metrics(p, lab, assay, size)
        M[name] = m
        print(f"{name:<24s} {m['pearson']:+8.4f} {m['spearman']:+8.4f} "
              f"{m['within_r']:+8.4f} {m['between_r']:+8.4f} {m['size_ctrl_r']:+8.4f} "
              f"{m['mae']:7.4f} {m['pairs_ordered']:7.3f} {m['spread_ratio']:7.4f}")

    # paired assay bootstrap on the DIFFERENCE, PLM minus each Boltz arm
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(assay == u) for u in pd.unique(assay)]
    keys = ["pearson", "spearman", "within_r"]
    diffs = {n: {k: [] for k in keys} for n in cols if n != "PLM (this arm)"}
    for _ in range(a.n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        rl = np.concatenate([[str(j_)] * len(groups[i]) for j_, i in enumerate(pick)])
        try:
            base = metrics(cols["PLM (this arm)"][idx], lab[idx], rl, size[idx])
            for n in diffs:
                o = metrics(cols[n][idx], lab[idx], rl, size[idx])
                for k in keys:
                    diffs[n][k].append(base[k] - o[k])
        except Exception:
            continue
    print(f"\npaired assay bootstrap, PLM minus each Boltz arm ({a.n_boot} draws):")
    for n, d in diffs.items():
        parts = []
        for k in keys:
            v = np.array(d[k])
            lo, hi = np.percentile(v, [2.5, 97.5])
            star = "" if lo <= 0 <= hi else "  *"
            parts.append(f"{k} {v.mean():+.4f} [{lo:+.4f},{hi:+.4f}]{star}")
        print(f"  vs {n:<22s} " + "   ".join(parts))
    print("  * = interval excludes zero")

    out = j[["dataset_row_id", "assay_id", "pAff", "mw", "pep_len"]].copy()
    for name, p in cols.items():
        out[name.replace(" ", "_")] = p
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    (a.out.with_suffix(".json")).write_text(json.dumps(M, indent=1))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

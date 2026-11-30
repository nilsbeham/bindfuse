#!/usr/bin/env python3
"""rank_ceiling.py -- is within-assay ranking learnable here at all?

The fine-tune is not beating the vanilla model's 54.6 % within-assay pair
accuracy, and the ranking loss appears to be driving the predictions toward a
constant. Before changing the objective it is worth knowing whether the signal
exists in the first place.

This fits deliberately dumb models on cheap RDKit descriptors of the ligand and
scores them the same way: fraction of same-assay pairs ordered correctly on the
frozen validation set.

  * if trivial features clear 54.6 %, the signal is there and the model/objective
    is at fault
  * if nothing clears it, within-assay ranking is genuinely hard from this input
    and no loss tweak will rescue it
"""
from __future__ import annotations
import json, pickle, sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
RDLogger.DisableLog("rdApp.*")

C = Path("data/vanilla/consolidated")

DESCS = {
    "mw": Descriptors.MolWt,
    "heavy_atoms": lambda m: m.GetNumHeavyAtoms(),
    "logp": Descriptors.MolLogP,
    "tpsa": Descriptors.TPSA,
    "hbd": rdMolDescriptors.CalcNumHBD,
    "hba": rdMolDescriptors.CalcNumHBA,
    "rotb": rdMolDescriptors.CalcNumRotatableBonds,
    "rings": rdMolDescriptors.CalcNumRings,
    "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings,
    "fracsp3": rdMolDescriptors.CalcFractionCSP3,
}


def featurise(ids):
    rows = []
    for rid in ids:
        with (C / "mols" / f"{rid}.pkl").open("rb") as f:
            mols = pickle.load(f)  # noqa: S301
        k = [x for x in mols if x.startswith("LIG")]
        m = mols[k[0]]
        r = {}
        for name, fn in DESCS.items():
            try:
                r[name] = float(fn(m))
            except Exception:
                r[name] = np.nan
        rows.append(r)
    return pd.DataFrame(rows, index=list(ids))


def pair_acc(df, pred_col):
    ok = tot = 0
    for _, g in df.groupby("assay"):
        for i, j in combinations(range(len(g)), 2):
            a, b = g.iloc[i], g.iloc[j]
            if a["target"] == b["target"]:
                continue
            tot += 1
            ok += (a[pred_col] - b[pred_col]) * (a["target"] - b["target"]) > 0
    return (ok / tot if tot else float("nan")), tot


def main() -> int:
    man = json.loads((C / "manifest.json").read_text())["records"]
    vs = set((C / "val_split.txt").read_text().split())
    def frame(recs):
        return pd.DataFrame([{"id": r["id"], "assay": r["affinity"]["assay_id"],
                              "target": r["affinity"]["value"]} for r in recs]).set_index("id")
    tr = frame([r for r in man if r["id"] not in vs])
    va = frame([r for r in man if r["id"] in vs])
    print(f"train {len(tr)}  val {len(va)}")

    Xtr, Xva = featurise(tr.index), featurise(va.index)
    # a descriptor that fails on every peptide has a NaN median; drop it entirely
    good = [c for c in Xtr.columns if Xtr[c].notna().any()]
    dropped = [c for c in Xtr.columns if c not in good]
    if dropped:
        print(f"  (descriptors unavailable for these ligands, dropped: {dropped})")
    med = Xtr[good].median()
    Xtr, Xva = Xtr[good].fillna(med).fillna(0.0), Xva[good].fillna(med).fillna(0.0)

    from sklearn.linear_model import Ridge
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler

    sc = StandardScaler().fit(Xtr)
    results = {}
    for name, model in (("ridge on descriptors", Ridge(alpha=1.0)),
                        ("gradient boosting", GradientBoostingRegressor(random_state=0))):
        model.fit(sc.transform(Xtr), tr["target"])
        va2 = va.copy()
        va2["pred"] = model.predict(sc.transform(Xva))
        acc, tot = pair_acc(va2, "pred")
        r = float(np.corrcoef(va2["pred"], va2["target"])[0, 1])
        results[name] = (acc, r, tot)

    # single descriptors, used raw as the score
    for d in [x for x in ("mw", "heavy_atoms", "logp", "rotb") if x in Xva.columns]:
        va2 = va.copy(); va2["pred"] = Xva[d].values
        acc, tot = pair_acc(va2, "pred")
        results[f"  raw {d} alone"] = (acc, float(np.corrcoef(va2['pred'], va2['target'])[0, 1]), tot)

    print(f"\n{'model':<26} {'pairs ordered right':>20} {'correlation':>13}")
    print(f"{'-'*62}")
    for k, (acc, r, tot) in results.items():
        print(f"{k:<26} {100*acc:>19.1f}% {r:>13.3f}")
    print(f"{'-'*62}")
    print(f"{'vanilla Boltz-2':<26} {54.6:>19.1f}% {0.110:>13.3f}")
    print(f"{'fine-tuned, epoch 1':<26} {52.9:>19.1f}% {0.241:>13.3f}")
    print(f"{'coin flip':<26} {50.0:>19.1f}% {0.0:>13.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

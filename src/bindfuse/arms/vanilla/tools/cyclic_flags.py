#!/usr/bin/env python3
"""
Cyclic vs linear for every test peptide, from the RDKit mol in
data/vanilla/consolidated/mols/<sample_id>.pkl.

A peptide is called CYCLIC if its ring system contains a macrocycle -- a ring of
>= 9 atoms. Amino-acid side-chain rings (Pro 5, His 5, Phe/Tyr 6, Trp 5+6) are
all <= 6, so the 9-atom floor separates backbone/disulfide macrocycles from
ordinary side chains without needing a sequence.

Also records the largest ring size and whether the macrocycle involves sulfur
(a disulfide bridge) so head-to-tail and SS cyclisation can be told apart.
"""
import pickle, sys
from pathlib import Path
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")

R = Path(__file__).resolve().parents[1]
C = R / "data/vanilla/consolidated"
MACRO = 9

ids = sorted(set((C / "test_split_v2.txt").read_text().split()))
rows = []
for sid in ids:
    f = C / "mols" / f"{sid}.pkl"
    rec = dict(sample_id=sid, max_ring=0, n_macro=0, cyclic=False, ss_macro=False, nat=0)
    try:
        d = pickle.load(open(f, "rb"))
        m = d if hasattr(d, "GetNumAtoms") else list(d.values())[0]
        rec["nat"] = m.GetNumAtoms()
        # stored mols are unsanitised -> RingInfo is empty until SSSR is run
        try:
            Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL ^
                                Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:
            Chem.GetSymmSSSR(m)
        ri = m.GetRingInfo()
        if ri.NumRings() == 0:
            Chem.GetSymmSSSR(m); ri = m.GetRingInfo()
        sizes = [len(r) for r in ri.AtomRings()]
        rec["max_ring"] = max(sizes) if sizes else 0
        macro = [r for r in ri.AtomRings() if len(r) >= MACRO]
        rec["n_macro"] = len(macro)
        rec["cyclic"] = len(macro) > 0
        rec["ss_macro"] = any(any(m.GetAtomWithIdx(a).GetSymbol() == "S" for a in r) for r in macro)
    except Exception as e:
        rec["err"] = str(e)[:60]
    rows.append(rec)

D = pd.DataFrame(rows)
out = R / "results/run2/test_v2_cyclic_flags.csv"
D.to_csv(out, index=False)
n = len(D)
print(f"test peptides: {n}")
print(f"  cyclic (macrocycle >= {MACRO} atoms) : {int(D.cyclic.sum())}  ({100*D.cyclic.mean():.1f}%)")
print(f"    of which involve sulfur (SS)      : {int(D.ss_macro.sum())}")
print(f"  linear                              : {int((~D.cyclic).sum())}")
print(f"  failed to load                      : {int(D.max_ring.isna().sum()) + int((D.nat==0).sum())}")
print(f"\nlargest-ring distribution: \n{D.max_ring.value_counts().sort_index().to_string()}")
print(f"\nwrote {out}")

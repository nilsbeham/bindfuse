#!/usr/bin/env python3
"""Apply ChEMBL's five exclusion rules + one repair to the corrected (structural) pull,
then add the NCAA flag.

IMPORTANT PROVENANCE NOTE: CHEMBL_ISSUES_AND_PLAN.md is not present on trex (verified
three times across sessions). The five rules and the repair are therefore RECONSTRUCTED
from the task brief's description of them, with each rule's operational definition written
out explicitly below and its catch verified against the live ChEMBL API. Counts are
recomputed from scratch on the corrected pull -- the old counts are not carried over.

Rules
  1 cell-based assays      -> BAO format is a cell-based format, or the assay names a cell type
  2 functional assays      -> assay_type == 'F'
  3 pA2 mislabelled as Kd  -> standard_type == 'Kd' while the raw `type` is a pA2-family
                              log-scale antagonist measure
  4 subunit-only targets   -> target pref_name designates an isolated subunit
  5 exact duplicates       -> identical (molecule, target, assay, type, value)
Repair
  R sign-flipped log conversion -> standard_value inconsistent with pchembl_value in the
                              way a 10^(9+p) instead of 10^(9-p) conversion produces
"""
import json
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/nilsbeham/boltz2_project")
import peptide_ncaa_flag as NC  # noqa: E402

SRC = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_corrected.csv"
OUT = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_cleaned.csv"
REPORT = "/home/nilsbeham/boltz2_project/_chembl2_cache/clean_report.json"

PA2_TYPES = re.compile(r"^\s*(pa2|pkb|pkb\'|pd2|pdx|pa50)\s*$", re.I)
SUBUNIT = re.compile(r"\bsubunit\b", re.I)
R = {}


def main():
    d = pd.read_csv(SRC, low_memory=False)
    R["rows_in"] = len(d)
    print(f"corrected pull rows: {len(d)}  ({d.activity_id.nunique()} activities)")

    # ---- pAff, used by the repair and by density later
    v = pd.to_numeric(d.standard_value, errors="coerce")
    d["pAff"] = np.where(v > 0, 9.0 - np.log10(v.where(v > 0)), np.nan)

    # ================= REPAIR R: sign-flipped log conversion =================
    pch = pd.to_numeric(d.pchembl_value, errors="coerce")
    have = pch.notna() & d.pAff.notna() & (d.standard_units.astype(str).str.strip() == "nM")
    delta = (d.pAff - pch).abs()
    # a +p/-p sign flip puts the computed pAff at 18 - p  (i.e. pAff + pchembl == 18)
    flip = have & (delta > 1.0) & ((d.pAff + pch - 18.0).abs() < 0.35)
    R["repair_signflip"] = int(flip.sum())
    print(f"\n[repair R] sign-flipped log conversions detected: {int(flip.sum())}")
    if flip.any():
        ex = d.loc[flip, ["activity_id", "standard_value", "pchembl_value", "pAff"]].head(5)
        print(ex.to_string(index=False))
        d.loc[flip, "standard_value_original"] = d.loc[flip, "standard_value"]
        d.loc[flip, "standard_value"] = 10 ** (9.0 - pch[flip])
        d.loc[flip, "pAff"] = pch[flip]
        d.loc[flip, "repaired"] = "signflip_log_conversion"
    # also report near-misses so the tolerance is auditable
    R["repair_other_pchembl_mismatch"] = int((have & (delta > 1.0) & ~flip).sum())
    print(f"[repair R] other pchembl/value mismatches (>1 log, NOT repaired): "
          f"{R['repair_other_pchembl_mismatch']}")

    # ================= EXCLUSIONS =================
    bao = (d.bao_label_assay.fillna("").astype(str) + " "
           + d.bao_label.fillna("").astype(str)).str.lower()
    ex1 = bao.str.contains("cell", na=False) | d.assay_cell_type.notna()
    ex2 = d.assay_type_full.astype(str).str.upper().eq("F") | \
        d.assay_type.astype(str).str.upper().eq("F")
    ex3 = d.standard_type.eq("Kd") & d["type"].astype(str).apply(
        lambda t: bool(PA2_TYPES.match(t)))
    ex4 = d.pref_name.fillna("").astype(str).apply(lambda s: bool(SUBUNIT.search(s)))
    dup_cols = ["molecule_chembl_id", "target_chembl_id", "assay_chembl_id",
                "standard_type", "standard_value"]
    ex5 = d.duplicated(subset=dup_cols, keep="first")

    for name, m in [("1_cell_based", ex1), ("2_functional", ex2), ("3_pA2_as_Kd", ex3),
                    ("4_subunit_target", ex4), ("5_exact_duplicate", ex5)]:
        R[f"excl_{name}"] = int(m.sum())
        print(f"[excl {name:18s}] {int(m.sum()):7d} rows")

    drop = ex1 | ex2 | ex3 | ex4 | ex5
    R["excl_union"] = int(drop.sum())
    print(f"[excl union (overlaps collapsed)] {int(drop.sum())} rows")

    d["excl_reason"] = ""
    for name, m in [("cell_based", ex1), ("functional", ex2), ("pA2_as_Kd", ex3),
                    ("subunit_target", ex4), ("exact_duplicate", ex5)]:
        d.loc[m, "excl_reason"] = d.loc[m, "excl_reason"] + name + ";"

    excluded = d[drop].copy()
    kept = d[~drop].copy()
    print(f"\nsurviving rows: {len(kept)}  (from {len(d)})")
    R["rows_surviving"] = len(kept)

    # residual non-binding assay types, reported not excluded (not one of the five rules)
    at = kept.assay_type_full.astype(str).str.upper().value_counts()
    R["residual_assay_types"] = {k: int(v) for k, v in at.items()}
    print("residual assay_type mix among survivors:", dict(list(at.items())[:6]))

    # ================= NCAA FLAG (flag, never exclude) =================
    print("\nannotating NCAA content...")
    seqs = kept.peptide_seq_1letter.where(kept.peptide_seq_1letter.notna(),
                                          kept.biotherapeutic_sequence)
    uniq = kept.assign(_s=seqs)[["molecule_chembl_id", "_s", "canonical_smiles"]] \
        .drop_duplicates("molecule_chembl_id")
    ann = {}
    for _, r in uniq.iterrows():
        ann[r.molecule_chembl_id] = NC.annotate(r._s, r.canonical_smiles)
    kept["ncaa_flag"] = kept.molecule_chembl_id.map(lambda m: ann.get(m, ("unknown",))[0])
    kept["ncaa_sites"] = kept.molecule_chembl_id.map(lambda m: ann.get(m, (None, 0))[1])
    kept["ncaa_evidence"] = kept.molecule_chembl_id.map(lambda m: ann.get(m, (None, 0, ""))[2])
    kept["ncaa_reason"] = kept.molecule_chembl_id.map(lambda m: ann.get(m, (None, 0, "", ""))[3])
    kept["has_sequence"] = kept.molecule_chembl_id.map(
        lambda m: ann.get(m, (None, 0, "", "", False))[4])
    kept["plm_usable"] = (kept.ncaa_flag == "canonical") & kept.has_sequence

    R["ncaa"] = {k: int(v) for k, v in kept.ncaa_flag.value_counts().items()}
    R["ncaa_evidence"] = {k: int(v) for k, v in kept.ncaa_evidence.value_counts().items()}
    R["plm_usable_rows"] = int(kept.plm_usable.sum())
    print("ncaa_flag:", R["ncaa"])
    print("evidence :", R["ncaa_evidence"])
    print(f"plm_usable rows: {R['plm_usable_rows']} ({100*kept.plm_usable.mean():.1f}%)  "
          f"-- gate for the PLM branch only; structural branches use all {len(kept)}")

    kept.to_csv(OUT, index=False)
    excluded.to_csv(OUT.replace("_cleaned.csv", "_excluded.csv"), index=False)
    print(f"\nwrote {OUT} ({len(kept)} rows x {kept.shape[1]} cols)")
    with open(REPORT, "w") as fh:
        json.dump(R, fh, indent=1, default=float)


if __name__ == "__main__":
    main()

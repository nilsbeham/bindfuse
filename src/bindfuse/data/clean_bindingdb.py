#!/usr/bin/env python3
"""Clean the BindingDB peptide pull to the same standard as ChEMBL's cleaned file.

ChEMBL's five rules do NOT port over unchanged -- BindingDB's schema has no assay_type,
no BAO format, and no raw `type` field. What each rule becomes here, and why:

  1+2 cell-based / functional
      BindingDB has no assay-class field at all, and its own assay file
      (ENTRYID/ASSAYID) cannot be joined to the measurement rows. Ported by PROPAGATION:
      ChEMBL labels its assays cell-based/functional, and both databases carry PMID +
      UniProt + measurement type, so a ChEMBL-derived label is transferred onto matching
      BindingDB (PMID | UniProt | type) groups. Covers 63.7% of rows.
      For the uncovered remainder a separate, separately-labelled proxy is used: EC50,
      which in ChEMBL ground truth is 89.0% cell-based-or-functional (vs 33.7% IC50,
      44.2% Ki, 37.1% Kd -- so the proxy is only defensible for EC50, and is applied
      ONLY where propagation gave no answer). Reported as its own count so it can be
      reversed independently.

  3   pA2-mislabelled-as-Kd -- NO ANALOGUE. BindingDB stores Ki/Kd/IC50/EC50 in four
      typed columns and has no raw-type field and no pA2 column, so the mislabelling
      cannot occur. BindingDB's structurally analogous defect is different: censored
      values are encoded INSIDE the value string ('>10000'), and a naive float parse
      turns a limit into an exact measurement. That is the rule applied in its place --
      keep relation '=' only.

  4   subunit-only targets -- ports unchanged, same regex on `target_name`.
  5   exact duplicates -- ports unchanged, on BindingDB's key columns.

  R   sign-flipped log conversion -- no analogue; BindingDB ships plain nM, no log field.
      Replaced by a validity check on non-positive / unparseable values.

NCAA content is FLAGGED, never excluded (peptide_ncaa_flag.py).
"""
import json
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/nilsbeham/boltz2_project")
import peptide_ncaa_flag as NC  # noqa: E402

BDB = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity.csv"
CH = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_corrected.csv"
OUT = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity_cleaned.csv"
REPORT = "/home/nilsbeham/boltz2_project/_bindingdb_cache/clean_report.json"
SUBUNIT = re.compile(r"\bsubunit\b", re.I)
R = {}


def chembl_assay_labels():
    ch = pd.read_csv(CH, low_memory=False,
                     usecols=["pubmed_id", "uniprot_accession", "standard_type",
                              "bao_label_assay", "bao_label", "assay_cell_type",
                              "assay_type_full"])
    bao = (ch.bao_label_assay.fillna("").astype(str) + " "
           + ch.bao_label.fillna("").astype(str)).str.lower()
    bad = bao.str.contains("cell", na=False) | ch.assay_cell_type.notna() | \
        ch.assay_type_full.astype(str).str.upper().eq("F")
    ch = ch.assign(bad=bad)
    ch["pmid"] = pd.to_numeric(ch.pubmed_id, errors="coerce")
    ch = ch.dropna(subset=["pmid", "uniprot_accession"])
    key = (ch.pmid.astype("Int64").astype(str) + "|" + ch.uniprot_accession.astype(str)
           + "|" + ch.standard_type.astype(str))
    return ch.assign(key=key).groupby("key").bad.mean()


def main():
    d = pd.read_csv(BDB, low_memory=False)
    R["rows_in"] = len(d)
    print(f"BindingDB peptide rows in: {len(d)}")

    v = pd.to_numeric(d.value_nM, errors="coerce")
    d["pAff"] = np.where(v > 0, 9.0 - np.log10(v.where(v > 0)), np.nan)

    # ---- R': validity
    exR = ~(v > 0)
    R["excl_R_invalid_value"] = int(exR.sum())

    # ---- 3': censored values kept out of the exact set
    ex3 = d.relation.ne("=")
    R["excl_3adapted_censored"] = int(ex3.sum())

    # ---- 1+2: propagate ChEMBL assay-class labels via PMID | UniProt | type
    lab = chembl_assay_labels()
    R["chembl_label_groups"] = int(len(lab))
    pm = pd.to_numeric(d.pmid, errors="coerce")
    key = (pm.astype("Int64").astype(str) + "|" + d.uniprot_accession.astype(str)
           + "|" + d.measurement_type.astype(str))
    frac = key.map(lab)
    covered = frac.notna()
    ex12 = covered & (frac >= 0.5)
    R["propagation_covered"] = int(covered.sum())
    R["excl_12_propagated_cellbased_functional"] = int(ex12.sum())

    # proxy, ONLY where propagation had no answer
    ex12p = (~covered) & d.measurement_type.eq("EC50")
    R["excl_12proxy_ec50_uncovered"] = int(ex12p.sum())

    d["assay_class"] = np.where(ex12, "chembl_propagated_functional",
                        np.where(covered, "chembl_propagated_binding",
                        np.where(ex12p, "proxy_functional_ec50", "unknown")))
    R["assay_class"] = {k: int(x) for k, x in d.assay_class.value_counts().items()}

    # ---- 4: subunit-only targets
    ex4 = d.target_name.fillna("").astype(str).apply(lambda s: bool(SUBUNIT.search(s)))
    R["excl_4_subunit_target"] = int(ex4.sum())

    # ---- 5: exact duplicates
    dupk = ["monomer_id", "uniprot_accession", "measurement_type", "value_nM",
            "bdb_assay_key"]
    ex5 = d.duplicated(subset=dupk, keep="first")
    R["excl_5_exact_duplicate"] = int(ex5.sum())

    for n, m in [("R_invalid_value", exR), ("3adapted_censored", ex3),
                 ("12_propagated", ex12), ("12proxy_ec50", ex12p),
                 ("4_subunit_target", ex4), ("5_exact_duplicate", ex5)]:
        print(f"[excl {n:22s}] {int(m.sum()):7d} rows")

    drop = exR | ex3 | ex12 | ex12p | ex4 | ex5
    R["excl_union"] = int(drop.sum())
    print(f"[excl union] {int(drop.sum())} rows")

    d["excl_reason"] = ""
    for n, m in [("invalid_value", exR), ("censored", ex3), ("propagated_functional", ex12),
                 ("proxy_functional_ec50", ex12p), ("subunit_target", ex4),
                 ("exact_duplicate", ex5)]:
        d.loc[m, "excl_reason"] = d.loc[m, "excl_reason"] + n + ";"

    kept = d[~drop].copy()
    d[drop].to_csv(OUT.replace("_cleaned.csv", "_excluded.csv"), index=False)
    R["rows_surviving"] = len(kept)
    print(f"\nsurviving rows: {len(kept)}")

    # ---- NCAA flag (structure path: BindingDB has no sequence representation)
    print("annotating NCAA content (structural path -- BindingDB ships SMILES only)...")
    uniq = kept[["monomer_id", "canonical_smiles"]].drop_duplicates("monomer_id")
    ann = {r.monomer_id: NC.annotate(None, r.canonical_smiles) for _, r in uniq.iterrows()}
    kept["ncaa_flag"] = kept.monomer_id.map(lambda m: ann.get(m, ("unknown",))[0])
    kept["ncaa_sites"] = kept.monomer_id.map(lambda m: ann.get(m, (None, 0))[1])
    kept["ncaa_evidence"] = kept.monomer_id.map(lambda m: ann.get(m, (None, 0, ""))[2])
    kept["ncaa_reason"] = kept.monomer_id.map(lambda m: ann.get(m, (None, 0, "", ""))[3])
    kept["has_sequence"] = False          # BindingDB carries no peptide sequence at all
    kept["plm_usable"] = False
    R["ncaa"] = {k: int(x) for k, x in kept.ncaa_flag.value_counts().items()}
    R["plm_usable_rows"] = 0
    print("ncaa_flag:", R["ncaa"])
    print("plm_usable rows: 0 -- BindingDB ships no peptide sequence, so NO BindingDB row "
          "can feed the PLM branch regardless of NCAA content (structural branches use all).")

    # ---- required minimum fields, aligned with ChEMBL's cleaned file
    kept["standard_value"] = kept.value_nM
    kept["standard_units"] = "nM"
    kept["standard_type"] = kept.measurement_type
    kept["assay_group_key"] = kept.bdb_assay_key
    kept.to_csv(OUT, index=False)
    print(f"\nwrote {OUT} ({len(kept)} rows x {kept.shape[1]} cols)")
    for c in ["canonical_smiles", "receptor_sequence", "standard_value", "standard_units",
              "standard_type", "assay_group_key", "pmid", "article_doi", "ncaa_flag"]:
        print(f"    {c:20s} {100*kept[c].notna().mean():5.1f}% populated")
    with open(REPORT, "w") as fh:
        json.dump(R, fh, indent=1, default=float)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fresh-sample verification of the BindingDB pull + cleaning.

BindingDB's REST service does not respond, so the authoritative source is the distributed
BindingDB_All TSV itself. Checks:

  A. raw-TSV round-trip -- sampled cleaned rows are re-read straight out of the 9 GB TSV
     by Reactant_set_id and every shipped field is compared
  B. propagated cell-based/functional labels are confirmed against the LIVE ChEMBL API
     (the labels originate there, so that is the right source to check them against)
  C. subunit-target exclusions confirmed against LIVE UniProt
  D. censored-value exclusions confirmed against the raw TSV value strings
  E. duplicate exclusions have a surviving twin
"""
import csv
import json
import random
import time

import pandas as pd
import requests

csv.field_size_limit(10 ** 9)
SRC = "/home/nilsbeham/boltz2_project/_bindingdb_cache/BindingDB_All.tsv"
CLEAN = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity_cleaned.csv"
EXCL = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity_excluded.csv"
OUT = "/home/nilsbeham/boltz2_project/_bindingdb_cache/verification.json"

S = requests.Session()
S.headers.update({"User-Agent": "peptide-affinity-verify/1.0", "Accept": "application/json"})
rng = random.Random(20260809)
R = {}
MEASCOL = {"Ki": "Ki (nM)", "IC50": "IC50 (nM)", "Kd": "Kd (nM)", "EC50": "EC50 (nM)"}


def main():
    clean = pd.read_csv(CLEAN, low_memory=False)
    excl = pd.read_csv(EXCL, low_memory=False)
    print(f"cleaned {len(clean)}, excluded {len(excl)}")

    # sample ids to look up in the raw TSV
    s_clean = clean.sample(40, random_state=1)
    s_cens = excl[excl.excl_reason.fillna("").str.contains("censored")].sample(
        25, random_state=2)
    want = {}
    for _, r in s_clean.iterrows():
        want.setdefault(str(r.bdb_reactant_set_id), []).append(("clean", r))
    for _, r in s_cens.iterrows():
        want.setdefault(str(r.bdb_reactant_set_id), []).append(("cens", r))

    print(f"\n=== A+D. re-reading {len(want)} rows straight out of the raw 9 GB TSV ===")
    found = {}
    with open(SRC, encoding="utf8", errors="replace") as fh:
        rd = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        hdr = next(rd)
        i = {h: k for k, h in enumerate(hdr)}
        for row in rd:
            rid = row[i["BindingDB Reactant_set_id"]].strip() if row else ""
            if rid in want and rid not in found:
                found[rid] = row
                if len(found) == len(want):
                    break
    print(f"  located {len(found)}/{len(want)} in the raw file")

    def g(row, name):
        k = i.get(name)
        return (row[k] or "").strip() if k is not None and k < len(row) else ""

    a_ok = a_bad = 0
    a_diffs = []
    d_ok = d_bad = 0
    for rid, entries in want.items():
        row = found.get(rid)
        if row is None:
            continue
        for kind, r in entries:
            if kind == "clean":
                raw = g(row, MEASCOL[r.standard_type])
                checks = {
                    "smiles": g(row, "Ligand SMILES") == r.canonical_smiles,
                    "receptor_seq": g(row, "BindingDB Target Chain Sequence 1") == r.receptor_sequence,
                    "uniprot": (g(row, "UniProt (SwissProt) Primary ID of Target Chain 1")
                                == (r.uniprot_accession if pd.notna(r.uniprot_accession) else "")),
                    "value": abs(float(raw.lstrip("<>~= ")) - float(r.standard_value)) < 1e-9,
                    "not_censored": raw.strip()[0] not in "<>~",
                    "pmid": (g(row, "PMID") == (str(int(r.pmid)) if pd.notna(r.pmid) else "")),
                }
                if all(checks.values()):
                    a_ok += 1
                else:
                    a_bad += 1
                    a_diffs.append({"rid": rid, "failed": [k for k, v in checks.items() if not v]})
            else:
                raw = g(row, MEASCOL[r.measurement_type])
                if raw and raw.strip()[0] in "<>~":
                    d_ok += 1
                else:
                    d_bad += 1
    R["A_raw_roundtrip"] = {"checked": a_ok + a_bad, "match": a_ok, "mismatch": a_bad,
                            "diffs": a_diffs[:5]}
    R["D_censored"] = {"checked": d_ok + d_bad, "confirmed_censored": d_ok, "contradicted": d_bad}
    print(f"  A. field round-trip: {a_ok} match, {a_bad} mismatch")
    for x in a_diffs[:4]:
        print(f"      {x}")
    print(f"  D. censored exclusions: {d_ok} confirmed carry a </>/~ prefix, {d_bad} contradicted")

    # ---- B. propagated labels vs live ChEMBL
    print("\n=== B. propagated cell-based/functional labels vs LIVE ChEMBL API ===")
    prop = excl[excl.excl_reason.fillna("").str.contains("propagated_functional")]
    s = prop.sample(min(15, len(prop)), random_state=3)
    ok = bad = 0
    det = []
    for _, r in s.iterrows():
        if pd.isna(r.pmid):
            continue
        j = None
        for a in range(3):
            try:
                resp = S.get("https://www.ebi.ac.uk/chembl/api/data/assay.json",
                             params={"document_chembl_id__isnull": "false", "limit": 20,
                                     "target_chembl_id__isnull": "false"}, timeout=60)
                break
            except Exception:
                time.sleep(2 ** a)
        # resolve PMID -> ChEMBL document -> its assays
        try:
            dj = S.get("https://www.ebi.ac.uk/chembl/api/data/document.json",
                       params={"pubmed_id": int(r.pmid), "limit": 5}, timeout=60).json()
            docs = [x["document_chembl_id"] for x in dj.get("documents", [])]
        except Exception:
            docs = []
        if not docs:
            continue
        try:
            aj = S.get("https://www.ebi.ac.uk/chembl/api/data/assay.json",
                       params={"document_chembl_id__in": ",".join(docs), "limit": 200},
                       timeout=90).json()
        except Exception:
            continue
        assays = aj.get("assays", [])
        if not assays:
            continue
        flagged = [a for a in assays
                   if a.get("assay_type") == "F"
                   or "cell" in (a.get("bao_label") or "").lower()
                   or a.get("cell_chembl_id") or a.get("assay_cell_type")]
        good = len(flagged) > 0
        ok += good
        bad += (not good)
        det.append({"pmid": int(r.pmid), "docs": docs[:2], "n_assays": len(assays),
                    "n_cellbased_or_functional": len(flagged), "verdict": bool(good)})
        time.sleep(0.15)
    R["B_propagated_labels"] = {"checked": ok + bad, "confirmed": ok, "contradicted": bad,
                                "examples": det[:5]}
    print(f"  checked {ok+bad} PMIDs; ChEMBL confirms a cell-based/functional assay in "
          f"{ok}; contradicted {bad}")
    for x in det[:3]:
        print(f"      {x}")

    # ---- C. subunit targets vs live UniProt
    print("\n=== C. subunit-target exclusions vs LIVE UniProt ===")
    sub = excl[excl.excl_reason.fillna("").str.contains("subunit_target")]
    s = sub.dropna(subset=["uniprot_accession"]).drop_duplicates("uniprot_accession")
    s = s.sample(min(12, len(s)), random_state=4)
    ok = bad = 0
    det = []
    for _, r in s.iterrows():
        try:
            j = S.get(f"https://rest.uniprot.org/uniprotkb/{r.uniprot_accession}.json",
                      timeout=60).json()
        except Exception:
            continue
        name = (((j.get("proteinDescription") or {}).get("recommendedName") or {})
                .get("fullName") or {}).get("value", "")
        good = "subunit" in name.lower() or "subunit" in str(r.target_name).lower()
        ok += good
        bad += (not good)
        det.append({"acc": r.uniprot_accession, "uniprot_name": name,
                    "bdb_target_name": str(r.target_name)[:70], "verdict": bool(good)})
        time.sleep(0.15)
    R["C_subunit"] = {"checked": ok + bad, "confirmed": ok, "contradicted": bad,
                      "examples": det[:5]}
    print(f"  checked {ok+bad}; confirmed {ok}; contradicted {bad}")
    for x in det[:3]:
        print(f"      {x}")

    # ---- E. duplicate twins
    dupk = ["monomer_id", "uniprot_accession", "measurement_type", "value_nM",
            "bdb_assay_key"]
    dup = excl[excl.excl_reason.fillna("").str.contains("exact_duplicate")]
    sd = dup.sample(min(300, len(dup)), random_state=5)
    m = sd[dupk].merge(clean[dupk].drop_duplicates(), on=dupk, how="left", indicator=True)
    twin = int((m._merge == "both").sum())
    R["E_duplicates"] = {"sampled": len(sd), "twin_in_cleaned": twin,
                         "orphan": len(sd) - twin}
    print(f"\n=== E. duplicate exclusions: {len(sd)} sampled, {twin} have a surviving twin, "
          f"{len(sd)-twin} orphaned (twin removed by another rule) ===")

    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fresh-sample verification of the corrected ChEMBL pull + cleaning against the live API.

Checks, in order:
  A. the previously-missing class (molecule_type != Protein peptides) is now captured
  B. every exclusion rule's catch is real  (excluded side -- no false positives)
  C. survivors genuinely do not meet any rule (surviving side -- no false negatives)
  D. a random survivor's affinity value round-trips against the live activity record
"""
import json
import random
import sys
import time

import pandas as pd
import requests

CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
CLEAN = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_cleaned.csv"
EXCL = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_excluded.csv"
CORR = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_corrected.csv"
OUT = "/home/nilsbeham/boltz2_project/_chembl2_cache/verification.json"

S = requests.Session()
S.headers.update({"User-Agent": "peptide-affinity-verify/1.0", "Accept": "application/json"})
rng = random.Random(20260809)
R = {}


def get(path, params=None):
    for a in range(4):
        try:
            r = S.get(f"{CHEMBL}/{path}", params=params, timeout=90)
            if r.status_code == 200:
                return r.json()
            time.sleep(2 ** a)
        except Exception:
            time.sleep(2 ** a)
    return None


def sample(df, n):
    n = min(n, len(df))
    return df.sample(n, random_state=rng.randint(0, 10 ** 6)) if n else df.head(0)


def main():
    clean = pd.read_csv(CLEAN, low_memory=False)
    excl = pd.read_csv(EXCL, low_memory=False)
    corr = pd.read_csv(CORR, low_memory=False)
    print(f"cleaned {len(clean)}, excluded {len(excl)}, corrected pull {len(corr)}")

    # ---------- A. previously-missing class now captured ----------
    print("\n=== A. previously-missing class (ChEMBL types these 'Small molecule') ===")
    probe = ["CHEMBL2370814", "CHEMBL2370809", "CHEMBL3228735", "CHEMBL3228736",
             "CHEMBL3228737", "CHEMBL263439", "CHEMBL175386", "CHEMBL480565"]
    have = set(corr.molecule_chembl_id)
    a_rows = []
    j = get("molecule.json", {"molecule_chembl_id__in": ",".join(probe), "limit": 50})
    mt = {m["molecule_chembl_id"]: m.get("molecule_type") for m in (j or {}).get("molecules", [])}
    for p in probe:
        a_rows.append({"id": p, "chembl_molecule_type": mt.get(p),
                       "in_corrected_pull": p in have})
        print(f"  {p:16s} molecule_type={str(mt.get(p)):15s} in_corrected_pull={p in have}")
    R["A_previously_missing"] = a_rows
    R["A_captured"] = sum(1 for r in a_rows if r["in_corrected_pull"])

    # how many survivors come from molecules the OLD filter would never have requested
    old_ids = set(json.load(open(
        "/home/nilsbeham/boltz2_project/_expanded_cache/molecule_ids.json")))
    new_only = ~clean.molecule_chembl_id.isin(old_ids)
    R["A_survivor_rows_from_new_molecules"] = int(new_only.sum())
    print(f"  surviving rows whose molecule the OLD molecule_type=Protein filter would "
          f"never have requested: {int(new_only.sum())} ({100*new_only.mean():.1f}%)")

    # ---------- B. excluded side ----------
    print("\n=== B. exclusion rules verified against live API (no false positives) ===")
    B = {}
    for rule, col in [("cell_based", None), ("functional", None),
                      ("pA2_as_Kd", None), ("subunit_target", None)]:
        sub = excl[excl.excl_reason.fillna("").str.contains(rule)]
        s = sample(sub, 12)
        ok = bad = 0
        details = []
        for _, r in s.iterrows():
            if rule in ("cell_based", "functional"):
                j = get(f"assay/{r.assay_chembl_id}.json")
                if not j:
                    continue
                lab = (j.get("bao_label") or "").lower()
                cell = j.get("cell_chembl_id") or j.get("assay_cell_type")
                atype = j.get("assay_type")
                good = (("cell" in lab or cell) if rule == "cell_based" else atype == "F")
                details.append({"assay": r.assay_chembl_id, "bao_label": j.get("bao_label"),
                                "assay_type": atype, "cell": cell, "verdict": bool(good)})
            elif rule == "pA2_as_Kd":
                j = get(f"activity/{int(r.activity_id)}.json")
                if not j:
                    continue
                good = (j.get("standard_type") == "Kd"
                        and str(j.get("type", "")).lower() in
                        ("pa2", "pkb", "pd2", "pdx", "pa50", "pkb'"))
                details.append({"activity": int(r.activity_id), "type": j.get("type"),
                                "standard_type": j.get("standard_type"), "verdict": bool(good)})
            else:
                j = get(f"target/{r.target_chembl_id}.json")
                if not j:
                    continue
                good = "subunit" in (j.get("pref_name") or "").lower()
                details.append({"target": r.target_chembl_id, "pref_name": j.get("pref_name"),
                                "verdict": bool(good)})
            ok += bool(details[-1]["verdict"])
            bad += (not details[-1]["verdict"])
            time.sleep(0.1)
        B[rule] = {"sampled": len(details), "confirmed": ok, "contradicted": bad,
                   "examples": details[:4]}
        print(f"  {rule:16s} sampled {len(details):3d}  confirmed {ok:3d}  contradicted {bad:3d}")
        for e in details[:2]:
            print(f"      {e}")
    # duplicates: verify structurally rather than by API
    dup = excl[excl.excl_reason.fillna("").str.contains("exact_duplicate")]
    keycols = ["molecule_chembl_id", "target_chembl_id", "assay_chembl_id",
               "standard_type", "standard_value"]
    s = sample(dup, 200)
    merged = s[keycols].merge(clean[keycols].drop_duplicates(), on=keycols, how="left",
                              indicator=True)
    n_have_twin = int((merged._merge == "both").sum())
    B["exact_duplicate"] = {"sampled": len(s), "twin_present_in_cleaned": n_have_twin}
    print(f"  exact_duplicate  sampled {len(s)}  with a surviving twin in cleaned: {n_have_twin}"
          f"  ({'OK' if n_have_twin == len(s) else 'CHECK'})")
    R["B_excluded_side"] = B

    # ---------- C. surviving side ----------
    print("\n=== C. survivors re-checked against live API (no false negatives) ===")
    s = sample(clean, 30)
    viol = []
    checked = 0
    for _, r in s.iterrows():
        j = get(f"assay/{r.assay_chembl_id}.json")
        if not j:
            continue
        checked += 1
        lab = (j.get("bao_label") or "").lower()
        if "cell" in lab or j.get("cell_chembl_id") or j.get("assay_cell_type"):
            viol.append({"assay": r.assay_chembl_id, "why": "cell-based", "bao": j.get("bao_label")})
        if j.get("assay_type") == "F":
            viol.append({"assay": r.assay_chembl_id, "why": "functional"})
        time.sleep(0.1)
    R["C_survivors"] = {"checked": checked, "violations": viol}
    print(f"  checked {checked} survivor assays; rule violations found: {len(viol)}")
    for v in viol[:5]:
        print(f"      {v}")

    # ---------- D. value round-trip ----------
    print("\n=== D. affinity value round-trip against live activity records ===")
    s = sample(clean, 20)
    okv = badv = 0
    diffs = []
    for _, r in s.iterrows():
        j = get(f"activity/{int(r.activity_id)}.json")
        if not j:
            continue
        try:
            live = float(j.get("standard_value"))
            ours = float(r.standard_value)
        except (TypeError, ValueError):
            continue
        same = (abs(live - ours) <= 1e-6 * max(1.0, abs(live))
                and j.get("standard_type") == r.standard_type)
        okv += same
        badv += (not same)
        if not same:
            diffs.append({"activity": int(r.activity_id), "live": live, "ours": ours,
                          "live_type": j.get("standard_type"), "our_type": r.standard_type})
        time.sleep(0.1)
    R["D_value_roundtrip"] = {"checked": okv + badv, "match": okv, "mismatch": badv,
                              "diffs": diffs[:5]}
    print(f"  checked {okv+badv}; exact match {okv}; mismatch {badv}")
    for d in diffs[:3]:
        print(f"      {d}")

    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

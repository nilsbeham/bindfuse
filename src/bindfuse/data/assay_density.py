#!/usr/bin/env python3
"""Per-assay / per-series density analysis for the expanded ChEMBL peptide pull.

Answers: is there enough same-assay density for a Boltz-2-style within-assay
pairwise-ranking loss (batch size 5, Boltz-2 kept assays with >=10 points)?

Compares density BEFORE vs AFTER dropping the pdb_id requirement.
"""
import sys
import json
import numpy as np
import pandas as pd

CSV = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_expanded.csv"
SPREAD_GATE = 0.5     # log10 units, project's existing series gate
OUT = {}


def load():
    df = pd.read_csv(CSV, low_memory=False)
    print(f"raw rows (accession-exploded): {len(df)}")
    return df


def to_activity_level(df):
    """Collapse the accession explosion so density is counted per measurement, not per
    (measurement x target component)."""
    d = df.sort_values("uniprot_accession", na_position="last") \
          .drop_duplicates("activity_id", keep="first").copy()
    print(f"activity-level rows (deduped on activity_id): {len(d)}")
    return d


def add_paff(d):
    """pAff = 9 - log10(value in nM). Drop non-nM units and non-physical values."""
    n0 = len(d)
    v = pd.to_numeric(d["standard_value"], errors="coerce")
    unit_ok = d["standard_units"].astype(str).str.strip() == "nM"
    d = d[unit_ok].copy()
    v = pd.to_numeric(d["standard_value"], errors="coerce")
    d = d[v.notna() & (v > 0)].copy()
    v = pd.to_numeric(d["standard_value"], errors="coerce")
    d["pAff"] = 9.0 - np.log10(v)
    sane = d["pAff"].between(0.0, 15.0)
    print(f"  unit/value cleaning: {n0} -> {len(d)} (nM & >0), "
          f"dropped {int((~sane).sum())} non-physical pAff outside [0,15]")
    d = d[sane].copy()
    return d


def size_table(sizes, label, total_rows):
    bins = [(1, 1), (2, 2), (3, 4), (5, 9), (10, 19), (20, 49), (50, 10**9)]
    names = ["1", "2", "3-4", "5-9", "10-19", "20-49", "50+"]
    lines = [f"  {label}: {len(sizes)} groups, {int(sizes.sum())} rows"]
    for (lo, hi), nm in zip(bins, names):
        m = sizes[(sizes >= lo) & (sizes <= hi)]
        rows = int(m.sum())
        lines.append(f"    size {nm:>6}: {len(m):6d} groups ({100*len(m)/max(len(sizes),1):5.1f}%)"
                     f"  {rows:7d} rows ({100*rows/max(total_rows,1):5.1f}%)")
    return "\n".join(lines)


def group_stats(d, keys, label, spread_gate=SPREAD_GATE):
    g = d.groupby(keys, dropna=True)["pAff"]
    sizes = g.size()
    spread = g.max() - g.min()
    total_rows = int(sizes.sum())
    res = {
        "label": label, "n_groups": int(len(sizes)), "n_rows": total_rows,
        "median_size": float(sizes.median()), "mean_size": float(sizes.mean()),
    }
    for k in (2, 5, 10, 20):
        m = sizes >= k
        res[f"groups_ge{k}"] = int(m.sum())
        res[f"rows_ge{k}"] = int(sizes[m].sum())
        res[f"pct_rows_ge{k}"] = 100.0 * sizes[m].sum() / max(total_rows, 1)
    res["groups_le2"] = int((sizes <= 2).sum())
    res["rows_le2"] = int(sizes[sizes <= 2].sum())
    res["pct_rows_le2"] = 100.0 * res["rows_le2"] / max(total_rows, 1)

    # spread gate (project's existing >=0.5 log methodology)
    passing = (sizes >= 2) & (spread >= spread_gate)
    res["groups_spread_pass"] = int(passing.sum())
    res["rows_spread_pass"] = int(sizes[passing].sum())
    p5 = (sizes >= 5) & (spread >= spread_gate)
    res["groups_ge5_spread"] = int(p5.sum())
    res["rows_ge5_spread"] = int(sizes[p5].sum())
    p10 = (sizes >= 10) & (spread >= spread_gate)
    res["groups_ge10_spread"] = int(p10.sum())
    res["rows_ge10_spread"] = int(sizes[p10].sum())

    # pair counts -- what a pairwise loss actually consumes
    res["total_pairs"] = int((sizes * (sizes - 1) // 2).sum())
    res["pairs_in_ge5"] = int((sizes[sizes >= 5] * (sizes[sizes >= 5] - 1) // 2).sum())

    # informative pairs: |delta pAff| >= gate, counted exactly on groups up to 400 members
    inf_pairs = 0
    all_pairs = 0
    for _, vals in d.groupby(keys, dropna=True)["pAff"]:
        a = vals.to_numpy()
        n = len(a)
        if n < 2 or n > 400:
            if n > 400:      # approximate huge groups by sampling
                a = np.random.default_rng(0).choice(a, 400, replace=False)
                n = 400
            else:
                continue
        diff = np.abs(a[:, None] - a[None, :])
        iu = np.triu_indices(n, 1)
        dd = diff[iu]
        all_pairs += dd.size
        inf_pairs += int((dd >= spread_gate).sum())
    res["pairs_counted"] = int(all_pairs)
    res["informative_pairs"] = int(inf_pairs)
    res["pct_informative_pairs"] = 100.0 * inf_pairs / max(all_pairs, 1)

    print("\n" + size_table(sizes, label, total_rows))
    print(f"    >=5 members : {res['groups_ge5']:6d} groups, {res['rows_ge5']:7d} rows "
          f"({res['pct_rows_ge5']:.1f}% of rows)")
    print(f"    >=10 members: {res['groups_ge10']:6d} groups, {res['rows_ge10']:7d} rows "
          f"({res['pct_rows_ge10']:.1f}% of rows)  <- Boltz-2 threshold")
    print(f"    <=2 members : {res['groups_le2']:6d} groups, {res['rows_le2']:7d} rows "
          f"({res['pct_rows_le2']:.1f}% of rows)  <- useless for pairwise")
    print(f"    spread>={spread_gate} & n>=2 : {res['groups_spread_pass']} groups, "
          f"{res['rows_spread_pass']} rows")
    print(f"    spread>={spread_gate} & n>=5 : {res['groups_ge5_spread']} groups, "
          f"{res['rows_ge5_spread']} rows")
    print(f"    spread>={spread_gate} & n>=10: {res['groups_ge10_spread']} groups, "
          f"{res['rows_ge10_spread']} rows")
    print(f"    pairs: {res['total_pairs']} total, {res['pairs_in_ge5']} inside n>=5 groups; "
          f"{res['pct_informative_pairs']:.1f}% of counted pairs differ by >={spread_gate} log")
    return res


def arm(d, label):
    print("\n" + "=" * 78)
    print(f"### {label}   ({len(d)} activity-level rows)")
    print("=" * 78)
    out = {"n_rows": len(d),
           "n_molecules": int(d.molecule_chembl_id.nunique()),
           "n_targets": int(d.target_chembl_id.nunique()),
           "n_assays": int(d.assay_chembl_id.nunique()),
           "n_documents": int(d.document_chembl_id.nunique())}
    print(f"  molecules {out['n_molecules']}, targets {out['n_targets']}, "
          f"assays {out['n_assays']}, documents {out['n_documents']}")
    out["assay"] = group_stats(d, ["assay_chembl_id"], "by assay_chembl_id")
    out["assay_type"] = group_stats(d, ["assay_chembl_id", "standard_type"],
                                    "by assay_chembl_id x standard_type")
    out["series"] = group_stats(d, ["document_chembl_id", "target_chembl_id", "standard_type"],
                                "by series (document x target x standard_type)")
    return out


def main():
    df = load()
    d = to_activity_level(df)
    d = add_paff(d)

    usable = d["canonical_smiles"].notna() & d["receptor_sequence"].notna()
    print(f"\nrows with SMILES + receptor sequence (Pose A usable): {int(usable.sum())}")
    print(f"rows with a resolvable pdb_id: {int(d['pdb_id'].notna().sum())}")

    res = {}
    res["ALL"] = arm(d, "ARM 0 - all cleaned activity rows (no usability gate)")
    res["AFTER"] = arm(d[usable], "ARM A (AFTER) - usable rows, pdb_id NOT required")
    res["BEFORE"] = arm(d[usable & d["pdb_id"].notna()],
                        "ARM B (BEFORE) - usable rows AND resolvable pdb_id (original gate)")

    print("\n" + "=" * 78)
    print("### BEFORE -> AFTER delta (usable set)")
    print("=" * 78)
    b, a = res["BEFORE"], res["AFTER"]
    for k in ("n_rows", "n_assays", "n_molecules", "n_targets"):
        print(f"  {k:12s} {b[k]:8d} -> {a[k]:8d}   (+{a[k]-b[k]}, "
              f"{100*(a[k]-b[k])/max(b[k],1):+.1f}%)")
    for grp in ("assay", "series"):
        gb, ga = b[grp], a[grp]
        print(f"  [{grp}] groups>=10: {gb['groups_ge10']} -> {ga['groups_ge10']}   "
              f"rows in them: {gb['rows_ge10']} -> {ga['rows_ge10']}   "
              f"%rows>=10: {gb['pct_rows_ge10']:.1f}% -> {ga['pct_rows_ge10']:.1f}%")
        print(f"  [{grp}] singletons %rows<=2: {gb['pct_rows_le2']:.1f}% -> "
              f"{ga['pct_rows_le2']:.1f}%")

    with open("/home/nilsbeham/boltz2_project/_expanded_cache/density_stats.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("\nwrote density_stats.json")


if __name__ == "__main__":
    main()

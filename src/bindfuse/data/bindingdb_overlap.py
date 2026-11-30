#!/usr/bin/env python3
"""Overlap of the BindingDB peptide pull against the ChEMBL expanded pull, plus
per-(assay, type) density on BindingDB alone and on the combined set.

Overlap is measured three independent ways:
  1. provenance   -- BindingDB's own Curation/DataSource == "ChEMBL"
  2. ChEMBL id    -- BindingDB's "ChEMBL ID of Ligand" vs our molecule_chembl_id
  3. structural   -- InChIKey x UniProt accession x measurement type (the databases share
                     no primary key, so this is the real test)
"""
import json
import numpy as np
import pandas as pd

CHEMBL = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_expanded.csv"
BDB = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity.csv"
OUT = "/home/nilsbeham/boltz2_project/_bindingdb_cache/overlap_density.json"
SPREAD = 0.5
R = {}


def paff(v):
    v = pd.to_numeric(v, errors="coerce")
    out = pd.Series(np.nan, index=v.index, dtype=float)
    ok = v.notna() & (v > 0)
    out[ok] = 9.0 - np.log10(v[ok])
    return out


def load_chembl():
    d = pd.read_csv(CHEMBL, low_memory=False)
    d = d.sort_values("uniprot_accession", na_position="last").drop_duplicates("activity_id")
    d = d[d.standard_units.astype(str).str.strip() == "nM"]
    d["pAff"] = paff(d.standard_value)
    d = d[d.pAff.between(0, 15)]
    d = d[d.canonical_smiles.notna() & d.receptor_sequence.notna()]
    d = d.rename(columns={"standard_inchi_key": "inchi_key",
                          "standard_type": "measurement_type"})
    d["source"] = "chembl"
    d["group_key"] = "CHEMBL:" + d.assay_chembl_id.astype(str) + "|" + d.measurement_type
    d["doc_key"] = ("CHEMBLDOC:" + d.document_chembl_id.astype(str) + "|"
                    + d.uniprot_accession.astype(str) + "|" + d.measurement_type)
    return d


def load_bdb(exact_only=True):
    d = pd.read_csv(BDB, low_memory=False)
    if exact_only:
        d = d[d.relation == "="]
    d["pAff"] = paff(d.value_nM)
    d = d[d.pAff.between(0, 15)]
    d = d[d.canonical_smiles.notna() & d.receptor_sequence.notna()]
    d["source"] = "bindingdb"
    d["group_key"] = "BDB:" + d.bdb_assay_key.astype(str)
    d["doc_key"] = d["group_key"]
    return d


# ---------------------------------------------------------------- density
def density(d, keycol, label):
    """Collapse replicate compound measurements inside a group, then size distribution."""
    c = d.groupby([keycol, "compound_key"], as_index=False)["pAff"].median()
    g = c.groupby(keycol)["pAff"]
    sz = g.size()
    sp = g.max() - g.min()
    tot = int(sz.sum())
    res = {"label": label, "n_points": tot, "n_groups": int(len(sz)),
           "median_size": float(sz.median())}
    for k in (2, 5, 10, 20):
        m = sz >= k
        res[f"groups_ge{k}"] = int(m.sum())
        res[f"points_ge{k}"] = int(sz[m].sum())
        res[f"pct_ge{k}"] = round(100 * sz[m].sum() / max(tot, 1), 1)
    res["singleton_groups"] = int((sz == 1).sum())
    res["pct_singleton"] = round(100 * (sz == 1).sum() / max(tot, 1), 1)
    res["groups_ge5_spread"] = int(((sz >= 5) & (sp >= SPREAD)).sum())
    res["points_ge5_spread"] = int(sz[(sz >= 5) & (sp >= SPREAD)].sum())
    res["groups_ge10_spread"] = int(((sz >= 10) & (sp >= SPREAD)).sum())
    res["total_pairs"] = int((sz * (sz - 1) // 2).sum())
    print(f"\n  {label}: {tot} points in {len(sz)} groups (median {sz.median():.0f})")
    print(f"    >=2 : {res['groups_ge2']:6d} groups  {res['points_ge2']:7d} pts ({res['pct_ge2']}%)")
    print(f"    >=5 : {res['groups_ge5']:6d} groups  {res['points_ge5']:7d} pts ({res['pct_ge5']}%)")
    print(f"    >=10: {res['groups_ge10']:6d} groups  {res['points_ge10']:7d} pts ({res['pct_ge10']}%)")
    print(f"    singletons: {res['singleton_groups']} ({res['pct_singleton']}% of pts)")
    print(f"    pairs: {res['total_pairs']}")
    return res


def main():
    ch = load_chembl()
    bd = load_bdb()
    bd_all = load_bdb(exact_only=False)
    print(f"ChEMBL usable+cleaned rows: {len(ch)}")
    print(f"BindingDB rows: {len(bd_all)} all-relations, {len(bd)} exact '=' only")

    for d in (ch, bd):
        d["compound_key"] = d.inchi_key.astype(str)
        d["match_key"] = (d.inchi_key.astype(str) + "|" + d.uniprot_accession.astype(str)
                          + "|" + d.measurement_type.astype(str))
        d["conn_key"] = (d.inchi_key.astype(str).str.slice(0, 14) + "|"
                         + d.uniprot_accession.astype(str) + "|"
                         + d.measurement_type.astype(str))

    # ---- 1. provenance
    prov = bd.datasource.value_counts()
    R["provenance"] = {k: int(v) for k, v in prov.items()}
    n_bd = len(bd)
    print("\n=== 1. provenance (BindingDB's own DataSource tag) ===")
    for k, v in prov.head(8).items():
        print(f"  {v:7d} ({100*v/n_bd:5.1f}%)  {k}")

    # ---- 2. ChEMBL ligand id cross-reference
    ch_mols = set(ch.molecule_chembl_id.dropna())
    bd_has_id = bd.chembl_id_of_ligand.notna()
    bd_id_in_ch = bd.chembl_id_of_ligand.isin(ch_mols)
    print("\n=== 2. ChEMBL ligand-id cross-reference ===")
    print(f"  BindingDB rows carrying a ChEMBL ligand id: {int(bd_has_id.sum())} "
          f"({100*bd_has_id.mean():.1f}%)")
    print(f"  ...of which the ligand is in our ChEMBL pull: {int(bd_id_in_ch.sum())} "
          f"({100*bd_id_in_ch.mean():.1f}% of all BindingDB rows)")
    R["chembl_id_xref"] = {"rows_with_id": int(bd_has_id.sum()),
                           "rows_ligand_in_chembl_pull": int(bd_id_in_ch.sum())}

    # ---- 3. structural match
    ch_keys = set(ch.match_key)
    ch_conn = set(ch.conn_key)
    m_exact = bd.match_key.isin(ch_keys)
    m_conn = bd.conn_key.isin(ch_conn)
    print("\n=== 3. structural match (InChIKey x UniProt x type) ===")
    print(f"  BindingDB rows matching a ChEMBL row exactly:      {int(m_exact.sum())} "
          f"({100*m_exact.mean():.1f}%)")
    print(f"  ...by connectivity block only (ignores stereo/salt): {int(m_conn.sum())} "
          f"({100*m_conn.mean():.1f}%)")
    net_new = bd[~m_conn]
    print(f"  NET-NEW BindingDB rows (no ChEMBL counterpart):    {len(net_new)} "
          f"({100*len(net_new)/n_bd:.1f}%)")
    print(f"  net-new unique ligands: {net_new.monomer_id.nunique()}, "
          f"targets: {net_new.uniprot_accession.nunique()}")
    print("  net-new by datasource:")
    for k, v in net_new.datasource.value_counts().head(6).items():
        print(f"      {v:7d}  {k}")
    R["structural"] = {"exact_match_rows": int(m_exact.sum()),
                       "conn_match_rows": int(m_conn.sum()),
                       "net_new_rows": int(len(net_new)),
                       "net_new_ligands": int(net_new.monomer_id.nunique()),
                       "net_new_targets": int(net_new.uniprot_accession.nunique()),
                       "net_new_by_source": {k: int(v) for k, v in
                                             net_new.datasource.value_counts().items()}}

    # ---- value agreement on matched pairs
    # NOTE: matched on conn_key, not match_key. BindingDB computes InChIKeys WITHOUT
    # stereochemistry (every key carries the -UHFFFAOYSA- null-stereo block), so a full
    # InChIKey never matches ChEMBL's. Connectivity-block matching is the only valid
    # cross-database test; its cost is that stereoisomers merge (quantified in the doc).
    print("\n=== value agreement on structurally matched entries (connectivity block) ===")
    cha = ch.groupby("conn_key")["pAff"].median()
    bda = bd.groupby("conn_key")["pAff"].median()
    common = cha.index.intersection(bda.index)
    if len(common):
        diff = (bda.loc[common] - cha.loc[common])
        ad = diff.abs()
        R["agreement"] = {
            "n_matched_pairs": int(len(common)),
            "median_abs_diff": round(float(ad.median()), 3),
            "mean_abs_diff": round(float(ad.mean()), 3),
            "within_0.3_log": round(100 * float((ad <= 0.3).mean()), 1),
            "within_0.5_log": round(100 * float((ad <= 0.5).mean()), 1),
            "within_1.0_log": round(100 * float((ad <= 1.0).mean()), 1),
            "over_1.0_log": int((ad > 1.0).sum()),
            "over_2.0_log": int((ad > 2.0).sum()),
            "median_signed_diff": round(float(diff.median()), 3),
            "pearson_r": round(float(np.corrcoef(bda.loc[common], cha.loc[common])[0, 1]), 4),
        }
        for k, v in R["agreement"].items():
            print(f"  {k:20s} {v}")

    # ---- density
    print("\n=== DENSITY ===")
    R["density"] = {}
    R["density"]["chembl_assay"] = density(ch, "group_key", "ChEMBL alone (native assay id x type)")
    R["density"]["chembl_doc"] = density(ch, "doc_key", "ChEMBL alone (doc x target x type)")
    R["density"]["bdb"] = density(bd, "group_key", "BindingDB alone (pub x target x type)")

    comb = pd.concat([
        ch[["doc_key", "compound_key", "pAff", "source", "uniprot_accession"]],
        net_new[["doc_key", "compound_key", "pAff", "source", "uniprot_accession"]],
    ], ignore_index=True)
    R["density"]["combined"] = density(comb, "doc_key",
                                       "ChEMBL + net-new BindingDB (doc x target x type)")
    print(f"\n  combined targets: {comb.uniprot_accession.nunique()} "
          f"(ChEMBL alone {ch.uniprot_accession.nunique()}, "
          f"BindingDB net-new adds {net_new.uniprot_accession.nunique()})")
    R["combined_targets"] = int(comb.uniprot_accession.nunique())
    R["chembl_targets"] = int(ch.uniprot_accession.nunique())

    # do the two sources ever land in the SAME group? (they cannot: disjoint key spaces)
    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=float)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pass A over BindingDB_All.tsv: inventory unique ligands + global field coverage.

Streams the 9 GB TSV once. Collects:
  * unique BindingDB MonomerID -> Ligand SMILES (for RDKit peptide classification in pass B)
  * global coverage of the fields this project needs (pH, Temp, PMID, DOI, sequences)
  * distribution of Curation/DataSource (for the ChEMBL-overlap provenance check)
  * how many affinity values are censored (> / <) rather than exact
"""
import csv
import json
import sys
from collections import Counter

csv.field_size_limit(10 ** 9)
SRC = "/home/nilsbeham/boltz2_project/_bindingdb_cache/BindingDB_All.tsv"
OUT_MONO = "/home/nilsbeham/boltz2_project/_bindingdb_cache/unique_ligands.tsv"
OUT_STATS = "/home/nilsbeham/boltz2_project/_bindingdb_cache/passA_stats.json"

MEAS = ["Ki (nM)", "IC50 (nM)", "Kd (nM)", "EC50 (nM)"]


def censor(v):
    v = (v or "").strip()
    if not v:
        return None
    if v[0] in "<>~":
        return "censored"
    return "exact"


def main():
    f = open(SRC, encoding="utf8", errors="replace")
    r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
    hdr = next(r)
    i = {h: k for k, h in enumerate(hdr)}

    def g(row, name):
        k = i.get(name)
        if k is None or k >= len(row):
            return ""
        return (row[k] or "").strip()

    mono = {}
    n = 0
    cov = Counter()
    src = Counter()
    meas_state = {m: Counter() for m in MEAS}
    nmeas_per_row = Counter()
    chains = Counter()

    for row in r:
        n += 1
        mid = g(row, "BindingDB MonomerID")
        smi = g(row, "Ligand SMILES")
        if mid and smi and mid not in mono:
            mono[mid] = (smi, g(row, "Ligand InChI Key"), g(row, "ChEMBL ID of Ligand"))

        if g(row, "pH"):
            cov["pH"] += 1
        if g(row, "Temp (C)"):
            cov["temp"] += 1
        if g(row, "PMID"):
            cov["pmid"] += 1
        if g(row, "Article DOI"):
            cov["article_doi"] += 1
        if g(row, "BindingDB Entry DOI"):
            cov["entry_doi"] += 1
        if g(row, "PubChem AID"):
            cov["pubchem_aid"] += 1
        if g(row, "Patent Number"):
            cov["patent"] += 1
        if g(row, "BindingDB Target Chain Sequence 1"):
            cov["target_seq1"] += 1
        if g(row, "UniProt (SwissProt) Primary ID of Target Chain 1"):
            cov["uniprot_sp1"] += 1
        if g(row, "UniProt (TrEMBL) Primary ID of Target Chain 1"):
            cov["uniprot_tr1"] += 1
        if g(row, "ChEMBL ID of Ligand"):
            cov["chembl_ligand_id"] += 1
        if g(row, "PDB ID(s) for Ligand-Target Complex"):
            cov["pdb_complex"] += 1

        src[g(row, "Curation/DataSource") or "(blank)"] += 1
        chains[g(row, "Number of Protein Chains in Target "
                      "(>1 implies a multichain complex)") or "(blank)"] += 1

        k = 0
        for m in MEAS:
            st = censor(g(row, m))
            if st:
                meas_state[m][st] += 1
                k += 1
        nmeas_per_row[k] += 1

        if n % 500000 == 0:
            print(f"  {n} rows, {len(mono)} unique monomers", flush=True)

    print(f"total rows: {n}; unique monomers: {len(mono)}")

    with open(OUT_MONO, "w", encoding="utf8") as fh:
        fh.write("monomer_id\tsmiles\tinchi_key\tchembl_id\n")
        for mid, (smi, ik, ch) in mono.items():
            fh.write(f"{mid}\t{smi}\t{ik}\t{ch}\n")

    stats = {
        "total_rows": n,
        "unique_monomers": len(mono),
        "coverage": {k: [v, round(100 * v / n, 2)] for k, v in cov.items()},
        "datasource_top": src.most_common(25),
        "measurement_states": {m: dict(c) for m, c in meas_state.items()},
        "measurements_per_row": dict(nmeas_per_row),
        "protein_chains": chains.most_common(10),
    }
    with open(OUT_STATS, "w") as fh:
        json.dump(stats, fh, indent=1)

    print(json.dumps({k: stats[k] for k in
                      ("coverage", "measurement_states", "measurements_per_row")}, indent=1))
    print("\ndatasource:")
    for k, v in stats["datasource_top"][:15]:
        print(f"  {v:9d}  {k[:90]}")
    print("\nprotein chains:", stats["protein_chains"])


if __name__ == "__main__":
    main()

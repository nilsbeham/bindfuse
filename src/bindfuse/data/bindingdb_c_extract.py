#!/usr/bin/env python3
"""Pass C: extract every BindingDB row whose ligand was classified peptide-like, melt the
four measurement columns into ChEMBL-shaped long format, and attach the derived
cyclicity features.

No filter is applied beyond "ligand is peptide-like". Censored values (>, <, ~) are KEPT
with an explicit `relation` column rather than dropped, so downstream analysis can choose;
the ChEMBL-comparable exact-only subset is selected at analysis time.
"""
import csv
import json

csv.field_size_limit(10 ** 9)
CACHE = "/home/nilsbeham/boltz2_project/_bindingdb_cache"
SRC = f"{CACHE}/BindingDB_All.tsv"
CLS = f"{CACHE}/ligand_classification.tsv"
OUT = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity.csv"

MEAS = {"Ki (nM)": "Ki", "IC50 (nM)": "IC50", "Kd (nM)": "Kd", "EC50 (nM)": "EC50"}

OUT_COLS = [
    "bdb_reactant_set_id", "monomer_id", "inchi_key", "canonical_smiles", "ligand_name",
    "chembl_id_of_ligand", "pubchem_cid",
    "measurement_type", "value_raw", "relation", "value_nM", "units",
    "pH", "temp_C",
    "target_name", "target_organism", "n_protein_chains",
    "uniprot_accession", "uniprot_trembl", "receptor_name", "receptor_sequence",
    "target_pdb_ids", "chain2_uniprot", "chain2_sequence",
    "datasource", "article_doi", "entry_doi", "pmid", "pubchem_aid", "patent_number",
    "date_of_publication", "institution", "pdb_complex",
    "mw", "n_backbone", "n_amide", "n_rings", "max_ring", "n_disulfide",
    "backbone_in_macrocycle", "cyclic_class",
    "bdb_assay_key", "assay_key_source",
]


def load_cls():
    keep = {}
    with open(CLS, encoding="utf8") as fh:
        r = csv.DictReader(fh, delimiter="\t")
        for row in r:
            if row["is_peptide"] == "1":
                keep[row["monomer_id"]] = row
    return keep


def split_relation(v):
    v = (v or "").strip()
    if not v:
        return None, None
    rel = "="
    if v[0] in "<>~":
        rel = v[0]
        v = v[1:].strip()
    if v.startswith("="):
        v = v[1:].strip()
    try:
        return rel, float(v)
    except ValueError:
        return rel, None


def main():
    cls = load_cls()
    print(f"{len(cls)} peptide-like ligands", flush=True)

    f = open(SRC, encoding="utf8", errors="replace")
    r = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
    hdr = next(r)
    i = {h: k for k, h in enumerate(hdr)}

    def g(row, name):
        k = i.get(name)
        if k is None or k >= len(row):
            return ""
        return (row[k] or "").strip()

    out = open(OUT, "w", encoding="utf8", newline="")
    w = csv.DictWriter(out, fieldnames=OUT_COLS)
    w.writeheader()

    n_in = n_rows = n_hit = 0
    key_src = {}
    for row in r:
        n_in += 1
        if n_in % 500000 == 0:
            print(f"  {n_in} scanned, {n_rows} emitted", flush=True)
        mid = g(row, "BindingDB MonomerID")
        c = cls.get(mid)
        if c is None:
            continue
        n_hit += 1

        pmid = g(row, "PMID")
        adoi = g(row, "Article DOI")
        edoi = g(row, "BindingDB Entry DOI")
        aid = g(row, "PubChem AID")
        pat = g(row, "Patent Number")
        acc = g(row, "UniProt (SwissProt) Primary ID of Target Chain 1") or \
            g(row, "UniProt (TrEMBL) Primary ID of Target Chain 1")

        # Surrogate assay identifier. BindingDB's own ASSAYID is NOT usable here -- it is
        # only unique within an ENTRYID, and the main TSV carries neither column. The
        # closest analogue to ChEMBL's (assay, standard_type) is
        # (publication x target chain x measurement type), which is exactly the "series"
        # grouping already used on the ChEMBL side, so the two stay comparable.
        if pmid:
            doc, src = f"PMID:{pmid}", "pmid"
        elif adoi:
            doc, src = f"DOI:{adoi}", "article_doi"
        elif pat:
            doc, src = f"PAT:{pat}", "patent"
        elif aid:
            doc, src = f"AID:{aid}", "pubchem_aid"
        elif edoi:
            doc, src = f"BDB:{edoi}", "entry_doi"
        else:
            doc, src = "", "none"
        key_src[src] = key_src.get(src, 0) + 1

        base = {
            "bdb_reactant_set_id": g(row, "BindingDB Reactant_set_id"),
            "monomer_id": mid,
            "inchi_key": g(row, "Ligand InChI Key"),
            "canonical_smiles": g(row, "Ligand SMILES"),
            "ligand_name": g(row, "BindingDB Ligand Name")[:200],
            "chembl_id_of_ligand": g(row, "ChEMBL ID of Ligand"),
            "pubchem_cid": g(row, "PubChem CID"),
            "units": "nM",
            "pH": g(row, "pH"),
            "temp_C": g(row, "Temp (C)"),
            "target_name": g(row, "Target Name")[:300],
            "target_organism": g(row, "Target Source Organism According to Curator or DataSource"),
            "n_protein_chains": g(row, "Number of Protein Chains in Target "
                                       "(>1 implies a multichain complex)"),
            "uniprot_accession": g(row, "UniProt (SwissProt) Primary ID of Target Chain 1"),
            "uniprot_trembl": g(row, "UniProt (TrEMBL) Primary ID of Target Chain 1"),
            "receptor_name": g(row, "UniProt (SwissProt) Recommended Name of Target Chain 1"),
            "receptor_sequence": g(row, "BindingDB Target Chain Sequence 1"),
            "target_pdb_ids": g(row, "PDB ID(s) of Target Chain 1"),
            "chain2_uniprot": g(row, "UniProt (SwissProt) Primary ID of Target Chain 2"),
            "chain2_sequence": g(row, "BindingDB Target Chain Sequence 2"),
            "datasource": g(row, "Curation/DataSource"),
            "article_doi": adoi, "entry_doi": edoi, "pmid": pmid,
            "pubchem_aid": aid, "patent_number": pat,
            "date_of_publication": g(row, "Date of publication"),
            "institution": g(row, "Institution"),
            "pdb_complex": g(row, "PDB ID(s) for Ligand-Target Complex"),
            "mw": c["mw"], "n_backbone": c["n_backbone"], "n_amide": c["n_amide"],
            "n_rings": c["n_rings"], "max_ring": c["max_ring"],
            "n_disulfide": c["n_disulfide"],
            "backbone_in_macrocycle": c["backbone_in_macrocycle"],
            "cyclic_class": c["cyclic_class"],
            "assay_key_source": src,
        }

        for col, mtype in MEAS.items():
            raw = g(row, col)
            if not raw:
                continue
            rel, val = split_relation(raw)
            rec = dict(base)
            rec.update({"measurement_type": mtype, "value_raw": raw,
                        "relation": rel, "value_nM": val,
                        "bdb_assay_key": f"{doc}|{acc}|{mtype}" if doc else ""})
            w.writerow(rec)
            n_rows += 1

    out.close()
    print(f"scanned {n_in} rows, {n_hit} peptide rows, emitted {n_rows} measurements -> {OUT}")
    print("assay_key_source:", json.dumps(key_src, indent=1))


if __name__ == "__main__":
    main()

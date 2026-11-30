#!/usr/bin/env python3
"""Structural peptide selection over ALL of ChEMBL, replacing molecule_type="Protein".

Why: molecule_type is not a reliable "is this a peptide" signal for this project.
  * molecule_type="Peptide" returns zero rows (not a populated value in ChEMBL).
  * molecule_type="Protein" returns only curated biotherapeutics -- sampling 300 ChEMBL
    compounds that BindingDB classifies as peptides found 266 (94%) typed
    "Small molecule" and 18 "Unknown", 0 "Protein". Those are exactly the synthetic /
    non-natural / cyclic peptides this project needs.

Selection is the UNION of two signals, per the corrected design:
  A. structural  -- RDKit over chembl_37_chemreps.txt (every ChEMBL compound's SMILES):
                    MW <= 5000 and >= 3 alpha-amino-acid backbone units
                    [NX3][CX4][CX3](=[OX1])  (>= tripeptide-equivalent)
  B. curated     -- every molecule_type="Protein", mw_freebase <= 5000 molecule, i.e. the
                    original pull's selection, kept so nothing the old filter found is lost
                    (HELM / biotherapeutic-sequence representation lives here)

Criterion A is deliberately identical to the one used on BindingDB
(bindingdb_pass_b_classify.py) so the two databases stay comparable.
"""
import csv
import gzip
import json
import os
from multiprocessing import Pool

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

CACHE = "/home/nilsbeham/boltz2_project/_chembl2_cache"
CHEMREPS = f"{CACHE}/chembl_37_chemreps.txt.gz"
OLD_IDS = "/home/nilsbeham/boltz2_project/_expanded_cache/molecule_ids.json"  # criterion B
OUT_CLS = f"{CACHE}/chembl_ligand_classification.tsv"
OUT_IDS = f"{CACHE}/peptide_molecule_ids.json"

MW_MAX = 5000.0
MIN_BACKBONE = 3

BACKBONE = Chem.MolFromSmarts("[NX3][CX4][CX3](=[OX1])")
AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
DISULFIDE = Chem.MolFromSmarts("[#16X2][#16X2]")

COLS = ["molecule_chembl_id", "inchi_key", "ok", "mw", "n_backbone", "n_amide",
        "n_rings", "max_ring", "n_disulfide", "backbone_in_macrocycle",
        "is_peptide_structural", "cyclic_class"]


def classify(rec):
    cid, smi, ik = rec
    o = dict(molecule_chembl_id=cid, inchi_key=ik, ok=0, mw="", n_backbone="", n_amide="",
             n_rings="", max_ring="", n_disulfide="", backbone_in_macrocycle="",
             is_peptide_structural=0, cyclic_class="")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return o
    o["ok"] = 1
    mw = Descriptors.MolWt(m)
    o["mw"] = round(mw, 2)
    nb = len(m.GetSubstructMatches(BACKBONE))
    o["n_backbone"] = nb
    o["n_amide"] = len(m.GetSubstructMatches(AMIDE))
    rings = m.GetRingInfo().AtomRings()
    o["n_rings"] = len(rings)
    o["max_ring"] = max((len(r) for r in rings), default=0)
    nss = len(m.GetSubstructMatches(DISULFIDE))
    o["n_disulfide"] = nss

    is_pep = int(mw <= MW_MAX and nb >= MIN_BACKBONE)
    o["is_peptide_structural"] = is_pep

    bim = 0
    if is_pep and rings:
        big = [set(r) for r in rings if len(r) >= 9]
        if big:
            for match in m.GetSubstructMatches(BACKBONE):
                s = set(match)
                if any(len(s & r) >= 3 for r in big):
                    bim = 1
                    break
    o["backbone_in_macrocycle"] = bim
    if is_pep:
        o["cyclic_class"] = ("cyclic_backbone+disulfide" if (bim and nss) else
                             "cyclic_backbone" if bim else
                             "disulfide_cyclic" if nss else "linear")
    return o


def main():
    recs = []
    with gzip.open(CHEMREPS, "rt", encoding="utf8", errors="replace") as fh:
        r = csv.reader(fh, delimiter="\t")
        hdr = next(r)
        print("chemreps columns:", hdr)
        i_id, i_smi = hdr.index("chembl_id"), hdr.index("canonical_smiles")
        i_ik = hdr.index("standard_inchi_key")
        for row in r:
            if len(row) > i_ik and row[i_smi]:
                recs.append((row[i_id], row[i_smi], row[i_ik]))
    print(f"{len(recs)} ChEMBL compounds with a SMILES", flush=True)

    n_pep = 0
    pep_ids = []
    with open(OUT_CLS, "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t")
        w.writeheader()
        with Pool(8) as pool:
            for k, res in enumerate(pool.imap_unordered(classify, recs, chunksize=2000), 1):
                if res["is_peptide_structural"]:
                    pep_ids.append(res["molecule_chembl_id"])
                    n_pep += 1
                    w.writerow(res)
                if k % 500000 == 0:
                    print(f"  {k}/{len(recs)}, {n_pep} peptide-like", flush=True)
    print(f"criterion A (structural): {n_pep} peptide-like molecules")

    old = []
    if os.path.exists(OLD_IDS):
        with open(OLD_IDS) as fh:
            old = json.load(fh)
    print(f"criterion B (molecule_type=Protein, mw<=5000): {len(old)} molecules")

    a, b = set(pep_ids), set(old)
    union = sorted(a | b)
    print(f"  A only: {len(a - b)}   B only: {len(b - a)}   both: {len(a & b)}")
    print(f"UNION: {len(union)} candidate peptide molecules "
          f"({len(union) - len(b)} more than the original filter)")
    with open(OUT_IDS, "w") as fh:
        json.dump({"union": union, "structural_only": sorted(a - b),
                   "curated_only": sorted(b - a), "both": sorted(a & b)}, fh)
    print(f"wrote {OUT_IDS}")


if __name__ == "__main__":
    main()

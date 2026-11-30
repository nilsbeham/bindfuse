#!/usr/bin/env python3
"""Pass B: classify BindingDB's 1.43M unique ligands as peptide / non-peptide via RDKit,
and derive cyclic-vs-linear features from SMILES.

BindingDB has no molecule_type field (unlike ChEMBL's molecule_type=Protein) and no HELM
notation -- ligands are SMILES only. So "peptide-like" has to be derived from structure.
Criteria, chosen to line up with the ChEMBL pull so the two are comparable:

  * MW <= 5000                      (same bound as ChEMBL's mw_freebase <= 5000)
  * >= 3 alpha-amino-acid backbone units  [NX3][CX4][CX3](=[OX1])
    i.e. at least a tripeptide-equivalent backbone.

The project's own detect_cyclization.py is structure-based (fetches CIF, geometric bond
detection) and cannot run on SMILES, so cyclicity here is derived with RDKit ring
perception instead. Everything needed to re-derive it is shipped, not just the label.
"""
import sys
import csv
from multiprocessing import Pool

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

SRC = "/home/nilsbeham/boltz2_project/_bindingdb_cache/unique_ligands.tsv"
OUT = "/home/nilsbeham/boltz2_project/_bindingdb_cache/ligand_classification.tsv"

MW_MAX = 5000.0
MIN_BACKBONE = 3

BACKBONE = Chem.MolFromSmarts("[NX3][CX4][CX3](=[OX1])")   # N-Calpha-C(=O)
AMIDE = Chem.MolFromSmarts("[NX3][CX3](=[OX1])")
DISULFIDE = Chem.MolFromSmarts("[#16X2][#16X2]")
COLS = ["monomer_id", "smiles", "inchi_key", "chembl_id", "ok", "mw", "n_backbone",
        "n_amide", "n_rings", "max_ring", "n_disulfide", "backbone_in_macrocycle",
        "is_peptide", "cyclic_class"]


def classify(rec):
    mid, smi, ik, ch = rec
    out = dict(monomer_id=mid, smiles=smi, inchi_key=ik, chembl_id=ch, ok=0, mw="",
               n_backbone="", n_amide="", n_rings="", max_ring="", n_disulfide="",
               backbone_in_macrocycle="", is_peptide=0, cyclic_class="")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return out
    out["ok"] = 1
    mw = Descriptors.MolWt(m)
    out["mw"] = round(mw, 2)
    nb = len(m.GetSubstructMatches(BACKBONE))
    out["n_backbone"] = nb
    out["n_amide"] = len(m.GetSubstructMatches(AMIDE))
    ri = m.GetRingInfo()
    rings = ri.AtomRings()
    out["n_rings"] = len(rings)
    out["max_ring"] = max((len(r) for r in rings), default=0)
    nss = len(m.GetSubstructMatches(DISULFIDE))
    out["n_disulfide"] = nss

    is_pep = int(mw <= MW_MAX and nb >= MIN_BACKBONE)
    out["is_peptide"] = is_pep

    # backbone atoms sitting inside a macrocycle (ring >= 9) => cyclised backbone
    bim = 0
    if is_pep and rings:
        big = [set(r) for r in rings if len(r) >= 9]
        if big:
            for match in m.GetSubstructMatches(BACKBONE):
                s = set(match)
                if any(len(s & r) >= 3 for r in big):
                    bim = 1
                    break
    out["backbone_in_macrocycle"] = bim

    if is_pep:
        if bim and nss:
            out["cyclic_class"] = "cyclic_backbone+disulfide"
        elif bim:
            out["cyclic_class"] = "cyclic_backbone"
        elif nss:
            out["cyclic_class"] = "disulfide_cyclic"
        else:
            out["cyclic_class"] = "linear"
    return out


def main():
    recs = []
    with open(SRC, encoding="utf8") as fh:
        r = csv.reader(fh, delimiter="\t")
        next(r)
        for row in r:
            if len(row) >= 4:
                recs.append((row[0], row[1], row[2], row[3]))
    print(f"{len(recs)} unique ligands to classify", flush=True)

    n_pep = 0
    with open(OUT, "w", encoding="utf8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, delimiter="\t")
        w.writeheader()
        with Pool(8) as pool:
            for k, res in enumerate(pool.imap_unordered(classify, recs, chunksize=2000), 1):
                w.writerow(res)
                n_pep += res["is_peptide"]
                if k % 200000 == 0:
                    print(f"  {k}/{len(recs)}, {n_pep} peptide-like", flush=True)
    print(f"done: {n_pep} peptide-like ligands of {len(recs)}")


if __name__ == "__main__":
    main()

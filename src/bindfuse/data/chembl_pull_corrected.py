#!/usr/bin/env python3
"""Corrected ChEMBL peptide-affinity pull.

Identical to build_peptide_affinity_expanded.py except for molecule SELECTION, which is
now structural (see chembl_structural_peptide_select.py) rather than
molecule_type="Protein". Everything downstream -- activities, molecules, targets, assays,
documents, UniProt, RCSB, lab-condition extraction -- is the same code, reused by import,
so the two pulls differ in exactly one place.

Original build_peptide_affinity.py is not touched.
"""
import json
import os
import sys

sys.argv = [a for a in sys.argv if a != "--no-rcsb"] + (
    ["--no-rcsb"] if "--no-rcsb" in sys.argv else [])

# build_peptide_affinity_expanded.py is published as chembl_pull_expanded.py.
from . import chembl_pull_expanded as B  # noqa: E402

CACHE = "/home/nilsbeham/boltz2_project/_chembl2_cache"
B.CACHE_DIR = CACHE
B.OUT_CSV = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_corrected.csv"
os.makedirs(CACHE, exist_ok=True)


def stage1_structural():
    with open(f"{CACHE}/peptide_molecule_ids.json") as fh:
        d = json.load(fh)
    ids = d["union"]
    B.log.info("[1] %d candidate peptide molecules (structural union): "
               "%d structural-only, %d curated-only, %d both",
               len(ids), len(d["structural_only"]), len(d["curated_only"]), len(d["both"]))
    return ids


B.stage1_molecule_ids = stage1_structural

if __name__ == "__main__":
    B.main()

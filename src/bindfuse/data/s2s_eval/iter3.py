#!/usr/bin/env python3
"""Iteration 3: can a DEPLOYABLE gate (using no ground truth) reach a precision this
project would trust?

Iteration 2 found the only 100%-precision gate needed the true sequence length -- circular
and unusable. This pass adds an atom-coverage signal (fraction of the molecule's heavy
atoms actually accounted for by identified residues), which IS computable without ground
truth, and sweeps thresholds to find the precision/recall frontier.
"""
import json
import re
import sys

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/home/nilsbeham/boltz2_project")
from ..smiles_to_sequence import reconstruct  # noqa: E402

CORR = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_corrected.csv"
BDB = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity_cleaned.csv"
OUT = "/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_iter3.json"
R = {}


def norm(s):
    return re.sub(r"[^A-Z]", "", (s or "").upper())


def largest_fragment(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return smi
    fr = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    return Chem.MolToSmiles(max(fr, key=lambda f: f.GetNumHeavyAtoms())) if len(fr) > 1 else smi


def xmatch(a, b):
    return len(a) == len(b) and all(x == y or y == "X" for x, y in zip(a, b))


def main():
    d = pd.read_csv(CORR, low_memory=False,
                    usecols=["molecule_chembl_id", "canonical_smiles", "heavy_atoms",
                             "peptide_seq_1letter", "biotherapeutic_sequence"])
    d = d.drop_duplicates("molecule_chembl_id")
    d["seq"] = d.biotherapeutic_sequence.where(d.biotherapeutic_sequence.notna(),
                                               d.peptide_seq_1letter)
    gt = d[d.seq.notna() & d.canonical_smiles.notna()].copy()
    gt["klen"] = gt.seq.map(lambda s: len(norm(s)))
    gt = gt[gt.klen >= 2]
    # larger sample now that the question is a precision threshold
    gt = gt.sample(min(600, len(gt)), random_state=17)

    rows = []
    for _, r in gt.iterrows():
        res = reconstruct(largest_fragment(r.canonical_smiles))
        known = norm(r.seq)
        got = res["sequence"] or ""
        struct_flags = [f for f in res["flags"] if not f.startswith("low_atom_coverage")]
        rows.append({"id": r.molecule_chembl_id, "known": known, "got": got,
                     "klen": len(known), "glen": len(got), "topology": res["topology"],
                     "coverage": res.get("atom_coverage", 0.0),
                     "n_unknown": res.get("n_unknown", 0),
                     "nstructflags": len(struct_flags),
                     "correct": xmatch(got, known)})
    g = pd.DataFrame(rows)
    n = len(g)
    print(f"=== ITERATION 3, n={n} ground-truth molecules ===")
    print(f"overall X-tolerant correctness: {100*g.correct.mean():.1f}%")

    print("\n--- atom coverage separates right from wrong? ---")
    print("  mean coverage when CORRECT: %.3f" % g[g.correct]["coverage"].mean())
    print("  mean coverage when WRONG  : %.3f" % g[~g.correct]["coverage"].mean())

    print("\n--- deployable gate sweep (no ground truth used) ---")
    print(f"{'gate':52s} {'kept':>6s} {'kept%':>7s} {'precision':>10s}")
    gates = []
    base = (g.nstructflags == 0) & (g.n_unknown == 0) & (g.topology == "linear")
    for cov in (0.0, 0.85, 0.90, 0.95, 0.97, 0.99, 1.0):
        m = base & (g["coverage"] >= cov)
        k = int(m.sum())
        p = 100 * g[m].correct.mean() if k else float("nan")
        label = f"unflagged + linear + coverage>={cov:.2f}"
        print(f"{label:52s} {k:6d} {100*m.mean():6.1f}% {p:9.1f}%")
        gates.append({"gate": label, "kept": k, "kept_pct": float(100 * m.mean()),
                      "precision": float(p) if k else None})
    # strictest sensible: also require every residue standard-identified
    m = base & (g["coverage"] >= 0.99)
    R["gates"] = gates
    R["overall_correct_pct"] = float(100 * g.correct.mean())

    print("\n--- what does the best gate actually buy? ---")
    best = max([x for x in gates if x["kept"] >= 20],
               key=lambda x: (x["precision"] or 0))
    print(f"  best gate with >=20 kept: {best['gate']}")
    print(f"    keeps {best['kept']}/{n} ({best['kept_pct']:.1f}%) at {best['precision']:.1f}% precision")
    R["best_gate"] = best

    # error rate implied at that gate
    if best["precision"] is not None:
        err = 100 - best["precision"]
        print(f"    => {err:.1f}% of everything admitted would be WRONG and unflagged")
        R["best_gate_silent_error_pct"] = float(err)

    print("\n--- coverage distribution among molecules the gate ADMITS but that are WRONG ---")
    m = base & (g["coverage"] >= 0.99)
    badm = g[m & ~g.correct]
    print(f"  n={len(badm)}; examples:")
    for _, r in badm.head(6).iterrows():
        print("    %s known=%s got=%s cov=%.3f" % (r.id, r.known[:34], str(r.got)[:34], r["coverage"]))

    g.to_csv("/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_iter3_gt.csv", index=False)

    # ---- yield projection onto the real sequence-less population ----
    noseq = d[d.seq.isna() & d.canonical_smiles.notna()].sample(400, random_state=19)
    rows = []
    for _, r in noseq.iterrows():
        res = reconstruct(largest_fragment(r.canonical_smiles))
        sf = [f for f in res["flags"] if not f.startswith("low_atom_coverage")]
        rows.append({"topology": res["topology"], "coverage": res.get("atom_coverage", 0.0),
                     "n_unknown": res.get("n_unknown", 0), "nstructflags": len(sf)})
    ns = pd.DataFrame(rows)
    for cov in (0.0, 0.95, 0.99):
        m = (ns.nstructflags == 0) & (ns.n_unknown == 0) & (ns.topology == "linear") & (ns["coverage"] >= cov)
        print(f"\n  sequence-less population: gate coverage>={cov:.2f} would admit "
              f"{int(m.sum())}/{len(ns)} = {100*m.mean():.1f}%")
        R[f"noseq_admit_cov{cov}"] = float(100 * m.mean())

    b = pd.read_csv(BDB, low_memory=False, usecols=["monomer_id", "canonical_smiles"])
    b = b.drop_duplicates("monomer_id").sample(300, random_state=23)
    rows = []
    for _, r in b.iterrows():
        res = reconstruct(largest_fragment(r.canonical_smiles))
        sf = [f for f in res["flags"] if not f.startswith("low_atom_coverage")]
        rows.append({"topology": res["topology"], "coverage": res.get("atom_coverage", 0.0),
                     "n_unknown": res.get("n_unknown", 0), "nstructflags": len(sf)})
    bb = pd.DataFrame(rows)
    for cov in (0.0, 0.95, 0.99):
        m = (bb.nstructflags == 0) & (bb.n_unknown == 0) & (bb.topology == "linear") & (bb["coverage"] >= cov)
        print(f"  BindingDB: gate coverage>={cov:.2f} would admit {int(m.sum())}/{len(bb)} "
              f"= {100*m.mean():.1f}%")
        R[f"bdb_admit_cov{cov}"] = float(100 * m.mean())

    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

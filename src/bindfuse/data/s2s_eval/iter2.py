#!/usr/bin/env python3
"""Iteration 2 of the feasibility evaluation.

Iteration 1 scored exact string equality against the HELM-derived ground truth. That
under-reports, because the ground truth is itself lossy: this project's HELM parse writes
'X' for every non-standard monomer, so a reconstruction that correctly names the parent
residue is scored wrong. It also over-reports safety, because exact-match hides WHERE the
disagreement is.

This pass separates:
  * ground-truth lossiness      -- disagreement only at positions the GT calls X
  * genuine residue error       -- disagreement at a position the GT names
  * register/direction error    -- right residues, wrong starting point or direction
                                   (X-tolerant rotation / reversal matching)
  * dropped residues            -- reconstruction shorter than truth
and re-measures with counter-ion fragment stripping, which is a clearly fixable defect
rather than an intrinsic limit.
"""
import ast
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
OUT = "/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_iter2.json"
R = {}


def norm(s):
    return re.sub(r"[^A-Z]", "", (s or "").upper())


def largest_fragment(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return smi, 1
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return smi, 1
    best = max(frags, key=lambda f: f.GetNumHeavyAtoms())
    return Chem.MolToSmiles(best), len(frags)


def xmatch(a, b):
    """positional equality treating GT 'X' as a wildcard"""
    return len(a) == len(b) and all(x == y or y == "X" for x, y in zip(a, b))


def rot_match(a, b):
    """X-tolerant rotation match; returns (matched, offset) """
    n = len(b)
    if len(a) != n or n == 0:
        return False, None
    for i in range(n):
        if xmatch(a, b[i:] + b[:i]):
            return True, i
    return False, None


def informative_agreement(got, known):
    """agreement restricted to positions where the ground truth actually names a residue"""
    if len(got) != len(known):
        return None, 0
    pos = [(g, k) for g, k in zip(got, known) if k != "X"]
    if not pos:
        return None, 0
    return sum(g == k for g, k in pos) / len(pos), len(pos)


def main():
    d = pd.read_csv(CORR, low_memory=False,
                    usecols=["molecule_chembl_id", "canonical_smiles", "heavy_atoms",
                             "mw_freebase", "peptide_seq_1letter", "biotherapeutic_sequence"])
    d = d.drop_duplicates("molecule_chembl_id")
    d["seq"] = d.biotherapeutic_sequence.where(d.biotherapeutic_sequence.notna(),
                                               d.peptide_seq_1letter)
    gt = d[d.seq.notna() & d.canonical_smiles.notna()].copy()
    gt["klen"] = gt.seq.map(lambda s: len(norm(s)))
    gt = gt[gt.klen >= 2].sample(300, random_state=11)

    rows = []
    for _, r in gt.iterrows():
        smi, nfrag = largest_fragment(r.canonical_smiles)
        res = reconstruct(smi)
        known = norm(r.seq)
        got = res["sequence"] or ""
        clean = len(res["flags"]) == 0 and res.get("n_unknown", 0) == 0
        agree, ninf = informative_agreement(got, known)
        rotm, off = rot_match(got, known)
        revm, roff = rot_match(got, known[::-1])
        rows.append({
            "id": r.molecule_chembl_id, "ha": pd.to_numeric(r.heavy_atoms, errors="coerce"),
            "nfrag": nfrag, "known": known, "got": got, "klen": len(known), "glen": len(got),
            "topology": res["topology"], "outcome": res["outcome"], "clean": clean,
            "nflags": len(res["flags"]), "n_unknown": res.get("n_unknown", 0),
            "exact": got == known, "xmatch": xmatch(got, known),
            "inform_agree": agree, "n_informative": ninf,
            "rot_match": rotm, "rot_offset": off,
            "rev_match": revm and not rotm, "rev_offset": roff,
            "gt_x_frac": known.count("X") / max(len(known), 1),
        })
    g = pd.DataFrame(rows)
    n = len(g)
    print(f"=== ITERATION 2 ground truth, n={n} (counter-ion fragments stripped) ===")
    print(f"  molecules that were multi-fragment (salts stripped): {int((g.nfrag>1).sum())}")
    print(f"  ground truth is itself lossy: mean {100*g.gt_x_frac.mean():.1f}% of GT positions are 'X'; "
          f"{int((g.gt_x_frac==0).sum())} of {n} sequences are fully named")

    print("\n--- length ---")
    print(f"  length agrees        : {int((g.klen==g.glen).sum())} ({100*(g.klen==g.glen).mean():.1f}%)")
    print(f"  reconstruction SHORTER: {int((g.glen<g.klen).sum())} ({100*(g.glen<g.klen).mean():.1f}%)")
    print(f"  reconstruction LONGER : {int((g.glen>g.klen).sum())}")

    print("\n--- sequence agreement ---")
    print(f"  exact match                        : {int(g.exact.sum())} ({100*g.exact.mean():.1f}%)")
    print(f"  match with GT 'X' as wildcard      : {int(g.xmatch.sum())} ({100*g.xmatch.mean():.1f}%)")
    ok = g[g.n_informative > 0]
    print(f"  mean per-residue agreement on GT-named positions (n={len(ok)}): "
          f"{100*ok.inform_agree.mean():.1f}%")
    print(f"  sequences with 100% agreement on GT-named positions: "
          f"{int((ok.inform_agree==1).sum())} ({100*(ok.inform_agree==1).mean():.1f}% of those)")

    print("\n--- register / direction (the silent-reversal question) ---")
    print(f"  X-tolerant ROTATION match (right residues, wrong start): {int(g.rot_match.sum())}")
    print(f"  X-tolerant REVERSAL match (N->C direction flipped)     : {int(g.rev_match.sum())}")
    for topo in ("linear", "head_to_tail_macrocycle"):
        s = g[g.topology == topo]
        if not len(s):
            continue
        print(f"    {topo:24s} n={len(s):3d}  xmatch {100*s.xmatch.mean():5.1f}%  "
              f"rotation {int(s.rot_match.sum()):3d}  reversal {int(s.rev_match.sum()):3d}  "
              f"nonzero-offset rotations {int(((s.rot_offset.fillna(0))>0).sum())}")
    mc = g[g.topology == "head_to_tail_macrocycle"]
    R["macrocycle_rotation_rate"] = (float((mc.rot_offset.fillna(0) > 0).mean())
                                     if len(mc) else None)

    print("\n--- TASK 3: detected vs silent, scored X-tolerantly ---")
    wrong = ~g.xmatch
    silent = wrong & g.clean
    rc = g.xmatch & g.clean
    print(f"  correct(X-tolerant) & unflagged : {int(rc.sum())} ({100*rc.mean():.1f}%)")
    print(f"  wrong & flagged   (DETECTED)    : {int((wrong & ~g.clean).sum())} ({100*(wrong&~g.clean).mean():.1f}%)")
    print(f"  wrong & unflagged (SILENT)      : {int(silent.sum())} ({100*silent.mean():.1f}%)")
    nclean = int(g.clean.sum())
    prec = rc.sum() / max(nclean, 1)
    print(f"  => an UNFLAGGED reconstruction is correct {100*prec:.1f}% of the time "
          f"({int(rc.sum())}/{nclean})")
    R["precision_unflagged_xtolerant"] = float(prec)
    R["n_clean"] = nclean

    # what would a strict gate keep?
    gate = g.clean & (g.topology == "linear") & (g.klen == g.glen)
    gp = (g.xmatch & gate).sum() / max(int(gate.sum()), 1)
    print(f"\n  STRICT GATE (unflagged AND linear AND length-consistent): keeps "
          f"{int(gate.sum())}/{n} ({100*gate.mean():.1f}%), of which correct "
          f"{100*gp:.1f}% ({int((g.xmatch&gate).sum())}/{int(gate.sum())})")
    R["strict_gate"] = {"kept": int(gate.sum()), "kept_pct": float(100 * gate.mean()),
                        "precision": float(100 * gp)}
    # note: the gate cannot use klen -- that is ground truth. Recompute without it.
    gate2 = g.clean & (g.topology == "linear")
    gp2 = (g.xmatch & gate2).sum() / max(int(gate2.sum()), 1)
    print(f"  DEPLOYABLE GATE (unflagged AND linear -- uses no ground truth): keeps "
          f"{int(gate2.sum())}/{n} ({100*gate2.mean():.1f}%), of which correct "
          f"{100*gp2:.1f}% ({int((g.xmatch&gate2).sum())}/{int(gate2.sum())})")
    R["deployable_gate"] = {"kept": int(gate2.sum()), "kept_pct": float(100 * gate2.mean()),
                            "precision": float(100 * gp2)}

    g.to_csv("/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_iter2_gt.csv", index=False)

    # ---------- BindingDB ----------
    b = pd.read_csv(BDB, low_memory=False, usecols=["monomer_id", "canonical_smiles"])
    b = b.drop_duplicates("monomer_id").sample(200, random_state=13)
    brows = []
    for _, r in b.iterrows():
        smi, nf = largest_fragment(r.canonical_smiles)
        res = reconstruct(smi)
        brows.append({"outcome": res["outcome"], "topology": res["topology"],
                      "clean": len(res["flags"]) == 0 and res.get("n_unknown", 0) == 0,
                      "n_res": res["n_residues"]})
    bb = pd.DataFrame(brows)
    print(f"\n=== BindingDB sample n={len(bb)} (no ground truth exists -- structure only) ===")
    print(bb.outcome.value_counts().to_string())
    print(f"  unflagged (would pass the deployable gate): {int((bb.clean & (bb.topology=='linear')).sum())} "
          f"({100*(bb.clean & (bb.topology=='linear')).mean():.1f}%)")
    R["bindingdb_clean_linear_pct"] = float(100 * (bb.clean & (bb.topology == "linear")).mean())

    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

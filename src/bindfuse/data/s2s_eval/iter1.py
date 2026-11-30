#!/usr/bin/env python3
"""Feasibility evaluation for SMILES -> sequence reconstruction.

Task 1  stratified random sample of ChEMBL rows that currently LACK a sequence
Task 2  (a) hardest cases by heavy-atom count  (b) unusual cyclisation topology
        (c) GROUND TRUTH: molecules whose HELM-derived sequence is already known --
            reconstruct blind from SMILES, compare against the known answer
Task 3  classify every ground-truth error as DETECTED (the reconstruction flagged
        uncertainty) or SILENT (clean-looking, no flags, still wrong), and test the
        specific reversed-N-to-C failure mode
"""
import json
import re
import sys
from collections import Counter

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, "/home/nilsbeham/boltz2_project")
from ..smiles_to_sequence import reconstruct, REFERENCE, N_NCAA_REF  # noqa: E402

CORR = "/home/nilsbeham/Desktop/Training Data/chembl_peptide_affinity_corrected.csv"
BDB = "/home/nilsbeham/Desktop/Training Data/bindingdb_peptide_affinity_cleaned.csv"
OUT = "/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_eval.json"
R = {}
rng = np.random.default_rng(20260809)


def norm(s):
    return re.sub(r"[^A-Z]", "", (s or "").upper())


def rotations(s):
    return {s[i:] + s[:i] for i in range(len(s))} if s else set()


def load_molecules():
    d = pd.read_csv(CORR, low_memory=False,
                    usecols=["molecule_chembl_id", "canonical_smiles", "heavy_atoms",
                             "mw_freebase", "peptide_seq_1letter", "biotherapeutic_sequence",
                             "helm_notation"])
    d = d.drop_duplicates("molecule_chembl_id")
    d["seq"] = d.biotherapeutic_sequence.where(d.biotherapeutic_sequence.notna(),
                                               d.peptide_seq_1letter)
    d["ha"] = pd.to_numeric(d.heavy_atoms, errors="coerce")
    d["mw"] = pd.to_numeric(d.mw_freebase, errors="coerce")
    d.loc[d.ha.isna(), "ha"] = (d.loc[d.ha.isna(), "mw"] / 13.5).round()
    return d


def run_set(df, label):
    rows = []
    for _, r in df.iterrows():
        res = reconstruct(r.canonical_smiles)
        rows.append({"id": r.molecule_chembl_id, "ha": r.ha, "mw": r.mw,
                     "outcome": res["outcome"], "topology": res["topology"],
                     "n_res": res["n_residues"], "n_unknown": res.get("n_unknown", 0),
                     "flags": res["flags"], "seq": res["sequence"],
                     "known": norm(r.seq) if isinstance(r.seq, str) else None})
    out = pd.DataFrame(rows)
    print(f"\n### {label}: n={len(out)}")
    print(out.outcome.value_counts().to_string())
    print("topology:", dict(out.topology.value_counts()))
    fl = Counter(f.split("_")[0] + "_" + f.split("_")[1] if "_" in f else f
                 for fs in out["flags"] for f in fs)
    print("top flags:", dict(fl.most_common(8)))
    return out


def main():
    print(f"reference side chains: {len(REFERENCE)} ({N_NCAA_REF} from the NCAA registry)")

    # ---- how much does the NCAA registry actually add, and what collapses?
    import json as _j
    ncaa = _j.load(open("/home/nilsbeham/boltz2_project/ncaa_cache.json"))
    R["ncaa_registry_entries"] = len(ncaa)
    R["ncaa_unique_sidechains_added"] = N_NCAA_REF
    R["ncaa_collapsed_onto_standard"] = len(ncaa) - N_NCAA_REF
    print(f"NCAA registry: {len(ncaa)} entries -> {N_NCAA_REF} unique new side chains; "
          f"{len(ncaa)-N_NCAA_REF} collapse onto a standard residue "
          f"(D-enantiomers share their L-parent's side chain)")

    d = load_molecules()
    has_seq = d[d.seq.notna() & d.canonical_smiles.notna()].copy()
    no_seq = d[d.seq.isna() & d.canonical_smiles.notna()].copy()
    print(f"\nmolecules: {len(d)}  with a sequence {len(has_seq)}  without {len(no_seq)}")
    R["n_molecules"] = len(d)
    R["n_with_seq"] = len(has_seq)
    R["n_without_seq"] = len(no_seq)

    # ================= TASK 1: stratified sample of sequence-less rows =================
    print("\n" + "=" * 78 + "\n TASK 1 -- stratified random sample of sequence-less molecules\n" + "=" * 78)
    bins = [(0, 40), (40, 60), (60, 80), (80, 120), (120, 10 ** 6)]
    parts = []
    for lo, hi in bins:
        sub = no_seq[(no_seq.ha >= lo) & (no_seq.ha < hi)]
        n = min(40, len(sub))
        if n:
            parts.append(sub.sample(n, random_state=int(rng.integers(1e6))))
            print(f"  stratum heavy_atoms [{lo},{hi}): pool {len(sub)}, sampled {n}")
    t1 = run_set(pd.concat(parts), "TASK 1 sequence-less sample")
    R["task1"] = {"n": len(t1), "outcomes": dict(t1.outcome.value_counts()),
                  "by_stratum": {}}
    t1["stratum"] = pd.cut(t1.ha, [0, 40, 60, 80, 120, 10 ** 6],
                           labels=["<40", "40-60", "60-80", "80-120", "120+"])
    tab = pd.crosstab(t1.stratum, t1.outcome, normalize="index").mul(100).round(1)
    print("\noutcome % by heavy-atom stratum:")
    print(tab.to_string())
    R["task1"]["by_stratum"] = json.loads(tab.to_json())

    # ================= TASK 2a: hardest by heavy atoms =================
    print("\n" + "=" * 78 + "\n TASK 2a -- the 60 largest sequence-less molecules\n" + "=" * 78)
    t2a = run_set(no_seq.nlargest(60, "ha"), "TASK 2a largest")
    R["task2a"] = {"n": len(t2a), "outcomes": dict(t2a.outcome.value_counts()),
                   "ha_range": [float(t2a.ha.min()), float(t2a.ha.max())]}

    # ================= TASK 2b: unusual cyclisation =================
    print("\n" + "=" * 78 + "\n TASK 2b -- unusual cyclisation topology\n" + "=" * 78)
    def topo_probe(smi):
        m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if m is None:
            return 0, 0
        rings = m.GetRingInfo().AtomRings()
        big = [r for r in rings if len(r) >= 9]
        ss = len(m.GetSubstructMatches(Chem.MolFromSmarts("[#16X2][#16X2]")))
        return len(big), ss
    probe = no_seq.sample(min(4000, len(no_seq)), random_state=7).copy()
    probe[["n_macro", "n_ss"]] = probe.canonical_smiles.apply(
        lambda s: pd.Series(topo_probe(s)))
    hard = probe[(probe.n_macro >= 2) | (probe.n_ss >= 2) |
                 ((probe.n_macro >= 1) & (probe.n_ss >= 1))]
    print(f"  probe pool {len(probe)}; bicyclic/stapled/multi-disulfide candidates {len(hard)}")
    t2b = run_set(hard.nlargest(min(60, len(hard)), "ha"), "TASK 2b unusual topology")
    R["task2b"] = {"probe_pool": len(probe), "candidates": len(hard), "n": len(t2b),
                   "outcomes": dict(t2b.outcome.value_counts())}

    # ================= TASK 2c: GROUND TRUTH =================
    print("\n" + "=" * 78 + "\n TASK 2c -- GROUND TRUTH (known HELM sequence, reconstructed blind)\n" + "=" * 78)
    gt = has_seq.copy()
    gt["klen"] = gt.seq.map(lambda s: len(norm(s)))
    gt = gt[gt.klen >= 2]
    n = min(300, len(gt))
    gts = gt.sample(n, random_state=11)
    recs = []
    for _, r in gts.iterrows():
        res = reconstruct(r.canonical_smiles)
        known = norm(r.seq)
        got = res["sequence"] or ""
        clean = len(res["flags"]) == 0 and res.get("n_unknown", 0) == 0
        exact = got == known
        rev = (got == known[::-1]) and not exact
        rot = (got in rotations(known)) and not exact
        rotrev = (got in rotations(known[::-1])) and not exact and not rev and not rot
        # compare ignoring positions where ground truth is X (HELM couldn't name it either)
        maskmatch = (len(got) == len(known) and
                     all(a == b or b == "X" for a, b in zip(got, known)))
        recs.append({"id": r.molecule_chembl_id, "ha": r.ha, "known": known, "got": got,
                     "klen": len(known), "glen": len(got), "outcome": res["outcome"],
                     "topology": res["topology"], "flags": res["flags"],
                     "n_unknown": res.get("n_unknown", 0), "clean": clean,
                     "exact": exact, "reversed": rev, "rotation": rot,
                     "rot_of_reverse": rotrev, "match_ignoring_gtX": maskmatch})
    g = pd.DataFrame(recs)
    R["task2c_n"] = len(g)
    print(f"n={len(g)}   ground-truth sequences reconstructed blind from SMILES")
    print(f"  length agrees            : {int((g.klen==g.glen).sum())} ({100*(g.klen==g.glen).mean():.1f}%)")
    print(f"  EXACT sequence match     : {int(g.exact.sum())} ({100*g.exact.mean():.1f}%)")
    print(f"  match ignoring GT 'X'    : {int(g.match_ignoring_gtX.sum())} ({100*g.match_ignoring_gtX.mean():.1f}%)")
    print(f"  REVERSED (N->C flipped)  : {int(g['reversed'].sum())} ({100*g['reversed'].mean():.1f}%)")
    print(f"  cyclic rotation of truth : {int(g.rotation.sum())} ({100*g.rotation.mean():.1f}%)")
    print(f"  rotation of the reverse  : {int(g.rot_of_reverse.sum())} ({100*g.rot_of_reverse.mean():.1f}%)")

    # ---- TASK 3: detected vs silent
    wrong = ~g.exact
    silent = wrong & g.clean
    detected = wrong & ~g.clean
    right_clean = g.exact & g.clean
    right_flagged = g.exact & ~g.clean
    print("\n--- TASK 3: detected vs SILENT failure ---")
    print(f"  correct  & no flags (trustworthy)      : {int(right_clean.sum())} ({100*right_clean.mean():.1f}%)")
    print(f"  correct  & flagged (needlessly cautious): {int(right_flagged.sum())} ({100*right_flagged.mean():.1f}%)")
    print(f"  WRONG    & flagged (DETECTED)          : {int(detected.sum())} ({100*detected.mean():.1f}%)")
    print(f"  WRONG    & no flags (SILENT)           : {int(silent.sum())} ({100*silent.mean():.1f}%)  <-- the dangerous class")
    if silent.any():
        prec = right_clean.sum() / max(int((g.clean).sum()), 1)
        print(f"  => precision of an UNFLAGGED reconstruction: {100*prec:.1f}%")
        R["precision_of_clean"] = float(prec)
        print("\n  silent-failure examples:")
        for _, r in g[silent].head(6).iterrows():
            print(f"    {r.id}  known={r.known[:40]}  got={r.got[:40]}  topo={r.topology}")
    R["task3"] = {"correct_clean": int(right_clean.sum()), "correct_flagged": int(right_flagged.sum()),
                  "wrong_detected": int(detected.sum()), "wrong_silent": int(silent.sum())}
    R["task2c"] = {"exact": int(g.exact.sum()), "len_agree": int((g.klen == g.glen).sum()),
                   "reversed": int(g["reversed"].sum()), "rotation": int(g.rotation.sum()),
                   "rot_of_reverse": int(g.rot_of_reverse.sum()),
                   "match_ignoring_gtX": int(g.match_ignoring_gtX.sum())}

    # accuracy restricted to the cases the tool itself calls full_success
    fs = g[g.outcome == "full_success"]
    if len(fs):
        print(f"\n  restricted to outcome=='full_success' (n={len(fs)}): "
              f"exact {100*fs.exact.mean():.1f}%")
        R["task2c_full_success"] = {"n": int(len(fs)), "exact_pct": float(100 * fs.exact.mean())}
    lin = g[g.topology == "linear"]
    cyc = g[g.topology == "head_to_tail_macrocycle"]
    for nm, sub in (("linear", lin), ("macrocycle", cyc)):
        if len(sub):
            print(f"  topology={nm:11s} n={len(sub):4d} exact {100*sub.exact.mean():5.1f}%  "
                  f"clean-and-correct {100*(sub.exact & sub.clean).mean():5.1f}%")
            R[f"task2c_{nm}"] = {"n": int(len(sub)), "exact_pct": float(100 * sub.exact.mean())}

    g.to_csv("/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_groundtruth.csv", index=False)
    for t, nm in ((t1, "task1"), (t2a, "task2a"), (t2b, "task2b")):
        t.to_csv(f"/home/nilsbeham/boltz2_project/_chembl2_cache/s2s_{nm}.csv", index=False)

    # ================= BindingDB equivalent =================
    print("\n" + "=" * 78 + "\n BindingDB (no sequences at all)\n" + "=" * 78)
    b = pd.read_csv(BDB, low_memory=False, usecols=["monomer_id", "canonical_smiles", "mw"])
    b = b.drop_duplicates("monomer_id").sample(200, random_state=13)
    tb = run_set(b.rename(columns={"monomer_id": "molecule_chembl_id"}).assign(
        ha=lambda x: (pd.to_numeric(x.mw, errors="coerce") / 13.5).round(), mw=b.mw),
        "BindingDB sample")
    R["bindingdb"] = {"n": len(tb), "outcomes": dict(tb.outcome.value_counts())}

    with open(OUT, "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()

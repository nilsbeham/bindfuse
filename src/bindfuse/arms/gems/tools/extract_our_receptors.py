#!/usr/bin/env python3
"""Extract every receptor sequence in OUR data (train + val + test) from the
consolidated Boltz npz structures, and write them as a FASTA-ish json.

Train/val come from manifest_v2.json (val_split_v2.txt marks the val half);
test comes from test_split_v2.txt / manifest_test_v2.json.
"""
import json, sys
from pathlib import Path
import numpy as np

C = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify/data/vanilla/consolidated")
OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(parents=True, exist_ok=True)

THREE = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G',
         'HIS':'H','ILE':'I','LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S',
         'THR':'T','TRP':'W','TYR':'Y','VAL':'V'}

def receptor_chains(sid):
    """Return the list of protein-chain sequences for one complex."""
    st = np.load(C / f"structures/pre_affinity_{sid}.npz", allow_pickle=True)
    res = st["residues"]
    out = []
    for c in st["chains"]:
        if int(c["mol_type"]) != 0:      # 0 == protein
            continue
        r0, rn = int(c["res_idx"]), int(c["res_num"])
        out.append("".join(THREE.get(str(res[i]["name"]).strip(), "X")
                           for i in range(r0, r0 + rn)))
    return out

def main():
    val  = {l.strip() for l in open(C / "val_split_v2.txt")  if l.strip()}
    test = [l.strip() for l in open(C / "test_split_v2.txt") if l.strip()]
    trval = [r["id"] for r in json.load(open(C / "manifest_v2.json"))["records"]]
    train = [i for i in trval if i not in val]

    splits = {"train": train, "val": sorted(val), "test": test}
    chains, per_split, missing = {}, {}, []
    for name, ids in splits.items():
        seqs = set()
        for sid in ids:
            try:
                cs = receptor_chains(sid)
            except Exception as e:
                missing.append((sid, str(e)[:60])); continue
            for s in cs:
                if s:
                    seqs.add(s); chains[s] = chains.get(s, 0) + 1
        per_split[name] = sorted(seqs)
        print(f"  {name:6s} rows={len(ids):5d}  unique receptor chains={len(seqs)}")

    allseqs = sorted(set().union(*[set(v) for v in per_split.values()]))
    print(f"\nTOTAL unique receptor chains across train+val+test: {len(allseqs)}")
    L = [len(s) for s in allseqs]
    print(f"length: min {min(L)}  median {int(np.median(L))}  max {max(L)}")
    if missing:
        print(f"WARNING: {len(missing)} complexes unreadable, e.g. {missing[:3]}")
    json.dump({"per_split": per_split, "all": allseqs, "n_rows": {k: len(v) for k, v in splits.items()}},
              open(OUT / "our_receptors.json", "w"))
    print(f"wrote {OUT/'our_receptors.json'}")

if __name__ == "__main__":
    main()

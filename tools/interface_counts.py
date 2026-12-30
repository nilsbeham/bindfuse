#!/usr/bin/env python3
"""Count interface residues in Pose B structures.

For each predicted complex, counts the receptor residues that contact the peptide. This
reconstructs a control column that the thesis partials out in Table 4.5's last row and in
Tables A.12 and A.14, but which was not retained in any released file.

It is a RECONSTRUCTION, not the original column. The thesis's own definition (cutoff, atom
selection, whether hydrogens or symmetry mates counted) was not recorded, so values here will
not match it row for row. Three cutoffs are emitted so a reader can see how sensitive any
conclusion is to the choice.

Definition used: a receptor residue is at the interface if any of its heavy atoms lies within
the cutoff of any heavy atom of the peptide chain. Hydrogens and deuteriums are excluded.
Chain assignment follows the Boltz-2 output convention in these files: label_asym_id A is the
receptor, B is the peptide.

Usage:
    python interface_counts.py --cif-dir DIR --out counts.csv
"""

import argparse
import csv
import os
import sys

import numpy as np

CUTOFFS = (4.0, 5.0, 8.0)
# fixed _atom_site column order in these files, 0-indexed
I_ELEM, I_COMP, I_SEQ, I_ASYM, I_X, I_Y, I_Z = 2, 5, 6, 9, 10, 11, 12


def parse_cif(path):
    """Return {chain: (coords Nx3, residue keys N)} for heavy atoms of model 1."""
    chains = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            f = line.split()
            if len(f) < 13:
                continue
            if f[I_ELEM] in ("H", "D"):
                continue
            try:
                xyz = (float(f[I_X]), float(f[I_Y]), float(f[I_Z]))
            except ValueError:
                continue
            ch = f[I_ASYM]
            chains.setdefault(ch, ([], []))
            chains[ch][0].append(xyz)
            chains[ch][1].append(f[I_SEQ] + ":" + f[I_COMP])
    return {k: (np.asarray(v[0], dtype=np.float32), v[1]) for k, v in chains.items()}


def interface(path):
    chains = parse_cif(path)
    if len(chains) < 2:
        return None
    # peptide = fewest distinct residues; receptor = the rest pooled
    sizes = {c: len(set(keys)) for c, (_, keys) in chains.items()}
    pep = min(sizes, key=sizes.get)
    rec = [c for c in chains if c != pep]
    if not rec:
        return None

    pxyz = chains[pep][0]
    if pxyz.size == 0:
        return None

    row = {
        "peptide_chain": pep,
        "receptor_chains": "|".join(sorted(rec)),
        "n_peptide_residues": sizes[pep],
        "n_peptide_atoms": int(chains[pep][0].shape[0]),
        "n_receptor_residues": sum(sizes[c] for c in rec),
    }

    rxyz = np.concatenate([chains[c][0] for c in rec])
    rkeys = []
    for c in rec:
        rkeys.extend(c + "/" + k for k in chains[c][1])
    rkeys = np.asarray(rkeys)
    if rxyz.size == 0:
        return None

    # squared distances, chunked so a large receptor does not blow memory
    best = np.full(rxyz.shape[0], np.inf, dtype=np.float32)
    for start in range(0, pxyz.shape[0], 512):
        block = pxyz[start:start + 512]
        d2 = ((rxyz[:, None, :] - block[None, :, :]) ** 2).sum(-1)
        np.minimum(best, d2.min(axis=1), out=best)

    for cut in CUTOFFS:
        within = best <= cut * cut
        tag = f"{cut:g}A".replace(".", "p")
        row[f"n_interface_residues_{tag}"] = int(len(set(rkeys[within].tolist())))
        row[f"n_interface_atoms_{tag}"] = int(within.sum())
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cif-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    files = sorted(f for f in os.listdir(args.cif_dir) if f.endswith(".cif"))
    if not files:
        raise SystemExit(f"no .cif files in {args.cif_dir}")

    rows, failed = [], []
    for i, name in enumerate(files, 1):
        res = interface(os.path.join(args.cif_dir, name))
        if res is None:
            failed.append(name)
            continue
        res["dataset_row_id"] = name[:-4]
        rows.append(res)
        if i % 250 == 0:
            print(f"  {i}/{len(files)}", file=sys.stderr, flush=True)

    if not rows:
        raise SystemExit("every structure failed to parse")

    order = ["dataset_row_id", "peptide_chain", "receptor_chains",
             "n_peptide_residues", "n_receptor_residues"]
    order += [k for k in rows[0] if k not in order]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=order)
        w.writeheader()
        w.writerows(rows)

    print(f"wrote {len(rows)} rows -> {args.out}")
    if failed:
        print(f"{len(failed)} structures had fewer than two chains: "
              f"{', '.join(failed[:5])}", file=sys.stderr)


if __name__ == "__main__":
    main()

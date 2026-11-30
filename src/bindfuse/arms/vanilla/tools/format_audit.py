#!/usr/bin/env python3
"""
format_audit.py -- is every row in the same format, and is that format the one
the trainer expects?

Reads .npy headers out of each .npz without decompressing the arrays, so it can
sweep a 278 GB set in minutes instead of hours.

What it checks, per file family:
  embeddings/  key set, ndim, dtype, and that s and z agree on the token count
  structures/  the StructureV2 field set and each field's dtype
  mols/        exactly one LIG* entry
  msa/         present for every chain that declares an msa_id
  manifest     record key set, affinity key set, label presence

Then it reports the DISTINCT format signatures found. One signature per family
means the set is uniform. More than one means rows differ, and it prints which.
"""
from __future__ import annotations

import argparse
import ast
import json
import pickle
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path


def npy_headers(npz_path: Path) -> dict[str, tuple]:
    """{array_name: (shape, dtype_str)} read from .npy headers only."""
    out = {}
    with zipfile.ZipFile(npz_path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                magic = f.read(6)
                if magic != b"\x93NUMPY":
                    continue
                major, _minor = struct.unpack("<BB", f.read(2))
                hlen = struct.unpack("<H" if major == 1 else "<I",
                                     f.read(2 if major == 1 else 4))[0]
                hdr = ast.literal_eval(f.read(hlen).decode("latin1").strip())
            out[name[:-4]] = (tuple(hdr["shape"]), str(hdr["descr"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--manifest", default=None,
                    help="manifest filename inside consolidated/ (default manifest.json)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    C = args.data / "consolidated"
    man = json.loads((C / (args.manifest or "manifest.json")).read_text())
    recs = man["records"][: args.limit] if args.limit else man["records"]
    print(f"{args.data.name}: {len(recs)} records\n")

    emb_sig, str_sig, mol_sig = Counter(), Counter(), Counter()
    rec_sig, aff_sig = Counter(), Counter()
    emb_mismatch, msa_missing, examples = [], [], defaultdict(list)

    for n, r in enumerate(recs, 1):
        rid = r["id"]

        # --- manifest shape ---
        rec_sig[tuple(sorted(r.keys()))] += 1
        a = r.get("affinity")
        aff_sig[tuple(sorted(a.keys())) if isinstance(a, dict) else ("<none>",)] += 1

        # --- embeddings ---
        ep = C / "embeddings" / f"embeddings_{rid}.npz"
        if ep.exists():
            h = npy_headers(ep)
            keys = tuple(sorted(h))
            s = h.get("s", ((), ""))
            z = h.get("z", ((), ""))
            sig = (keys, len(s[0]), s[1], len(z[0]), z[1])
            emb_sig[sig] += 1
            if len(examples[("emb", sig)]) < 2:
                examples[("emb", sig)].append(f"{rid} s={s[0]} z={z[0]}")
            # token counts must agree between s and z
            st = s[0][-2] if len(s[0]) >= 2 else None
            zt = z[0][-2] if len(z[0]) >= 3 else None
            zt2 = z[0][-3] if len(z[0]) >= 3 else None
            if not (st is not None and st == zt == zt2):
                emb_mismatch.append(f"{rid}: s={s[0]} z={z[0]}")
        else:
            emb_sig[("<missing>",)] += 1

        # --- structure ---
        sp = C / "structures" / f"pre_affinity_{rid}.npz"
        if sp.exists():
            h = npy_headers(sp)
            str_sig[tuple(sorted((k, v[1]) for k, v in h.items()))] += 1
        else:
            str_sig[("<missing>",)] += 1

        # --- mols ---
        mp = C / "mols" / f"{rid}.pkl"
        if mp.exists():
            with mp.open("rb") as f:
                mols = pickle.load(f)  # noqa: S301
            mol_sig[(len([k for k in mols if k.startswith("LIG")]),
                     tuple(sorted(k for k in mols if not k.startswith("LIG")))[:3])] += 1
        else:
            mol_sig[("<missing>",)] += 1

        # --- msa ---
        for c in r["chains"]:
            mid = c.get("msa_id")
            if mid not in (-1, "", None) and not (C / "msa" / f"{mid}.npz").exists():
                msa_missing.append(f"{rid}: {mid}")

        if n % 500 == 0:
            print(f"  ...{n}/{len(recs)}", flush=True)

    def show(title, counter, note=""):
        print(f"\n{title}: {len(counter)} distinct signature(s){note}")
        for sig, k in counter.most_common():
            print(f"  {k:5d} rows  {str(sig)[:150]}")
            for ex in examples.get(("emb", sig), [])[:2]:
                print(f"            e.g. {ex}")

    show("EMBEDDINGS", emb_sig)
    show("STRUCTURES", str_sig)
    show("MOLS (n_LIG, other keys)", mol_sig)
    show("MANIFEST record keys", rec_sig)
    show("MANIFEST affinity keys", aff_sig)

    print()
    if emb_mismatch:
        print(f"!! {len(emb_mismatch)} embedding(s) where s and z disagree on token count:")
        for e in emb_mismatch[:10]:
            print("   ", e)
    else:
        print("s and z agree on the token count for every row.")
    if msa_missing:
        print(f"!! {len(msa_missing)} missing MSA file(s): {msa_missing[:5]}")
    else:
        print("every declared msa_id resolves to a file.")

    uniform = all(len(c) == 1 for c in (emb_sig, str_sig, mol_sig, rec_sig, aff_sig))
    print("\n" + ("FORMAT UNIFORM across all rows."
                  if uniform and not emb_mismatch and not msa_missing
                  else "FORMAT IS NOT UNIFORM -- see the signatures above."))
    return 0 if uniform else 1


if __name__ == "__main__":
    raise SystemExit(main())

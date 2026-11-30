#!/usr/bin/env python3
"""
preflight.py -- validate a consolidated dataset BEFORE spending GPU on it.

trainingv3.BoltzTrainingDataset.__getitem__ hides most data problems: a failed
load, tokenize, crop, mol-load or featurise prints a line and calls
`return self.__getitem__(idx)`.  Two consequences make silent breakage easy:

  * The retry is UNBOUNDED RECURSION.  A systematically broken dataset does not
    fail fast, it runs until Python's recursion limit and dies with
    RecursionError, thousands of lines away from the real cause.
  * The empty-crop check that follows is OUTSIDE the try block:

        if len(tokenized.tokens) == 0:
            raise ValueError("No tokens in cropped structure.")

    AffinityCropper adds the ligand's tokens first and `break`s if they alone
    exceed max_tokens.  A SMILES ligand is ONE TOKEN PER ATOM, so any ligand
    with more atoms than max_tokens produces an empty crop and hard-crashes the
    run.  For peptide ligands that is not hypothetical.

So: check it up front.  Exit code is non-zero if any FAIL is reported.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from boltz.data.mol import load_canonicals, load_molecules
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import MSA, Input, Manifest, Record, StructureV2

NONPOLYMER = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="dir containing consolidated/")
    ap.add_argument("--mol-dir", type=Path, default=Path.home() / ".boltz/mols")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-atoms", type=int, default=4608)
    ap.add_argument("--tokenize", action="store_true",
                    help="actually tokenize every record (slow, but the only real check)")
    args = ap.parse_args()

    C = args.data / "consolidated"
    # v2 evaluation split (2026-08-24). Override with BOLTZ_MANIFEST/BOLTZ_VAL_SPLIT
    # to preflight the superseded v1 boundary.
    import os
    MANIFEST = os.environ.get("BOLTZ_MANIFEST", "manifest_v2.json")
    VAL_SPLIT = os.environ.get("BOLTZ_VAL_SPLIT", "val_split_v2.txt")
    manifest = Manifest.load(C / MANIFEST)
    recs: list[Record] = manifest.records
    print(f"manifest: {len(recs)} records\n")

    fails: list[str] = []
    warns: list[str] = []

    def fail(rid, msg): fails.append(f"{rid}: {msg}")
    def warn(rid, msg): warns.append(f"{rid}: {msg}")

    # --- val split ---
    sp = C / VAL_SPLIT
    if sp.exists():
        split = {x.strip().lower() for x in sp.read_text().splitlines() if x.strip()}
        ids = {r.id.lower() for r in recs}
        missing = split - ids
        if missing:
            fail(VAL_SPLIT, f"{len(missing)} ids not in manifest, e.g. {sorted(missing)[:3]}")
        n_val = len(split & ids)
        print(f"split: {n_val} val / {len(recs)-n_val} train")
        if n_val < 2:
            fail(VAL_SPLIT, "fewer than 2 val records -- _compute_affinity_metrics returns None "
                                  "and val/affinity_pearson is never logged, so ModelCheckpoint "
                                  "silently saves nothing")
    else:
        warn(VAL_SPLIT, "absent -- every record trains, no validation")

    canonicals = load_canonicals(args.mol_dir) if args.tokenize else {}
    tokenizer = Boltz2Tokenizer()

    lig_tokens, tot_tokens, values, mws = [], [], [], []
    for i, r in enumerate(recs, 1):
        rid = r.id
        # --- files ---
        st_p = C / "structures" / f"pre_affinity_{rid}.npz"
        em_p = C / "embeddings" / f"embeddings_{rid}.npz"
        mo_p = C / "mols" / f"{rid}.pkl"
        if not st_p.exists():
            fail(rid, "missing structures/pre_affinity_*.npz"); continue
        if not em_p.exists():
            fail(rid, "missing embeddings/*.npz -- forward() falls back to ZERO z, "
                      "the model trains on nothing"); continue

        # --- affinity label ---
        a = r.affinity
        if a is None:
            fail(rid, "record.affinity is None -- featurizer emits no target, "
                      "affinity_target_mask=0, this row contributes zero loss"); continue
        if a.value is None or not np.isfinite(a.value):
            fail(rid, f"affinity.value is {a.value}")
        else:
            values.append(a.value)
        if a.mw is None or not (a.mw > 0):
            fail(rid, f"affinity.mw is {a.mw}")
        else:
            mws.append(a.mw)
        if not isinstance(a.confidence, (int, float)):
            fail(rid, f"affinity.confidence is {type(a.confidence).__name__} "
                      f"({a.confidence!r}); it is used as a numeric sample weight")
        chain_ids = {c.chain_id: c for c in r.chains}
        if a.chain_id not in chain_ids:
            fail(rid, f"affinity.chain_id={a.chain_id} not among chains")
        elif chain_ids[a.chain_id].mol_type != NONPOLYMER:
            fail(rid, f"affinity.chain_id={a.chain_id} is mol_type "
                      f"{chain_ids[a.chain_id].mol_type}, not NONPOLYMER")

        # --- mols ---
        if mo_p.exists():
            with mo_p.open("rb") as f:
                mols = pickle.load(f)  # noqa: S301
            n_lig = sum(1 for k in mols if k.startswith("LIG"))
            if n_lig != 1:
                warn(rid, f"{n_lig} LIG* entries in mols pkl")
        else:
            warn(rid, "no mols/*.pkl (fine only if the ligand is a CCD component)")

        # --- msa ---
        for c in r.chains:
            if c.msa_id not in (-1, "", None):
                if not (C / "msa" / f"{c.msa_id}.npz").exists():
                    fail(rid, f"chain {c.chain_name}: msa {c.msa_id}.npz missing")

        # --- embeddings vs structure ---
        with np.load(em_p) as z:
            if "s" not in z.files or "z" not in z.files:
                fail(rid, f"embeddings has keys {z.files}, need 's' and 'z'"); continue
            # Two layouts are in the wild and BOTH are valid.  `boltz predict
            # --write_embeddings` writes s=(1,T,384) z=(1,T,T,128); the older
            # consolidated reference set has s=(T,384) z=(T,T,128).  The dataset
            # hands the array straight to collate, which prepends a batch axis,
            # so boltz2.py sees 4-D [B,N,N,C] or 5-D [B,1,N,N,C] and handles
            # both explicitly.  Strip leading singleton axes before checking.
            def squeeze_lead(shape):
                shape = list(shape)
                while len(shape) > 2 and shape[0] == 1:
                    shape.pop(0)
                return shape
            zs, ss = squeeze_lead(z["z"].shape), squeeze_lead(z["s"].shape)
            if z["z"].dtype != np.float32 or z["s"].dtype != np.float32:
                warn(rid, f"embeddings dtype s={z['s'].dtype} z={z['z'].dtype} (expected float32)")
            if len(zs) != 3 or len(ss) != 2 or zs[0] != zs[1] or ss[0] != zs[0]:
                fail(rid, f"embedding shapes inconsistent s={z['s'].shape} z={z['z'].shape}")
                continue
            n_emb = zs[0]

        if args.tokenize:
            try:
                structure = StructureV2.load(st_p)
                msas = {}
                for c in r.chains:
                    if c.msa_id not in (-1, "", None):
                        msas[c.chain_id] = MSA.load(C / "msa" / f"{c.msa_id}.npz")
                extra = {}
                if mo_p.exists():
                    with mo_p.open("rb") as f:
                        extra = pickle.load(f)  # noqa: S301
                tok = tokenizer.tokenize(Input(structure, msas, record=r, extra_mols=extra))
                n_tok = len(tok.tokens)
                n_lig_tok = int((tok.tokens["mol_type"] == NONPOLYMER).sum())
                lig_tokens.append(n_lig_tok); tot_tokens.append(n_tok)
                if n_tok != n_emb:
                    fail(rid, f"tokenized to {n_tok} tokens but embeddings carry {n_emb} "
                              f"-- precomputed z cannot be aligned to the crop")
                if n_lig_tok > args.max_tokens:
                    fail(rid, f"ligand alone is {n_lig_tok} tokens > max_tokens={args.max_tokens} "
                              f"-- AffinityCropper yields an EMPTY crop and training CRASHES "
                              f"(the len(tokens)==0 raise is outside the retry try/except)")
                elif n_lig_tok > args.max_tokens - 50:
                    warn(rid, f"ligand is {n_lig_tok} tokens of a {args.max_tokens} budget -- "
                              f"under ~50 receptor tokens survive the crop")
            except Exception as exc:  # noqa: BLE001
                fail(rid, f"tokenize failed: {type(exc).__name__}: {exc}")
        if i % 100 == 0:
            print(f"  checked {i}/{len(recs)}", flush=True)

    # --- label sanity ---
    print()
    if values:
        v = np.array(values)
        print(f"label (affinity.value): n={len(v)} min={v.min():.2f} med={np.median(v):.2f} "
              f"max={v.max():.2f}")
        print("  Boltz-2 convention is log10(IC50 in uM): NEGATIVE = strong, POSITIVE = weak.")
        if mws and len(mws) == len(values):
            c = np.corrcoef(np.array(mws), v)[0, 1]
            print(f"  corr(MW, value) = {c:+.3f}")
        if v.min() > 0:
            warns.append("labels: every value is positive -- if these came from pAff you may "
                         "have stored pAff-6 (sign-flipped) instead of 6-pAff")
    if lig_tokens:
        lt = np.array(lig_tokens); tt = np.array(tot_tokens)
        print(f"tokens: ligand med={np.median(lt):.0f} max={lt.max()};  "
              f"total med={np.median(tt):.0f} max={tt.max()};  "
              f"{100*(tt > args.max_tokens).mean():.1f}% cropped at max_tokens={args.max_tokens}")

    print()
    if warns:
        print(f"--- {len(warns)} WARNING(S) ---")
        for w in warns[:20]:
            print(" ", w)
        if len(warns) > 20:
            print(f"  ... and {len(warns)-20} more")
            print("  by kind:", Counter(w.split(":", 1)[1].strip()[:50] for w in warns).most_common(5))
    if fails:
        print(f"--- {len(fails)} FAILURE(S) ---")
        for f_ in fails[:20]:
            print(" ", f_)
        if len(fails) > 20:
            print(f"  ... and {len(fails)-20} more")
            print("  by kind:", Counter(f_.split(":", 1)[1].strip()[:50] for f_ in fails).most_common(5))
        print("\nPREFLIGHT FAILED")
        return 1
    print("PREFLIGHT OK" + (f" ({len(warns)} warnings)" if warns else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

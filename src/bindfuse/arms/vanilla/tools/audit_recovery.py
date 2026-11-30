#!/usr/bin/env python3
"""audit_recovery.py -- re-examine every row that build_vanilla.py excluded,
using the REAL tokenizer + AffinityCropper rather than the n_lig proxy, and
measure what a short bond actually does to the affinity module's input.

Emits one CSV row per candidate so the exclusions can be argued from data.
"""
from __future__ import annotations
import argparse, json, pickle, sys, csv
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "boltz_src" / "src"))
from boltz.data.crop.affinity import AffinityCropper
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import Input, StructureV2, Record
from boltz.data import const

# Boltz's own affinity inference path: inferencev2.py line ~243
INF_MAX_TOKENS, INF_MAX_ATOMS = 256, 2048
BOUNDARIES = np.linspace(2.0, 22.0, 63)   # affinity.py: linspace(2, max_dist, 63)


def load_struct(p: Path) -> StructureV2:
    d = dict(np.load(p, allow_pickle=True))
    return StructureV2(**{k: d[k] for k in StructureV2.__dataclass_fields__ if k in d})


def crop_stats(struct, rec, mols, tok, cropper):
    """Real crop. Returns (n_tok, n_lig_tok, n_rec_tok) or an error string."""
    inp = Input(struct, {}, record=Record.from_dict(rec), extra_mols=mols)
    t = tok.tokenize(inp)
    n_lig_total = int((t.tokens["mol_type"] == const.chain_type_ids["NONPOLYMER"]).sum())
    try:
        c = cropper.crop(t, max_tokens=INF_MAX_TOKENS, max_atoms=INF_MAX_ATOMS)
    except Exception as e:
        return None, n_lig_total, f"crop raised: {type(e).__name__}"
    n = len(c.tokens)
    if n == 0:
        return None, n_lig_total, "empty crop"
    nl = int((c.tokens["mol_type"] == const.chain_type_ids["NONPOLYMER"]).sum())
    return (n, nl, n - nl), n_lig_total, ""


def bond_report(npz: Path):
    """Shortest covalent bond, and what it does to the distogram.

    The affinity module bins token-pair distances with boundaries starting at
    2.0 A, so every distance <= 2.0 A collapses into bin 0. A 0.5 A bond and a
    1.5 A bond are therefore the SAME input to the head. What can still differ
    is the rest of the row: a displaced atom shifts its distances to every other
    token. That is what `bins_changed` measures -- repair the short bonds to
    1.5 A and count how many token pairs move to a different bin.
    """
    d = dict(np.load(npz, allow_pickle=True))
    xyz = np.asarray([a["coords"] for a in d["atoms"]], np.float32)
    b = d["bonds"]
    if not b.size:
        return 99.0, 0, 0.0
    i1, i2 = b["atom_1"], b["atom_2"]
    bl = np.linalg.norm(xyz[i1] - xyz[i2], axis=1)
    worst = float(bl.min())
    short = bl < 0.9
    if not short.any():
        return worst, 0, 0.0

    # repair: push each short-bonded partner out to 1.5 A along the bond vector
    rep = xyz.copy()
    for a1, a2 in zip(i1[short], i2[short]):
        v = rep[a2] - rep[a1]
        n = np.linalg.norm(v)
        v = v / n if n > 1e-6 else np.array([1.0, 0, 0], np.float32)
        rep[a2] = rep[a1] + 1.5 * v

    def bins(c):
        dm = np.linalg.norm(c[:, None, :] - c[None, :, :], axis=2)
        return (dm[..., None] > BOUNDARIES).sum(-1)

    # cap cost on huge structures; the ligand+pocket is what the head sees
    sel = np.arange(len(xyz))
    if len(sel) > 1200:
        touched = np.unique(np.concatenate([i1[short], i2[short]]))
        near = np.argsort(np.linalg.norm(xyz - xyz[touched].mean(0), axis=1))[:1200]
        sel = np.union1d(near, touched)
    b0, b1 = bins(xyz[sel]), bins(rep[sel])
    frac = float((b0 != b1).mean())
    return worst, int(short.sum()), frac


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", required=True, type=Path)
    ap.add_argument("--eval-root", required=True, type=Path)
    ap.add_argument("--csv-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    tok, cropper = Boltz2Tokenizer(), AffinityCropper()
    rows = []

    def do(rid, split, spath, mols_p, rec):
        r = dict(id=rid, split=split, has_struct=int(spath.exists()))
        if not spath.exists():
            rows.append(r); return
        try:
            with mols_p.open("rb") as f:
                mols = pickle.load(f)
            st = load_struct(spath)
            (cs, n_lig_total, err) = crop_stats(st, rec, mols, tok, cropper)
            r["n_lig_tokens_uncropped"] = n_lig_total
            r["crop_err"] = err
            if cs:
                r["n_tok"], r["n_lig_tok"], r["n_rec_tok"] = cs
            w, nshort, frac = bond_report(spath)
            r.update(min_bond=round(w, 3), n_short_bonds=nshort,
                     frac_bins_changed=round(frac, 6))
        except Exception as e:
            r["crop_err"] = f"{type(e).__name__}: {e}"
        rows.append(r)

    TD = args.train_data / "consolidated"
    tp = TD / "structures_poseB_coords"
    recs = json.loads((TD / "manifest.json").read_text())["records"]
    if args.limit: recs = recs[:args.limit]
    for i, rec in enumerate(recs):
        rid = rec["id"]
        do(rid, "train", tp / f"pre_affinity_{rid}.npz", TD / "mols" / f"{rid}.pkl", rec)
        if i % 200 == 0: print(f"train {i}/{len(recs)}", flush=True)

    for S, name in ((1, "eval1_canonical.csv"), (2, "eval2_ncaa.csv")):
        run = args.eval_root / f"pose_a_eval{S}"
        tpe = run / "pre_affinity_poseB_coords"
        df = pd.read_csv(args.csv_dir / name)
        preds = {p.name: p for p in run.glob("boltz_results_*/predictions/*") if p.is_dir()}
        sub = [r for _, r in df.iterrows() if str(r["split"]) in ("val", "test", "buffer")]
        if args.limit: sub = sub[:args.limit]
        for i, row in enumerate(sub):
            rid = row["dataset_row_id"]
            pdir = preds.get(rid)
            if pdir is None:
                rows.append(dict(id=rid, split=str(row["split"]), has_struct=0,
                                 crop_err="not folded")); continue
            proc = pdir.parent.parent / "processed"
            rec = json.loads((proc / "records" / f"{rid}.json").read_text())
            # A structure-only fold writes no affinity block, but the cropper
            # keys its whole ordering off affinity_mask -- without it every
            # token is "not the ligand" and the crop is empty. build_vanilla.py
            # attaches the same block; do it here so the audit sees what
            # training would see.
            lig = [c for c in rec["chains"] if c["mol_type"] == 3]
            if len(lig) == 1 and rec.get("affinity") is None:
                rec["affinity"] = {"chain_id": int(lig[0]["chain_id"]), "mw": 0.0,
                                   "value": 0.0, "is_binder": None, "assay_id": None,
                                   "measurement_type": None, "confidence": 1.0}
            do(rid, str(row["split"]), tpe / f"pre_affinity_{rid}.npz",
               proc / "mols" / f"{rid}.pkl", rec)
            if i % 200 == 0: print(f"eval{S} {i}/{len(sub)}", flush=True)

    keys = ["id", "split", "has_struct", "n_lig_tokens_uncropped", "n_tok",
            "n_lig_tok", "n_rec_tok", "min_bond", "n_short_bonds",
            "frac_bins_changed", "crop_err"]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

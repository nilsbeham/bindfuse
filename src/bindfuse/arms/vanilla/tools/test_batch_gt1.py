#!/usr/bin/env python3
"""
Does the affinity path survive batch_size > 1?

The pairwise ranking loss needs >= 2 labelled rows from the same assay inside ONE
batch, so it is only reachable at batch_size > 1.  This checks whether that is
actually safe: run two records together as a batch of 2, and separately as two
batches of 1, and compare the per-record affinity predictions.  If the model is
batch-correct they match.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import torch

from boltz.data.crop.affinity import AffinityCropper
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.data.mol import load_canonicals, load_molecules
from boltz.data.module.trainingv3 import collate
from boltz.data.tokenize.boltz2 import Boltz2Tokenizer
from boltz.data.types import MSA, Input, Manifest

DATA = Path("/home/nilsbeham/boltz_finetune/run_003_arch_verify/data/eval_mix/consolidated")
MOL_DIR = Path.home() / ".boltz/mols"
MAX_TOKENS, MAX_ATOMS = 512, 4608


def featurise(rec, canonicals, tokenizer, featurizer, cropper):
    st_p = DATA / "structures" / f"pre_affinity_{rec.id}.npz"
    from boltz.data.types import StructureV2
    structure = StructureV2.load(st_p)
    msas = {}
    for c in rec.chains:
        if c.msa_id not in (-1, "", None):
            msas[c.chain_id] = MSA.load(DATA / "msa" / f"{c.msa_id}.npz")
    extra = {}
    mp = DATA / "mols" / f"{rec.id}.pkl"
    if mp.exists():
        with mp.open("rb") as f:
            extra = pickle.load(f)  # noqa: S301
    tok = tokenizer.tokenize(Input(structure, msas, record=rec, extra_mols=extra))
    tok = cropper.crop(tok, max_atoms=MAX_ATOMS, max_tokens=MAX_TOKENS)

    molecules = dict(canonicals)
    molecules.update(extra)
    names = set(tok.tokens["res_name"].tolist()) - set(molecules)
    molecules.update(load_molecules(MOL_DIR, list(names)))

    feats = featurizer.process(
        tok, molecules=molecules, random=np.random.default_rng(0), training=True,
        max_atoms=MAX_ATOMS, max_tokens=MAX_TOKENS, max_seqs=2048,
        pad_to_max_seqs=True, atoms_per_window_queries=32,
        min_dist=2.0, max_dist=22.0, num_bins=64, compute_symmetries=False,
        binder_pocket_conditioned_prop=0.0, contact_conditioned_prop=0.0,
        binder_pocket_cutoff_min=4.0, binder_pocket_cutoff_max=20.0,
        binder_pocket_sampling_geometric_p=0.3,
        compute_affinity=True, compute_frames=True,
    )
    feats["record_id"] = rec.id
    emb = np.load(DATA / "embeddings" / f"embeddings_{rec.id}.npz")
    feats["precomputed_s"] = torch.from_numpy(emb["s"])
    feats["precomputed_z"] = torch.from_numpy(emb["z"])
    return feats


def main() -> int:
    manifest = Manifest.load(DATA / "manifest.json")
    canonicals = load_canonicals(MOL_DIR)
    tokenizer, featurizer, cropper = Boltz2Featurizer(), None, AffinityCropper()
    featurizer = Boltz2Featurizer()
    tokenizer = Boltz2Tokenizer()

    # pick two records with DIFFERENT token counts so a shared crop is detectable
    recs, sizes = [], []
    for r in manifest.records:
        z = np.load(DATA / "embeddings" / f"embeddings_{r.id}.npz")
        n = z["z"].shape[1]
        sizes.append((n, r))
    sizes.sort(key=lambda t: t[0])
    recs = [sizes[0][1], sizes[-1][1]]
    print(f"record A: {recs[0].id}  ({sizes[0][0]} native tokens)")
    print(f"record B: {recs[1].id}  ({sizes[-1][0]} native tokens)\n")

    feats = [featurise(r, canonicals, tokenizer, featurizer, cropper) for r in recs]

    sys.path.insert(0, "/home/nilsbeham/boltz_finetune/run_003_arch_verify/boltz_src/scripts/train")
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    import hydra as _h, omegaconf

    GlobalHydra.instance().clear()
    cfgdir = "/home/nilsbeham/boltz_finetune/run_003_arch_verify/boltz_src/scripts/train/config_aff"
    with initialize_config_dir(version_base=None, config_dir=cfgdir):
        raw = compose(config_name="config")
    raw = omegaconf.OmegaConf.to_container(raw, resolve=True)
    model_cfg = raw["model"]
    model = _h.utils.instantiate(model_cfg)
    model = type(model).load_from_checkpoint(
        "/home/nilsbeham/.boltz/boltz2_aff.ckpt", map_location="cpu",
        strict=True, **model.hparams)
    model = model.eval().cuda()

    def run(batch_feats):
        b = collate(batch_feats)
        b = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}
        with torch.no_grad():
            out = model(b, recycling_steps=0, num_sampling_steps=None,
                        diffusion_samples=1, run_confidence_sequentially=False)
        return out["affinity_pred_value"].float().cpu().numpy().reshape(-1)

    solo = [run([f])[0] for f in feats]
    print("batch_size=1, run separately:")
    print(f"  A = {solo[0]:+.6f}")
    print(f"  B = {solo[1]:+.6f}")

    pair = run(feats)
    print("\nbatch_size=2, run together:")
    print(f"  A = {pair[0]:+.6f}")
    print(f"  B = {pair[1]:+.6f}")

    dA, dB = abs(pair[0] - solo[0]), abs(pair[1] - solo[1])
    print(f"\ndelta A = {dA:.6f}\ndelta B = {dB:.6f}")
    tol = 1e-3
    if dA < tol and dB < tol:
        print("\nRESULT: batch_size=2 is CONSISTENT with batch_size=1.")
        return 0
    print("\nRESULT: batch_size>1 CHANGES the per-record predictions.")
    print("The affinity branch of boltz2.py indexes batch element 0 for the crop")
    print("indices, the pad mask, mol_type and affinity_token_mask, then broadcasts")
    print("them over the whole batch -- so every record after the first is scored")
    print("with record 0's token selection and receptor/ligand masks.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

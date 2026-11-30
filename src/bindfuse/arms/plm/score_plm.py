#!/usr/bin/env python3
"""score_plm.py -- inference-only scoring of the two Phase-1 PPISeq checkpoints on
our canonical peptide validation rows.

This establishes the REFERENCE VALUE: what a sequence-only PLM affinity model,
trained on the authors' protein-protein benchmark (ppb_affinity, 6485 complexes),
predicts on protein-PEPTIDE data it has never seen. Nothing is trained here.

Three things make this a transfer test rather than an evaluation:

  1. The training distribution is protein-protein. Our ligands are 2-50 aa
     peptides; ppb_affinity ligands are folded chains. This is out of
     distribution by construction and a low number is the expected outcome,
     not a bug.
  2. PPISeq's label is pKd = |log10(KD(M) + 1e-10)|, which SATURATES at 10 --
     any KD below 1e-10 M maps to 10. Our pAff runs to 10.57, so the very
     tightest binders sit past the ceiling the model was ever trained to emit.
     Correlation is therefore the meaningful comparison; RMSE is reported but
     is contaminated by that ceiling.
  3. Sign convention. PPISeq predicts pKd, higher = stronger. Boltz's affinity
     head predicts `6 - pAff`, LOWER = stronger. Correlations here are against
     pAff directly, so a positive number is good; to compare against a Boltz
     `within_r`, flip the Boltz sign.

Labels are passed through UNTRANSFORMED (`labels_preprocessing_function=None`)
because our `pAff` is already on PPISeq's pKd scale. Applying their transform
would mean inverting to KD and back, which only re-injects the eps saturation.

Precision matches how each checkpoint was TRAINED (run1 fp32, run2 bf16
autocast) so the numbers are comparable to the Phase-1 reproduction.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from scipy.stats import pearsonr, spearmanr

from ppiseq.models.backbones import load_backbone
from ppiseq.training_utils import (
    get_collator_cls,
    get_model_embedding_name,
    get_model_name_from_ckpt,
    get_ppi_downstream_model,
)

REPRO = Path("/home/nilsbeham/ppiseq_reproduction_2026-08-06")
CSV = Path("/home/nilsbeham/Desktop/Training Data/sprint/final/eval1_canonical.csv")

RUNS = {
    "run1": dict(
        cfg=REPRO / "logs/run1_resolved_config.yaml",
        ckpt=REPRO / "checkpoints/run1_prott5_convbert-pad_best_epoch3_step609",
        dtype="fp32",     # trained fp32, frozen backbone
    ),
    "run2": dict(
        cfg=REPRO / "logs/run2_resolved_config.yaml",
        ckpt=REPRO / "checkpoints/run2_ankh2-ext1_ft-hp_best_epoch2_step406",
        dtype="bf16",     # trained under `accelerate --mixed-precision bf16`
    ),
}


# ----------------------------------------------------------------- metrics
def within_assay(pred: np.ndarray, label: np.ndarray, assay: np.ndarray) -> dict:
    """Boltz-style within-assay metrics: centre both series per assay, then
    correlate across every row that lives in a multi-row assay. Also counts
    correctly-ordered pairs, which is the rank-only view of the same thing.

    Assays of size 1 carry no within-assay information and are dropped -- after
    centring they contribute exactly (0, 0), which would inflate a Pearson
    toward the mass at the origin.
    """
    keep = pd.Series(assay).groupby(assay).transform("size").values >= 2
    if keep.sum() < 3:
        return dict(n_rows=int(keep.sum()), n_assays=0, within_r=float("nan"),
                    within_spearman=float("nan"), pairs_ordered=float("nan"),
                    n_pairs=0)
    p, l, a = pred[keep], label[keep], assay[keep]
    df = pd.DataFrame(dict(p=p, l=l, a=a))
    df["pc"] = df.p - df.groupby("a").p.transform("mean")
    df["lc"] = df.l - df.groupby("a").l.transform("mean")

    ordered = total = 0
    sp = []
    for _, g in df.groupby("a"):
        v, w = g.p.values, g.l.values
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                if w[i] == w[j]:
                    continue
                total += 1
                ordered += (v[i] - v[j]) * (w[i] - w[j]) > 0
        if len(v) >= 3 and len(set(w)) > 1:
            r = spearmanr(v, w).correlation
            if not np.isnan(r):
                sp.append(r)
    return dict(
        n_rows=int(keep.sum()),
        n_assays=int(df.a.nunique()),
        within_r=float(pearsonr(df.pc, df.lc).statistic),
        within_spearman=float(np.mean(sp)) if sp else float("nan"),
        pairs_ordered=float(ordered / total) if total else float("nan"),
        n_pairs=int(total),
    )


def overall(pred: np.ndarray, label: np.ndarray) -> dict:
    return dict(
        n=int(len(pred)),
        spearman=float(spearmanr(pred, label).correlation),
        pearson=float(pearsonr(pred, label).statistic),
        rmse=float(np.sqrt(np.mean((pred - label) ** 2))),
        pred_mean=float(pred.mean()), pred_std=float(pred.std()),
        label_mean=float(label.mean()), label_std=float(label.std()),
    )


# ----------------------------------------------------------------- model
def build(cfg_path: Path, ckpt_dir: Path, device: str):
    cfg = OmegaConf.load(cfg_path)
    model_name = get_model_name_from_ckpt(cfg.ckpt)
    backbone, tokenizer = load_backbone(
        ckpt=cfg.ckpt,
        use_lora=cfg.lora_config.enable,
        rank=cfg.lora_config.r,
        alpha=cfg.lora_config.alpha,
        dropout=cfg.lora_config.dropout,
        target_modules=cfg.lora_config.target_modules,
        bias=cfg.lora_config.bias,
    )
    model = get_ppi_downstream_model(
        backbone=backbone, model_name=model_name, cfg=cfg,
        embedding_name=get_model_embedding_name(cfg.ckpt),
    )

    # Fingerprint the freshly-built model so we can PROVE the checkpoint
    # actually landed. `load_state_dict` reporting 0 missing / 0 unexpected only
    # says the key sets matched -- it says nothing about the values changing.
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}

    sd = torch.load(ckpt_dir / "pytorch_model.bin", map_location="cpu",
                    weights_only=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    ch = [k for k, v in model.state_dict().items()
          if k in before and not torch.equal(before[k], v)]
    changed = len(ch)
    # Split the count by backbone vs head. On run1 the backbone is FROZEN, so it
    # must come back bit-identical to the pretrained weights `load_backbone`
    # just installed -- 0 changed backbone tensors there is the correct result,
    # not a failed load. On run2 (full fine-tune) every tensor should move.
    nb_total = sum(1 for k in before if not k.startswith("backbone."))
    nb_ch = sum(1 for k in ch if not k.startswith("backbone."))
    print(f"  checkpoint load: {len(missing)} missing, {len(unexpected)} unexpected, "
          f"{changed}/{len(before)} tensors changed value "
          f"(head {nb_ch}/{nb_total}, backbone {changed-nb_ch}/{len(before)-nb_total})",
          flush=True)
    if nb_ch != nb_total:
        raise SystemExit(f"FATAL: only {nb_ch}/{nb_total} HEAD tensors changed -- "
                         "the trained head did not fully arrive")
    if missing or unexpected:
        print(f"    missing[:5]={list(missing)[:5]}  unexpected[:5]={list(unexpected)[:5]}")
    if changed == 0:
        raise SystemExit("FATAL: checkpoint load changed nothing -- weights did not arrive")
    del before, sd

    collator = get_collator_cls(cfg.architecture)(
        tokenizer=tokenizer, model_name=model_name, max_length=cfg.max_length,
        labels_preprocessing_function=None,   # our pAff is already pKd
    )
    return model.to(device).eval(), collator, cfg


@torch.no_grad()
def run(name: str, spec: dict, rows: pd.DataFrame, device: str, limit: int | None):
    print(f"\n=== {name}  ({spec['ckpt'].name}) ===", flush=True)
    model, collator, cfg = build(spec["cfg"], spec["ckpt"], device)
    autocast = spec["dtype"] == "bf16"
    print(f"  arch={cfg.architecture} convbert={cfg.convbert_config.enable} "
          f"precision={spec['dtype']} rows={len(rows)}", flush=True)

    preds, t0 = [], time.time()
    for i, r in enumerate(rows.itertuples()):
        batch = collator([dict(ligand=r.peptide_seq, receptor=r.receptor_seq,
                               affinity=float(r.pAff))])
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            out = model(**batch)
        logits = out["logits"] if isinstance(out, dict) else out[1]
        preds.append(float(logits.float().reshape(-1)[0]))
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(rows)}  {el:.0f}s  ({el/(i+1):.2f} s/row)", flush=True)
        if limit and i + 1 >= limit:
            break

    n = len(preds)
    sub = rows.iloc[:n]
    pred = np.array(preds)
    label = sub.pAff.values.astype(float)
    res = dict(run=name, checkpoint=spec["ckpt"].name, arch=cfg.architecture,
               backbone=cfg.ckpt, precision=spec["dtype"],
               seconds=round(time.time() - t0, 1),
               overall=overall(pred, label),
               within=within_assay(pred, label, sub.assay_id.values),
               linear_only=None)

    lin = sub.cyclic_flag.values == "Linear"
    if lin.sum() >= 10:
        res["linear_only"] = dict(
            overall=overall(pred[lin], label[lin]),
            within=within_assay(pred[lin], label[lin], sub.assay_id.values[lin]),
        )

    out_csv = Path(__file__).parent / "out" / f"{name}_predictions.csv"
    sub.assign(pred_pKd=pred)[
        ["dataset_row_id", "assay_id", "peptide_seq", "pAff", "pred_pKd",
         "cyclic_flag", "receptor_id"]
    ].to_csv(out_csv, index=False)
    print(f"  wrote {out_csv}", flush=True)

    del model
    torch.cuda.empty_cache()
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="run1,run2")
    ap.add_argument("--limit", type=int, default=None, help="smoke-test row cap")
    ap.add_argument("--split", default="val")
    a = ap.parse_args()

    df = pd.read_csv(CSV)
    rows = df[df.split == a.split].reset_index(drop=True)
    # Every one of these is already is_canonical / has_plm_input; assert rather
    # than silently filter, so a data change surfaces instead of shrinking n.
    assert (rows.is_canonical == 1).all() and (rows.has_plm_input == 1).all()
    print(f"{a.split}: {len(rows)} rows, {rows.assay_id.nunique()} assays, "
          f"pAff {rows.pAff.min():.2f}-{rows.pAff.max():.2f}, "
          f"{(rows.pAff > 10).sum()} rows above PPISeq's pKd=10 ceiling", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = [run(n, RUNS[n], rows, device, a.limit) for n in a.runs.split(",")]

    out = Path(__file__).parent / "out" / f"metrics_{a.split}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    for r in results:
        o, w = r["overall"], r["within"]
        print(f"\n{r['run']}  {r['backbone']} / {r['arch']}")
        print(f"  overall  spearman {o['spearman']:+.4f}  pearson {o['pearson']:+.4f}  "
              f"rmse {o['rmse']:.3f}  (n={o['n']})")
        print(f"  within   r {w['within_r']:+.4f}  spearman {w['within_spearman']:+.4f}  "
              f"pairs {w['pairs_ordered']:.1%}  ({w['n_rows']} rows / {w['n_assays']} assays / {w['n_pairs']} pairs)")
        print(f"  spread   pred {o['pred_std']:.3f} vs label {o['label_std']:.3f}   "
              f"pred mean {o['pred_mean']:.2f} vs label {o['label_mean']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

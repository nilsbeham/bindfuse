#!/usr/bin/env python3
"""cache_embeddings.py -- precompute the frozen ProtT5 embeddings once.

In the ConvBERT-PAD arm the backbone is FROZEN and run under `no_grad` in `eval`
mode (`BackbonePairEmbeddingExtraction(trainable=False)` -> `freezed_forward`).
Its output is therefore a deterministic function of the input sequence, and
recomputing it every epoch means paying for a 1.2 B-parameter forward pass to
get a tensor that has not changed since the first epoch.

Caching it turns a ~4 minute epoch into a ~2 second one, which is the difference
between affording one guess at the hyperparameters and affording a sweep. The
cache is EXACT, not an approximation -- but "exact" is a claim, so
`train_head.py --verify` re-runs the real backbone on a sample and asserts the
logits match to fp16 precision.

Layout per split: one fp16 memmap of shape (total_tokens, 1024) per side, plus a
JSON index giving each row's offset and length. Variable lengths are stored
concatenated rather than padded to the maximum -- padding 1731 rows to 2000
tokens would cost 7 GB instead of 1.5 GB, almost all of it zeros.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ISO = Path("/home/nilsbeham/ppiseq_iso_2026-08-05")
os.environ.setdefault("HF_HOME", str(ISO / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
sys.path.insert(0, str(ISO / "ppiseq_src"))

import numpy as np
import torch
from omegaconf import OmegaConf

from ppiseq.models.backbones import load_backbone
from ppiseq.training_utils import get_collator_cls, get_model_name_from_ckpt

HERE = Path(__file__).parent
BASE_CFG = Path("/home/nilsbeham/ppiseq_reproduction_2026-08-06/logs/run1_resolved_config.yaml")
DIM = 1024   # ProtT5-XL hidden size; asserted against the real tensor below


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--out", type=Path, default=HERE / "cache")
    ap.add_argument("--min-free-gib", type=float, default=10.0)
    a = ap.parse_args()

    free, total = torch.cuda.mem_get_info()
    print(f"GPU: {free/2**30:.1f} GiB free of {total/2**30:.1f} GiB", flush=True)
    if free / 2 ** 30 < a.min_free_gib:
        raise SystemExit(f"REFUSING TO START: only {free/2**30:.1f} GiB free, "
                         f"need {a.min_free_gib:.0f}.")

    cfg = OmegaConf.load(BASE_CFG)
    model_name = get_model_name_from_ckpt(cfg.ckpt)
    backbone, tokenizer = load_backbone(
        ckpt=cfg.ckpt, use_lora=False, rank=0, alpha=0, dropout=0.0,
        target_modules=None, bias="none")
    backbone = backbone.cuda().eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    collator = get_collator_cls(cfg.architecture)(
        tokenizer=tokenizer, model_name=model_name, max_length=cfg.max_length,
        labels_preprocessing_function=None)

    a.out.mkdir(parents=True, exist_ok=True)

    # EXCLUSIVE LOCK. Two of these ran concurrently once, both writing the same
    # memmaps at the same offsets, and the only visible symptom was a log with
    # interleaved lines -- the arrays themselves look perfectly well-formed.
    # A silently corrupt embedding cache would have poisoned every model trained
    # on it with no error anywhere. Refuse to start instead.
    lock = a.out / ".cache.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    except FileExistsError:
        holder = lock.read_text().strip()
        alive = Path(f"/proc/{holder}").exists() if holder.isdigit() else True
        if alive:
            raise SystemExit(
                f"REFUSING TO START: another cache build (pid {holder}) holds "
                f"{lock}. Wait for it, or if it is dead remove the lock file.")
        print(f"  clearing stale lock from dead pid {holder}", flush=True)
        lock.unlink()
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
    import atexit
    atexit.register(lambda: lock.unlink(missing_ok=True))
    for split in a.splits.split(","):
        rows = [json.loads(l) for l in (HERE / f"data/{split}.jsonl").read_text().splitlines() if l.strip()]
        print(f"\n{split}: {len(rows)} rows", flush=True)

        # Pass 1: tokenise everything to learn the exact total length. Cheap
        # (CPU only) and avoids either guessing a cap or growing a list of
        # 1731 separate arrays.
        lens = []
        for r in rows:
            b = collator([{"ligand": r["ligand"], "receptor": r["receptor"], "affinity": 0.0}])
            lens.append((int(b["ligand_input_ids"].shape[1]),
                         int(b["receptor_input_ids"].shape[1])))
        nl = sum(x for x, _ in lens)
        nr = sum(y for _, y in lens)
        print(f"  {nl} ligand + {nr} receptor tokens "
              f"-> {(nl+nr)*DIM*2/2**30:.2f} GiB fp16", flush=True)

        # r+ on resume: w+ would zero everything already computed.
        resuming = (a.out / f"{split}_index.partial.json").exists()
        mode = "r+" if resuming else "w+"
        kw = {} if resuming else dict(dtype=np.float16)
        lig = np.lib.format.open_memmap(a.out / f"{split}_ligand.npy", mode=mode,
                                        shape=None if resuming else (nl, DIM), **kw)
        rec = np.lib.format.open_memmap(a.out / f"{split}_receptor.npy", mode=mode,
                                        shape=None if resuming else (nr, DIM), **kw)
        # RESUME + OOM SAFETY. The first attempt at ppb died silently around row
        # 1000 of 5655 and took 20 minutes of work with it, because the index was
        # only written at the very end and there was no guard on the forward pass.
        # This is the one script in the pipeline that had neither, which is
        # exactly why it was the one that fell over.
        part = a.out / f"{split}_index.partial.json"
        index = json.loads(part.read_text()) if part.exists() else []
        ol = sum(x["ll"] for x in index)
        orr = sum(x["rl"] for x in index)
        if index:
            print(f"  resuming at row {len(index)} (offsets {ol}/{orr})", flush=True)
        skipped = []
        from ppiseq.models.utils import extract_embeddings, preprocess_inputs
        with torch.no_grad():
            for i, r in enumerate(rows):
                if i < len(index):
                    continue
                for attempt in (1, 2, 3):
                    try:
                        b = collator([{"ligand": r["ligand"], "receptor": r["receptor"],
                                       "affinity": 0.0}])
                        b = {k: v.cuda() for k, v in b.items()}
                        # ppiseq's own extraction path, not a reimplementation, so
                        # the cache cannot drift from what the live model computes.
                        le = extract_embeddings(
                            backbone, preprocess_inputs(b["ligand_input_ids"],
                                                        b["ligand_attention_mask"], model_name),
                            trainable=False, embedding_name="last_hidden_state")
                        re_ = extract_embeddings(
                            backbone, preprocess_inputs(b["receptor_input_ids"],
                                                        b["receptor_attention_mask"], model_name),
                            trainable=False, embedding_name="last_hidden_state")
                        break
                    except (torch.OutOfMemoryError, RuntimeError) as e:
                        if "out of memory" not in str(e).lower():
                            raise
                        torch.cuda.empty_cache()
                        free, tot = torch.cuda.mem_get_info()
                        print(f"| WARNING: OOM on row {i} (attempt {attempt}), "
                              f"{free/2**30:.1f} GB free of {tot/2**30:.1f} GB", flush=True)
                        if attempt == 3:
                            # Skipping is NOT acceptable here: a missing row would
                            # silently shrink the dataset. Stop, and let the resume
                            # path pick it up once the card is free.
                            part.write_text(json.dumps(index))
                            raise SystemExit(
                                f"aborted at row {i} of {len(rows)} after 3 OOM retries. "
                                f"Progress is saved -- rerun the same command to resume.")
                assert le.shape[-1] == DIM, f"hidden size {le.shape[-1]} != {DIM}"
                L, R = le.shape[1], re_.shape[1]
                lig[ol:ol + L] = le[0].half().cpu().numpy()
                rec[orr:orr + R] = re_[0].half().cpu().numpy()
                index.append({"id": r["id"], "assay_id": r["assay_id"],
                              "affinity": r["affinity"],
                              "lo": ol, "ll": L, "ro": orr, "rl": R})
                ol += L
                orr += R
                del le, re_, b
                if (i + 1) % 250 == 0:
                    lig.flush(); rec.flush()
                    part.write_text(json.dumps(index))
                    free, tot = torch.cuda.mem_get_info()
                    print(f"  {i+1}/{len(rows)}  ({free/2**30:.0f} GB GPU free)", flush=True)
        lig.flush(); rec.flush()
        assert len(index) == len(rows), f"{len(index)} cached != {len(rows)} rows"
        (a.out / f"{split}_index.json").write_text(json.dumps(index))
        part.unlink(missing_ok=True)
        print(f"  wrote {split}_{{ligand,receptor}}.npy + index", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

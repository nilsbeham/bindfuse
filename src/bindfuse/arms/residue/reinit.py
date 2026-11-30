#!/usr/bin/env python3
"""Initialisation strategies for the residue-encoded affinity fine-tune.

The problem this addresses
--------------------------
Inside the affinity module `cross_pair_mask` admits only pairs with at least one
binder token, so the head has only ever processed two kinds of pair:

    lig-rec   atom <-> CB   in pretraining;  CB <-> CB  under residue encoding
    lig-lig   atom <-> atom in pretraining;  CB <-> CB  under residue encoding

The receptor half of lig-rec is unchanged; lig-lig is entirely novel. But the
pairformer weights are *shared across pair positions*: every tensor is
dimension-indexed (128x128 and friends), never token- or pair-type-indexed. So
there is NO parameter subset corresponding to "the binder half". A selective
reset cannot separate the valid half from the invalid half; it can only cut
whole tensors, which throws away the receptor-side knowledge too.

That is the argument for a graded transform (`shrink_perturb`) over an
all-or-nothing cut: apply it to the shared blocks and let training decide, and
keep hard resets for the pieces that really are wholly tokenisation-specific.

Strategies
----------
  keep         pretrained, unmodified.                            (control)
  targeted     hard-reset the readout + distance embedding only.  (~1.33 M / 8.74 M)
  shrink       shrink-and-perturb the shared pairformer blocks, hard-reset the
               readout. Ash & Adams, "On Warm-Starting Neural Network Training",
               NeurIPS 2020: theta <- lam*theta + gam*theta_fresh.
  full         reset everything trainable.                        (upper bound)

Usage
-----
    from reinit import apply_strategy
    n = apply_strategy(model, "shrink", lam=0.5, gam=0.1, seed=0)

Always load the stock checkpoint with strict=False; P4 adds two zero-initialised
keys (contact_bin_pairwise_embed.weight, affinity_heads.pool_gate).
"""
from __future__ import annotations


import re

import torch
from torch import nn

# Wholly tokenisation-specific: the pooled readout was fitted against
# atom-token pooling statistics, and the distance embedding's bins were fitted
# against atom<->CB distances. Neither survives the change of what is measured.
READOUT = re.compile(r"affinity_heads\.(affinity_out_mlp|to_affinity_)")
DISTEMB = re.compile(r"(?<!contact_)(dist_bin_pairwise_embed)")

# Shared across pair types, cannot be split, so shrink rather than cut.
SHARED = re.compile(r"(pairformer_stack|pairwise_conditioner|z_linear|s_to_z_prod)")

# Never touch, for two different reasons:
#   - the zero-gated P4 additions are exact no-ops at init by construction, and
#     resetting them would break that guarantee;
#   - LayerNorm gains/biases are deliberately excluded from shrink-and-perturb.
#     Scaling a LayerNorm gain by lam does not make the layer more plastic, it
#     just halves the layer's output scale, a distortion rather than a loosening.
#     Standard practice is to exclude norm parameters from the transform.
#
# `\.layer_norm\.` is NOT redundant with `\.norm\.` (fixed 2026-08-24). The
# submodule is called `norm` in tri_mul_* and transition_z but `layer_norm` in
# tri_att_start / tri_att_end, so the original pattern protected the first group
# and silently missed the second: 48 tensors / 6144 params. They were shrunk,
# and the damage was worse than a plain shrink because boltz's LayerNorm
# (layers/triangular_attention/primitives.py:126) is a bare nn.Module with NO
# reset_parameters, so _fresh_params hands back the PRETRAINED value. The
# transform therefore collapsed to theta <- lam*theta + gam*theta = 0.6*theta:
# a pure scale-down with no perturbation at all, i.e. exactly the distortion
# this comment says to avoid. Measured on layers.0.tri_att_start: ||theta||
# 11.4421 -> 6.8653 = 0.6x. Runs before 2026-08-24 carry it.
PROTECTED = re.compile(
    r"(contact_bin_pairwise_embed|pool_gate|boundaries|z_norm|\.norm\.|\.layer_norm\.)"
)


def _fresh_params(model) -> dict:
    """A fresh draw for every parameter, using each module's OWN initialiser.

    Doing this per-tensor with a single rule is wrong and quietly so. An
    nn.Embedding initialises from N(0,1); applying kaiming_uniform_ (which
    scales by fan_in) to a (64, 128) embedding produces a tensor with ~1/20th
    the norm, so the distance embedding would start nearly dead and the "reset"
    arm would be testing a crippled init rather than a fresh one. Measured:
    norm ratio 0.051 vs the pretrained tensor.

    Deep-copying the model and calling reset_parameters() on each module
    reproduces exactly the distribution that module was born with, whatever it
    is, with no per-type table to keep in sync with upstream.
    """
    import copy

    fresh = copy.deepcopy(model)
    for m in fresh.modules():
        rp = getattr(m, "reset_parameters", None)
        if callable(rp):
            rp()
    return dict(fresh.named_parameters())


def apply_strategy(model, strategy: str, *, lam: float = 0.5, gam: float = 0.1,
                   seed: int = 0, verbose: bool = True) -> int:
    """Mutate `model` in place. Returns the number of parameters altered."""
    if strategy not in {"keep", "targeted", "shrink", "full"}:
        raise ValueError(f"unknown strategy {strategy!r}")
    if strategy == "keep":
        if verbose:
            print("[reinit] keep: pretrained weights untouched")
        return 0

    torch.manual_seed(seed)
    fresh_all = _fresh_params(model)
    touched = 0
    counts = {"reset": 0, "shrink": 0, "skip": 0}

    for name, p in model.named_parameters():
        if not name.startswith("affinity_module"):
            continue
        if PROTECTED.search(name):
            counts["skip"] += 1
            continue

        is_readout = bool(READOUT.search(name))
        is_dist = bool(DISTEMB.search(name))
        is_shared = bool(SHARED.search(name))

        if strategy == "full":
            do_reset, do_shrink = True, False
        elif strategy == "targeted":
            do_reset, do_shrink = (is_readout or is_dist), False
        else:  # shrink
            do_reset = is_readout or is_dist
            do_shrink = is_shared and not do_reset

        fresh = fresh_all.get(name)
        if fresh is None:          # parameter with no fresh counterpart
            counts["skip"] += 1
            continue

        with torch.no_grad():
            if do_reset:
                p.copy_(fresh)
                counts["reset"] += 1
                touched += p.numel()
            elif do_shrink:
                p.mul_(lam).add_(fresh, alpha=gam)
                counts["shrink"] += 1
                touched += p.numel()

    if verbose:
        extra = f" (lam={lam}, gam={gam})" if strategy == "shrink" else ""
        print(f"[reinit] {strategy}{extra}: reset {counts['reset']} tensors, "
              f"shrink-perturb {counts['shrink']}, protected {counts['skip']}; "
              f"{touched/1e6:.3f} M params altered")
    return touched


if __name__ == "__main__":
    # Dry demonstration of what each strategy would touch, using the checkpoint's
    # tensor names only; no model construction needed.
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/home/nilsbeham/.boltz/boltz2_aff.ckpt")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("state_dict", ck)
    names = [k for k in sd if k.startswith("affinity_module")]

    for strat in ("targeted", "shrink", "full"):
        reset = shrink = prot = 0
        for k in names:
            if PROTECTED.search(k):
                prot += sd[k].numel(); continue
            r = bool(READOUT.search(k)) or bool(DISTEMB.search(k))
            s = bool(SHARED.search(k))
            if strat == "full":
                reset += sd[k].numel()
            elif strat == "targeted":
                if r: reset += sd[k].numel()
            else:
                if r: reset += sd[k].numel()
                elif s: shrink += sd[k].numel()
        print(f"{strat:9s} reset {reset/1e6:6.3f} M   shrink-perturb {shrink/1e6:6.3f} M   "
              f"protected {prot/1e6:.4f} M")

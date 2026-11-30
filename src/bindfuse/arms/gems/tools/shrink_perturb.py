#!/usr/bin/env python3
"""Shrink and perturb (Ash & Adams, NeurIPS 2020, arXiv:1910.08475).

    theta <- lambda * theta + p,   p ~ N(0, sigma^2),   0 < lambda < 1

The paper's remedy for the warm-start problem: a warm-started network trains
faster but generalises worse than a fresh one; shrinking the weights toward zero
and adding a little noise restores the generalisation of random init while
keeping the speed of warm starting. Authors use lambda=0.6 with sigma=0.01 and
lambda=0.3 with sigma=0.0001; they report damage only below lambda~0.6.

APPLIED ONLY TO LEARNABLE PARAMETERS. BatchNorm running_mean / running_var /
num_batches_tracked are buffers, not weights -- shrinking a variance estimate
toward zero would corrupt the normalisation rather than regularise it, and the
paper's derivation (shrink-perturb == noisy L2) is about weights.

NOTE FOR REGRESSION. The trick was developed for classification, where shrinking
the last layer just raises softmax entropy. Here the head is linear, so shrinking
fc1/fc2 scales predictions toward 0 (i.e. toward pK=0) and the model must relearn
its output magnitude. --keep-head leaves the final layer untouched if you want to
isolate the representation effect from that.

    tools/shrink_perturb.py --lam 0.5 --sigma 0.01 --seed 0 \
        --ckpt models/pretrained_f2_ORIGINAL.pt --out models/sp_l050_s0010.pt
"""
import argparse, os, sys
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--lam', type=float, required=True, help='shrink factor, 0<lambda<1')
    ap.add_argument('--sigma', type=float, default=0.01,
                    help='absolute noise sd (paper: 0.01 or 0.0001)')
    ap.add_argument('--rel', type=float, default=None,
                    help='instead of --sigma, use this fraction of EACH tensor\'s own std')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--keep-head', action='store_true',
                    help='leave fc1/fc2 untouched (regression-safe variant)')
    a = ap.parse_args()
    if not 0.0 < a.lam < 1.0:
        sys.exit('lambda must be strictly between 0 and 1')

    sd = torch.load(a.ckpt, map_location='cpu')
    g = torch.Generator().manual_seed(a.seed)
    BUFFERS = ('running_mean', 'running_var', 'num_batches_tracked')

    out, touched, skipped = {}, [], []
    for k, v in sd.items():
        is_buf = any(b in k for b in BUFFERS)
        is_head = a.keep_head and k.startswith(('fc1.', 'fc2.'))
        if is_buf or is_head:
            out[k] = v.clone(); skipped.append(k); continue
        f = v.float()
        if a.rel is None:
            sigma = a.sigma
        else:
            # std() is nan for a 1-element tensor (fc2.bias); fall back to |value|
            scale = f.std().item() if f.numel() > 1 else abs(f.item())
            sigma = a.rel * (scale if scale == scale else 0.0)
        noise = torch.normal(0.0, max(sigma, 0.0), size=f.shape, generator=g)
        out[k] = (a.lam * f + noise).to(v.dtype)
        touched.append((k, sigma, (out[k].float() - f).abs().mean().item()))

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    torch.save(out, a.out)
    n = sum(sd[k].numel() for k, _, _ in touched)
    print(f'shrink-perturb  lambda={a.lam}  '
          f'{"sigma=%.5g" % a.sigma if a.rel is None else "sigma=%.3g*std" % a.rel}  '
          f'seed={a.seed}')
    print(f'  perturbed {len(touched)} tensors ({n} params)')
    print(f'  left alone {len(skipped)}: {", ".join(skipped) if len(skipped)<6 else str(len(skipped))+" buffers/head"}')
    allo = torch.cat([out[k].flatten().float() for k, _, _ in touched])
    alli = torch.cat([sd[k].flatten().float() for k, _, _ in touched])
    print(f'  weight std {alli.std():.4f} -> {allo.std():.4f}   '
          f'mean |delta| {(allo-alli).abs().mean():.4f}')
    print(f'  wrote {a.out}')


if __name__ == '__main__':
    sys.exit(main())

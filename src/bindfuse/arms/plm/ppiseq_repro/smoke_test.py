"""Short end-to-end smoke test for a ppiseq training config.

Runs the REAL training/train.py entrypoint (same hydra config, same Trainer,
same collators, same metrics) but truncates the train/eval splits so a few
optimizer steps and a full eval pass complete in minutes instead of hours.

Purpose: surface the failure modes that would otherwise only appear deep into
a multi-hour run --
  * torch.use_deterministic_algorithms(True) rejecting a CUDA kernel,
  * VRAM exhaustion on the 32 GB RTX 5090,
  * collator/metric shape mismatches.

Usage (from the isolation root, venv active):
    python smoke_test.py ckpt=... architecture=... convbert_config.enable=...
Env:
    SMOKE_N_TRAIN (default 24), SMOKE_N_EVAL (default 12)

This file lives OUTSIDE the ppiseq checkout so the upstream source stays
byte-identical to the cloned commit.
"""
import os
import sys

ISO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ISO, "ppiseq_src", "training"))

N_TRAIN = int(os.environ.get("SMOKE_N_TRAIN", "24"))
N_EVAL = int(os.environ.get("SMOKE_N_EVAL", "12"))


class _Truncated:
    """Length-limited view over a PPIDataset (keeps __getitem__ semantics)."""

    def __init__(self, ds, n):
        self.ds = ds
        self.n = min(n, len(ds))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return self.ds[idx]


from ppiseq.data_adapters import ppi_datasets  # noqa: E402

_orig_load = ppi_datasets.load_ppi_dataset


def _patched_load(*args, **kwargs):
    train_ds, eval_dss = _orig_load(*args, **kwargs)
    print(
        f"[smoke] truncating: train {len(train_ds)} -> {N_TRAIN}, "
        f"eval splits -> {N_EVAL} each",
        flush=True,
    )
    return (
        _Truncated(train_ds, N_TRAIN),
        {k: _Truncated(v, N_EVAL) for k, v in eval_dss.items()},
    )


# train.py does `from ppiseq.data_adapters import ppi_datasets` and then calls
# ppi_datasets.load_ppi_dataset(...), i.e. attribute lookup at call time, so
# patching the module attribute is sufficient.
ppi_datasets.load_ppi_dataset = _patched_load

# Upstream PPISeq's own train.py, not shipped here: this module is run from inside a
# PPISeq checkout, with that directory on sys.path. It is the one import in src/ that
# does not resolve within this package.
import train  # noqa: E402

if __name__ == "__main__":
    train.main()

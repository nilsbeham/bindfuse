"""Every checkpoint reported in the thesis is the validation arg-max.

The strongest objection to a fine-tuning result is that the checkpoint was chosen on
test. The thesis states throughout that selection was made on validation only. This
asserts it from the released files rather than asking the reader to take it on trust.

    python reproduce/check_selection.py

Vanilla and GEMS validation curves are recomputed here from per-seed / per-epoch
predictions; the residue curve is the run's own recorded metrics.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from bindfuse.stats import pearson  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def check_gems() -> tuple[bool, str]:
    """Section 4.7: the GEMS arm enters the fusion as a single checkpoint, seed 4."""
    with open(ROOT / "data/predictions/gems/v2_val_predictions.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    truth = [float(r["true"]) for r in rows]
    scores = {s: pearson([float(r[f"seed{s}"]) for r in rows], truth) for s in range(5)}
    best = max(scores, key=scores.get)
    order = "  ".join(f"seed{s} {scores[s]:.4f}" for s in sorted(scores, key=scores.get, reverse=True))
    return best == 4, f"GEMS      {order}   -> seed{best}"


def check_residue() -> tuple[bool, str]:
    """Table 4.3 / section 4.5: epoch 13, selected on validation only."""
    with open(ROOT / "data/selection/residue_val_by_epoch.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    best = max(rows, key=lambda r: float(r["r"]))
    # Lightning is 0-indexed, so the 13th epoch is the file epoch=12-step=10517.ckpt.
    # run_test_v2.sh:37 does the conversion (TAG=$((EP+1))). See arms/README.md --
    # the neighbouring epoch=13 file also exists on disk and is the wrong weights.
    return int(best["epoch"]) == 13, (
        f"residue   argmax epoch {best['epoch']} at r={float(best['r']):.4f} "
        f"over {len(rows)} epochs")


def check_vanilla() -> tuple[bool, str]:
    """Section 4.8: 'epoch 41' -- Lightning is 0-indexed, so file epoch 40."""
    with open(ROOT / "data/selection/vanilla_val_by_epoch.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    best = max(rows, key=lambda r: float(r["r"]))
    return int(best["console_epoch"]) == 41, (
        f"vanilla   argmax console epoch {best['console_epoch']} "
        f"(file epoch {best['file_epoch']}) at r={float(best['r']):.4f} "
        f"over {len(rows)} epochs, n={best['n']}")


def main() -> int:
    checks = [("GEMS seed 4", check_gems),
              ("residue epoch 13", check_residue),
              ("vanilla epoch 41", check_vanilla)]
    failures = []
    for label, fn in checks:
        ok, detail = fn()
        print(f"  [{'ok  ' if ok else 'FAIL'}] {detail}")
        if not ok:
            failures.append(label)

    print("\nThe PLM arm's selection (Ankh2-Ext1-HP peptide-only) is the validation "
          "arg-max of\nTable 4.4 at +0.437 -- asserted by reproduce/table_4_4.py.")
    if failures:
        print("\nFAIL: " + ", ".join(failures))
        return 1
    print("\nOK: every reported checkpoint is the validation arg-max. "
          "No selection on test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

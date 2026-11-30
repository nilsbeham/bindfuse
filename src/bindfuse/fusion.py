"""Score fusion across the four arms (thesis §3.11, Appendix A.1.3).

Every model reports on its own native scale, so predictions are converted to a
common pAff before combination:

    Boltz-2   affinity_pred = log10(IC50 in uM)  ->  pAff = 6 - affinity_pred
    GEMS      already stored as pAff in the released prediction files
    PLM       already pAff

Combiner 1, the de-biased mean (4 free parameters):

    offset_k    = mean(prediction_k - truth) over the VALIDATION rows where model k exists
    prediction_i = mean over the models available on row i of (p_ik - offset_k)

The PLM covers canonical peptides only. It contributes where it exists and is skipped
where it does not -- no imputation, no row dropped. Subtracting the offsets puts every
model on the same absolute scale, so a row averaged over four models is comparable to
one averaged over three.

Offsets are fitted on validation and never see test labels.

This module is a standard-library reimplementation written for the release. The code
that ran is provenance/fusion-2026-08-31/peptide_ensemble.py.
"""
from __future__ import annotations

BOLTZ_UM_OFFSET = 6.0
# pAff -> kcal/mol at 298.15 K:  R * T * ln(10)
KCAL_PER_PAFF = 1.987204258640545e-3 * 298.15 * 2.302585092994046


def boltz_to_paff(v: float) -> float:
    """Boltz-2 affinity_pred (log10 IC50 in uM) -> pAff."""
    return BOLTZ_UM_OFFSET - float(v)


def fit_offsets(val_predictions: dict[str, list[float | None]],
                val_truth: list[float]) -> dict[str, float]:
    """One offset per model: its mean signed error on the validation rows it covers."""
    offsets = {}
    for model, preds in val_predictions.items():
        pairs = [(p, t) for p, t in zip(preds, val_truth) if p is not None]
        offsets[model] = sum(p - t for p, t in pairs) / len(pairs)
    return offsets


def debiased_mean(test_predictions: dict[str, list[float | None]],
                  offsets: dict[str, float]) -> list[float]:
    """Combiner 1. Mean of offset-corrected predictions over the models present."""
    n = len(next(iter(test_predictions.values())))
    out = []
    for i in range(n):
        available = [test_predictions[m][i] - offsets[m]
                     for m in test_predictions if test_predictions[m][i] is not None]
        out.append(sum(available) / len(available))
    return out

#!/usr/bin/env python3
"""Peptide binding-affinity ensemble: units, data loading, combiners, metrics.

Driven by `run_analysis.py`; importable directly.

--------------------------------------------------------------------------
UNITS
--------------------------------------------------------------------------
Every model predicts the SAME physical quantity: binding affinity on a
negative-log10 concentration scale.  They differ only in printed convention.

    pAff = -log10(K / 1 M)        K is Kd, Ki, IC50 or EC50 in molar
                                  higher pAff = stronger binding
                                  +1.0 pAff   = 10x tighter

    1 nM  = 1e-9 M -> pAff 9      1 uM = 1e-6 M -> pAff 6      1 mM -> pAff 3

Per-model conventions, each verified against its source:

    GEMS18d      trains on pK/16, multiplies by 16 at inference
                 -> pAff = raw_head_output * 16        (gems_src/inference.py)
    Boltz-2      affinity_pred_value = log10(IC50 in uM)
                 -> pAff = 6 - affinity_pred_value     (docs/prediction.md)
                 The 6 is exact: uM is 1e-6 M, so changing the unit shifts the
                 logarithm by 6.  log10(K/1uM) = log10(K/1M) + 6 = -pAff + 6.
    PLM          predicts pAff directly                (PROTOCOL_v2d.md)

The conversions are arithmetic, not fitted.  `verify_label_agreement()` compares
the experimental label each pipeline carried in its own dataset; after
conversion they agree to ~5e-5, the rounding of the Ankh files to 4 decimals.

Free energy, for an equilibrium dissociation constant at standard state 1 M:

    dG = R * T * ln(Kd / 1 M) = -R * T * ln(10) * pAff

    at 298.15 K:  1 pAff unit = 1.3642 kcal/mol = 5.7080 kJ/mol

CAVEATS on dG.  Rigorous only for Kd; Ki is close under competitive-inhibition
assumptions; IC50 is NOT a thermodynamic constant (Cheng-Prusoff:
Ki = IC50 / (1 + [S]/Km)) and EC50 is a cellular functional readout.  The v2
test half is 52.4% Kd, 12.6% Ki, 34.1% IC50, 0.9% EC50, so about two thirds is
interpretable as dG without further assumptions.  The constant also assumes
298.15 K; assays at 300-310 K shift it by 2-4%.

--------------------------------------------------------------------------
SCALE OF A COMBINED PREDICTION
--------------------------------------------------------------------------
z-scoring the models and averaging gives a ranking score (mean 0, sd 1), not an
affinity: Pearson and Spearman are defined on it, MAE and RMSE are not.
`calibrate()` maps such a score back to pAff with two parameters fitted on
validation.  Combiners listed in IN_PAFF output pAff directly.
"""
import collections
import csv
import os

import numpy as np

# ----------------------------------------------------------------- constants
R_KCAL = 1.987204258640545e-3   # kcal / (mol K)
R_KJ = 8.31446261815324e-3      # kJ   / (mol K)
T_STANDARD = 298.15             # K
LN10 = np.log(10.0)
KCAL_PER_PAFF = R_KCAL * T_STANDARD * LN10   # 1.3642
KJ_PER_PAFF = R_KJ * T_STANDARD * LN10       # 5.7080
GEMS_LABEL_DIVISOR = 16.0       # GEMS stores y = pK / 16
BOLTZ_UM_OFFSET = 6.0           # log10(K in uM) = -pAff + 6

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BOLTZ = '/home/nilsbeham/boltz_finetune/run_003_arch_verify'
RES_VAL = '/home/nilsbeham/Downloads/residue_val_v2_2026-08-31/per_complex_val.csv'
RES_TEST = '/home/nilsbeham/Downloads/per_complex_test.csv'
PLM_DIR = '/home/nilsbeham/Downloads/plm_affinity_v2_2026-08-31'
EVAL_DIR = '/home/nilsbeham/Desktop/Training Data/sprint/final'
CORE = ['gems', 'boltz_lig', 'boltz_res']


# ------------------------------------------------------------- unit conversion
def molar_to_paff(k_molar):
    """Concentration in mol/L -> pAff."""
    return -np.log10(np.asarray(k_molar, dtype=float))


def paff_to_molar(paff):
    """pAff -> concentration in mol/L."""
    return 10.0 ** (-np.asarray(paff, dtype=float))


def nanomolar_to_paff(k_nm):
    return molar_to_paff(np.asarray(k_nm, dtype=float) * 1e-9)


def micromolar_to_paff(k_um):
    return molar_to_paff(np.asarray(k_um, dtype=float) * 1e-6)


def boltz_to_paff(v):
    """Boltz-2 affinity_pred_value = log10(IC50 in uM)  ->  pAff."""
    return BOLTZ_UM_OFFSET - np.asarray(v, dtype=float)


def paff_to_boltz(paff):
    return BOLTZ_UM_OFFSET - np.asarray(paff, dtype=float)


def gems_head_to_paff(raw):
    """GEMS18d raw head output (trained on pK/16)  ->  pAff."""
    return np.asarray(raw, dtype=float) * GEMS_LABEL_DIVISOR


def paff_to_dg(paff, temperature=T_STANDARD, units='kcal'):
    """pAff -> standard binding free energy (negative = favourable).

    Valid for Kd; approximate for Ki; NOT thermodynamic for IC50 / EC50.
    """
    gas = R_KCAL if units == 'kcal' else R_KJ
    return -gas * temperature * LN10 * np.asarray(paff, dtype=float)


def dg_to_paff(dg, temperature=T_STANDARD, units='kcal'):
    gas = R_KCAL if units == 'kcal' else R_KJ
    return -np.asarray(dg, dtype=float) / (gas * temperature * LN10)


def ic50_to_ki(ic50, substrate_conc, km):
    """Cheng-Prusoff, competitive inhibition. Same unit in, same unit out."""
    return np.asarray(ic50, dtype=float) / (1.0 + substrate_conc / km)


# --------------------------------------------------------------------- metrics
def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def error_metrics(y, p):
    """Only meaningful when p is on the pAff scale -- see module docstring."""
    y, p = np.asarray(y), np.asarray(p)
    return dict(r=pearson(y, p), rho=spearman(y, p),
                mae=float(np.abs(y - p).mean()),
                rmse=float(np.sqrt(((y - p) ** 2).mean())),
                bias=float((p - y).mean()),
                spread_ratio=float(p.std() / y.std()),
                mae_kcal=float(np.abs(y - p).mean() * KCAL_PER_PAFF))


def assay_bootstrap(y, p, assay, base=None, n=4000, seed=0):
    """Assay-clustered bootstrap. Rows in one assay are not independent.

    With `base`, returns the PAIRED difference p - base on each resample.
    """
    cl = collections.defaultdict(list)
    for k, a in enumerate(assay):
        cl[a].append(k)
    keys = list(cl)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ix = np.concatenate([cl[keys[j]]
                             for j in rng.integers(0, len(keys), len(keys))])
        if y[ix].std() == 0:
            continue
        v = pearson(y[ix], p[ix])
        if base is not None:
            v -= pearson(y[ix], base[ix])
        out.append(v)
    out = np.array(out)
    return dict(mean=float(out.mean()), lo=float(np.percentile(out, 2.5)),
                hi=float(np.percentile(out, 97.5)),
                p_positive=float((out > 0).mean()), n_assays=len(keys))


# ------------------------------------------------------------------- combiners
def zscore(train, apply_to):
    """Standardise using TRAIN statistics only, applied unchanged elsewhere."""
    mu, sd = train.mean(0), train.std(0)
    return (train - mu) / sd, (apply_to - mu) / sd, mu, sd


def fit_offsets(Xv, yv):
    """Each model's systematic offset, measured ONCE on validation.

        offset_k = mean over the validation rows WHERE MODEL k EXISTS
                   of (prediction_k - truth)

    Returned in pAff. Subtracting it shifts the model's level without changing
    its scale; `zscore` rescales as well.

    Missing predictions are NaN and are skipped, so a model that covers only
    part of the set gets an offset measured on the part it covers.
    """
    return np.nanmean(np.asarray(Xv, dtype=float)
                      - np.asarray(yv, dtype=float)[:, None], axis=0)


def debiased_mean(Xv, yv, Xt):
    """METHOD 1 -- the de-biased mean, over whichever models cover each row.

    1. offset_k = mean(prediction_k - truth) over the validation rows where
       model k exists
    2. prediction_i = mean over the models available on row i of
       (p_ik - offset_k)

    A model covering only part of the data (here the PLM: canonical peptides
    only) contributes where it exists and is skipped where it does not, with no
    imputation and no row dropped.  Subtracting the offsets puts all models on
    the same absolute pAff scale, so a row averaged over four models is on the
    same scale as one averaged over three.  Output is in pAff.

    Fitted parameters: one offset per model.
    """
    return np.nanmean(np.asarray(Xt, dtype=float) - fit_offsets(Xv, yv), axis=1)


def ols_fit(X, y):
    """Least-squares coefficients for  y = b0 + sum_k b_k * x_k.

    Returns [b0, b1, ..., bK].  Solved with lstsq (SVD), so a rank-deficient
    design returns the minimum-norm solution.
    """
    X = np.asarray(X, dtype=float)
    A = np.column_stack([np.ones(len(X)), X])
    return np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)[0]


def ols_apply(beta, X):
    return beta[0] + np.asarray(X, dtype=float) @ beta[1:]


def grouped_ols(Xv, yv, Xt, min_rows=40, report=None):
    """METHOD 2 -- one least-squares fit per model-availability group.

    Rows are grouped by WHICH models cover them.  Here that is two groups:
    canonical peptides, where all four models exist, and non-canonical ones,
    where the PLM does not.  Each group gets its own regression, fitted on the
    validation rows of that same group and applied to the test rows of that
    group:

        canonical      y = a0 + a1*gems + a2*boltz_lig + a3*boltz_res + a4*plm
        non-canonical  y = c0 + c1*gems + c2*boltz_lig + c3*boltz_res

    The two sets of predictions are pooled and scored together.  Both
    regressions predict raw pAff and each carries its own intercept, so the
    pooled predictions share one absolute scale and the fitted intercepts carry
    each group's mean level.

    Fitted parameters: K_g + 1 per group.

    min_rows: below this many validation rows, a group is fitted instead on
              every validation row carrying the same columns.
    report:   optional list, appended with (pattern, n_val, n_test, beta).
    """
    Xv, Xt = np.asarray(Xv, dtype=float), np.asarray(Xt, dtype=float)
    yv = np.asarray(yv, dtype=float)
    pv, pt = ~np.isnan(Xv), ~np.isnan(Xt)
    out = np.full(len(Xt), np.nan)
    for pat in sorted({tuple(r) for r in pt}, reverse=True):
        cols = np.array(pat)
        if not cols.any():
            continue
        mt = (pt == cols).all(1)
        mv = (pv == cols).all(1)
        borrowed = mv.sum() < min_rows
        if borrowed:
            mv = pv[:, cols].all(1)
        beta = ols_fit(Xv[np.ix_(mv, cols)], yv[mv])
        out[mt] = ols_apply(beta, Xt[np.ix_(mt, cols)])
        if report is not None:
            report.append((tuple(cols.tolist()), int(mv.sum()), int(mt.sum()),
                           beta, borrowed))
    return out


def ols_coef_bootstrap(X, y, assay, n=1000, seed=0):
    """Assay-clustered bootstrap of a least-squares fit.

    Resamples assays with replacement rather than rows: measurements within an
    assay share a protocol and are not independent. Returns (mean, sd, n_assays)
    with the intercept first.
    """
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    idx = {}
    for i, a in enumerate(assay):
        idx.setdefault(a, []).append(i)
    keys, rng, B = list(idx), np.random.default_rng(seed), []
    for _ in range(n):
        ii = np.concatenate([idx[keys[j]]
                             for j in rng.integers(0, len(keys), len(keys))])
        B.append(ols_fit(X[ii], y[ii]))
    B = np.array(B)
    return B.mean(0), B.std(0), len(keys)


def shared_ols(Xv, yv, Xt, report=None):
    """METHOD 2, variant -- ONE regression, shared slopes, per-group intercept.

    A missing prediction is filled with the validation mean of its own model
    and an availability indicator is added.  The fill value is a constant on
    exactly the rows the indicator marks, so the fit absorbs it into the
    intercept and the result is invariant to its choice.  The PLM slope is
    estimated only from rows where the PLM varies, while the three core models
    share one set of weights across all rows:

        covered      y = (b0 + b_d) + b1*gems + b2*boltz_lig + b3*boltz_res + b4*plm
        not covered  y = (b0 + b4*c) + b1*gems + b2*boltz_lig + b3*boltz_res

    6 fitted parameters against `grouped_ols`'s 9, with the core weights
    constrained equal across the two groups.
    """
    Xv, Xt = np.asarray(Xv, dtype=float), np.asarray(Xt, dtype=float)
    miss = np.isnan(Xv).any(0) | np.isnan(Xt).any(0)
    fill = np.nanmean(Xv, axis=0)

    def design(X):
        return np.column_stack([np.where(np.isnan(X), fill, X),
                                (~np.isnan(X[:, miss])).astype(float)])

    beta = ols_fit(design(Xv), yv)
    if report is not None:
        report.append((beta, miss))
    return ols_apply(beta, design(Xt))


def calibrate(score_val, y_val, score_test):
    """Least-squares map from a ranking score back to pAff, fitted on val.

    Returns (calibrated_test, slope, intercept). Pearson r is unchanged.
    """
    A = np.column_stack([score_val, np.ones(len(y_val))])
    a, b = np.linalg.lstsq(A, y_val, rcond=None)[0]
    return a * score_test + b, float(a), float(b)


def variance_match(score_val, y_val, score_test):
    """Calibration that matches the label spread instead of minimising squared
    error. Same Pearson r as `calibrate`; larger MAE."""
    a = y_val.std() / score_val.std()
    b = y_val.mean() - a * score_val.mean()
    return a * score_test + b, float(a), float(b)


def combine(Xv, yv, Xt, method='debiased_mean', groups=None, seeds=5):
    """Fit on validation, predict test. Never sees test labels.

    METHOD 1 -- 'debiased_mean'  -- equal weights, one offset per model.
    METHOD 2 -- 'grouped_ols'    -- a least-squares fit per availability group.
                'shared_ols'     -- the shared-slope variant of method 2.
    Implemented combiners are listed in METHODS.

    groups: (val_mask_list, test_mask_list) fits the combiner separately within
    each group.
    """
    if groups is not None:
        gv, gt = groups
        out = np.zeros(len(Xt))
        for mv, mt in zip(gv, gt):
            if mt.sum() == 0:
                continue
            src = (Xv, yv) if mv.sum() < 20 else (Xv[mv], yv[mv])
            out[mt] = combine(src[0], src[1], Xt[mt], method)
        return out
    if method == 'debiased_mean':
        return debiased_mean(Xv, yv, Xt)
    if method == 'grouped_ols':
        return grouped_ols(Xv, yv, Xt)
    if method == 'shared_ols':
        return shared_ols(Xv, yv, Xt)
    raise ValueError(
        f'{method!r} is not implemented. Agreed combiners: {METHODS}; '
        'add further ones deliberately, not by default.')


# Implemented combiners, in the order they were added.
METHODS = ['debiased_mean', 'grouped_ols', 'shared_ols']

# Combiners whose output is in pAff, so error metrics apply without calibration.
IN_PAFF = {'debiased_mean', 'grouped_ols', 'shared_ols'}


def select_on_validation(Xv, yv, assay_v, methods=METHODS, n_shuffles=5):
    """Rank combiners by assay-grouped cross-validation inside validation.

    Test rows are not read.
    """
    from sklearn.model_selection import GroupKFold
    scores = {}
    for m in methods:
        rs = []
        for rep in range(n_shuffles):
            rng = np.random.default_rng(rep)
            u = list(dict.fromkeys(assay_v))
            rng.shuffle(u)
            order = {k: i for i, k in enumerate(u)}
            gg = np.array([order[k] for k in assay_v])
            p = np.zeros(len(yv))
            for tr, te in GroupKFold(n_splits=5).split(Xv, yv, groups=gg):
                # one seed per fit; the fold and shuffle repeats average it
                p[te] = combine(Xv[tr], yv[tr], Xv[te], m, seeds=1)
            rs.append(pearson(yv, p))
        scores[m] = (float(np.mean(rs)), float(np.std(rs)))
    return scores


def linear_ceiling(X, y):
    """Best linear combination, refit on the rows being scored.

    Uses the labels it is evaluated against, so it is an upper bound rather than
    a held-out estimate.
    """
    Z = (X - X.mean(0)) / X.std(0)
    A = np.column_stack([Z, np.ones(len(y))])
    return pearson(y, A @ np.linalg.lstsq(A, y, rcond=None)[0])


def perfect_gate(X, y, masks):
    """Upper bound for a gating scheme on `masks`; refit as in `linear_ceiling`."""
    Z = (X - X.mean(0)) / X.std(0)
    p = np.zeros(len(y))
    for m in masks:
        if m.sum() < 5:
            continue
        A = np.column_stack([Z[m], np.ones(m.sum())])
        p[m] = A @ np.linalg.lstsq(A, y[m], rcond=None)[0]
    return pearson(y, p)


# ------------------------------------------------------------------ data layer
def _rd(path, key):
    return {x[key]: x for x in csv.DictReader(open(path))}


def load(half, gems_col='seed4', plm_arm='B_peptide_only',
         boltz_lig_epoch=40, boltz_res_col='pred_epoch13'):
    """All four models on one half of the v2 split, converted to pAff.

    Defaults are the checkpoints ranked best on validation; see
    `run_analysis.py inventory`.
    """
    assert half in ('val', 'test')
    g = _rd(f'{ROOT}/data/cv/v2_{half}_predictions.csv', 'id')
    gz = _rd(f'{ROOT}/data/cv/v2_{half}_zeroshot_ensemble.csv', 'id')
    lig_file = (f'{BOLTZ}/ckpt_run2/validation_predictions/'
                f'val_predictions_epoch_{boltz_lig_epoch}.csv' if half == 'val'
                else f'{BOLTZ}/ckpt_score_run2_ep40_test/validation_predictions/'
                     'val_predictions_epoch_0.csv')
    lig = _rd(lig_file, 'sample_id')
    ligz_file = (None if half == 'val' else
                 f'{BOLTZ}/ckpt_score_vanilla_test/validation_predictions/'
                 'test_v2_vanilla.csv')
    if half == 'val':
        ligz = dict(_rd(f'{BOLTZ}/ckpt_diag_zs_val/validation_predictions/'
                        'val_predictions_epoch_0.csv', 'sample_id'))
        ligz.update(_rd(f'{BOLTZ}/ckpt_test_eval/validation_predictions/'
                        'val_predictions_epoch_0.csv', 'sample_id'))
    else:
        ligz = _rd(ligz_file, 'sample_id')
    res = _rd(RES_VAL if half == 'val' else RES_TEST, 'sample_id')
    plm = _rd(f'{PLM_DIR}/plm_{half}_all_arms.csv', 'dataset_row_id')
    pool = _rd(f'{ROOT}/data/cv/pool.csv', 'id')
    ann = {}
    for f in ('eval1_canonical.csv', 'eval2_ncaa.csv'):
        for x in csv.DictReader(open(f'{EVAL_DIR}/{f}')):
            ann[x['dataset_row_id']] = x

    ids = sorted(set(g) & set(lig) & set(res))
    leak_col = 'test_cluster_shared' if half == 'val' else 'val_cluster_shared'
    has_plm = np.array([i in plm for i in ids])
    # NaN, not 0, where a model does not cover the row, so the nan-aware
    # reductions skip it rather than reading it as a prediction of pAff 0.
    plm_p = np.full(len(ids), np.nan)
    plm_p[has_plm] = [float(plm[i][plm_arm]) for i in ids if i in plm]

    X = {
        'gems': np.array([float(g[i][gems_col]) for i in ids]),
        'boltz_lig': boltz_to_paff([float(lig[i]['affinity_pred']) for i in ids]),
        'boltz_res': boltz_to_paff([float(res[i][boltz_res_col]) for i in ids]),
        'plm': plm_p,
    }
    Z = {
        'gems': np.array([float(gz[i]['seed2']) for i in ids]) if all(
            i in gz for i in ids) else None,
        'boltz_lig': boltz_to_paff([float(ligz[i]['affinity_pred'])
                                    for i in ids]) if all(
            i in ligz for i in ids) else None,
        'boltz_res': boltz_to_paff([float(res[i]['pred_stock']) for i in ids]),
    }
    return dict(
        ids=ids, y=np.array([float(g[i]['true']) for i in ids]),
        X=X, zeroshot=Z, has_plm=has_plm,
        leak=np.array([res[i][leak_col] != '0' for i in ids]),
        assay=np.array([res[i]['assay_id'] for i in ids]),
        mtype=np.array([pool[i]['measurement_type'] if i in pool else '?'
                        for i in ids]),
        mw=np.array([float(res[i]['mw']) for i in ids]),
        pep_len=np.array([float(res[i]['binder_res']) for i in ids]),
        cyclic=np.array([ann.get(i, {}).get('cyclic_flag', '?') == 'Cyclic'
                         for i in ids]),
        cyc_type=np.array([ann.get(i, {}).get('cyclization_type', '?')
                           for i in ids]))


def stack_matrix(D, feats=CORE, mask=None):
    m = np.ones(len(D['y']), bool) if mask is None else mask
    return np.column_stack([D['X'][k][m] for k in feats]), D['y'][m]


def subsets(D):
    """Named row masks used throughout the analysis."""
    return {
        'all': np.ones(len(D['y']), bool),
        'linear': ~D['cyclic'],
        'cyclic': D['cyclic'],
        'canonical': D['has_plm'],
        'non-canonical': ~D['has_plm'],
    }


def verify_label_agreement(half='test'):
    """Each pipeline carried its own copy of the experimental label.  After
    conversion they must agree -- this is the proof the units are right."""
    g = _rd(f'{ROOT}/data/cv/v2_{half}_predictions.csv', 'id')
    lig_file = (f'{BOLTZ}/ckpt_run2/validation_predictions/'
                'val_predictions_epoch_40.csv' if half == 'val'
                else f'{BOLTZ}/ckpt_score_run2_ep40_test/validation_predictions/'
                     'val_predictions_epoch_0.csv')
    lig = _rd(lig_file, 'sample_id')
    res = _rd(RES_VAL if half == 'val' else RES_TEST, 'sample_id')
    plm = _rd(f'{PLM_DIR}/plm_{half}_all_arms.csv', 'dataset_row_id')
    ids = sorted(set(g) & set(lig) & set(res) & set(plm))
    a = np.array([float(g[i]['true']) for i in ids])                  # pAff
    b = boltz_to_paff([float(lig[i]['affinity_target']) for i in ids])
    c = boltz_to_paff([float(res[i]['target']) for i in ids])
    d = np.array([float(plm[i]['pAff']) for i in ids])                # pAff
    return dict(n=len(ids),
                gems_vs_boltz_lig=float(np.abs(a - b).max()),
                gems_vs_boltz_res=float(np.abs(a - c).max()),
                gems_vs_plm=float(np.abs(a - d).max()))

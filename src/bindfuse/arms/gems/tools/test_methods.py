#!/usr/bin/env python3
"""Correctness tests on data with KNOWN answers -- no project data involved.

Run:  ./.venv/bin/python tools/test_methods.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# peptide_ensemble.py is published at the repository root, in fusion/, not inside
# this package: it is the combiner, and this module is run with fusion/ on sys.path.
import peptide_ensemble as pe   # noqa: E402

FAIL = []


def check(name, got, want, tol, note=''):
    ok = abs(got - want) <= tol
    print(f'  [{"PASS" if ok else "FAIL"}] {name:<52} got {got:>12.6f}  '
          f'want {want:>12.6f}  tol {tol:g}  {note}')
    if not ok:
        FAIL.append(name)


print('=' * 96)
print('1. UNIT CONVERSIONS -- textbook values, computed by hand')
print('=' * 96)
# pAff definition
check('1 nM -> pAff', float(pe.molar_to_paff(1e-9)), 9.0, 1e-12)
check('1 uM -> pAff', float(pe.micromolar_to_paff(1.0)), 6.0, 1e-12)
check('500 nM -> pAff', float(pe.nanomolar_to_paff(500.0)), 6.301029995664, 1e-9)
check('pAff 7.5 -> molar', float(pe.paff_to_molar(7.5)), 10 ** -7.5, 1e-18)
check('round trip molar->pAff->molar', float(pe.paff_to_molar(
    pe.molar_to_paff(3.7e-8))), 3.7e-8, 1e-20)

# Boltz convention. Kd = 10 nM = 0.01 uM -> log10(0.01) = -2 ; pAff = 8
check('Boltz value for 10 nM binder', float(pe.paff_to_boltz(8.0)), -2.0, 1e-12)
check('Boltz -2 -> pAff', float(pe.boltz_to_paff(-2.0)), 8.0, 1e-12)
check('Boltz round trip', float(pe.boltz_to_paff(pe.paff_to_boltz(6.4))),
      6.4, 1e-12)
# GEMS convention
check('GEMS raw 0.5 -> pAff (x16)', float(pe.gems_head_to_paff(0.5)), 8.0, 1e-12)

print('\n  free energy -- standard textbook values at 25 C, 1 M standard state')
# dG = RT ln(Kd). R=1.98720425864e-3 kcal/mol/K, T=298.15
# Kd=1e-9: dG = 0.5924...*ln(1e-9) = -12.2725 kcal/mol
check('dG for Kd = 1 nM  (kcal/mol)', float(pe.paff_to_dg(9.0)),
      1.987204258640545e-3 * 298.15 * np.log(1e-9), 1e-9, 'RT ln(Kd)')
check('dG for Kd = 1 uM  (kcal/mol)', float(pe.paff_to_dg(6.0)), -8.1852, 1e-3,
      'literature ~ -8.2')
check('dG for Kd = 1 nM  (kJ/mol)', float(pe.paff_to_dg(9.0, units='kJ')),
      8.31446261815324e-3 * 298.15 * np.log(1e-9), 1e-9)
check('kcal per pAff unit', pe.KCAL_PER_PAFF, 1.364, 1e-3)
check('kJ / kcal ratio', pe.KJ_PER_PAFF / pe.KCAL_PER_PAFF, 4.184, 1e-3,
      'thermochemical calorie')
check('dG round trip', float(pe.dg_to_paff(pe.paff_to_dg(7.3))), 7.3, 1e-10)
# Cheng-Prusoff: IC50 = Ki (1 + [S]/Km); with [S]=Km, Ki = IC50/2
check('Cheng-Prusoff at [S] = Km', float(pe.ic50_to_ki(100.0, 5.0, 5.0)),
      50.0, 1e-12)

print('\n' + '=' * 96)
print('2. METRICS -- against scipy / numpy reference implementations')
print('=' * 96)
rng = np.random.default_rng(0)
a, b = rng.normal(size=500), rng.normal(size=500)
from scipy.stats import pearsonr, spearmanr
check('pearson vs scipy', pe.pearson(a, b), float(pearsonr(a, b)[0]), 1e-12)
check('spearman vs scipy', pe.spearman(a, b),
      float(spearmanr(a, b).statistic), 1e-12)
e = pe.error_metrics(a, b)
check('MAE vs numpy', e['mae'], float(np.mean(np.abs(a - b))), 1e-12)
check('RMSE vs numpy', e['rmse'], float(np.sqrt(np.mean((a - b) ** 2))), 1e-12)
check('bias vs numpy', e['bias'], float(np.mean(b - a)), 1e-12)
check('MAE kcal = MAE * 1.3642', e['mae_kcal'], e['mae'] * pe.KCAL_PER_PAFF, 1e-12)
# a perfect predictor
check('r of y against itself', pe.pearson(a, a), 1.0, 1e-12)
check('MAE of y against itself', pe.error_metrics(a, a)['mae'], 0.0, 1e-12)

print('\n' + '=' * 96)
print('3. THE COMBINER -- properties that must hold exactly')
print('=' * 96)
n, K = 4000, 3
y = rng.normal(6.0, 1.5, n)
off_true = np.array([0.0, 0.40, -0.25])            # planted offsets
X = y[:, None] + off_true + rng.normal(0, 1.0, (n, K))
nv = 2000
Xv, yv, Xt, yt = X[:nv], y[:nv], X[nv:], y[nv:]

rec = pe.fit_offsets(Xv, yv)
for k in range(K):
    check(f'recovered planted offset {k}', float(rec[k]), float(off_true[k]),
          0.06, 'noise-limited')

dm = pe.debiased_mean(Xv, yv, Xt)
raw = Xt.mean(1)
check('de-biased mean and raw mean have IDENTICAL r',
      pe.pearson(yt, dm), pe.pearson(yt, raw), 1e-12,
      'shifting each column then averaging = averaging then shifting')
check('de-biasing removes the bias', pe.error_metrics(yt, dm)['bias'], 0.0, 0.05)
check('raw mean keeps it', pe.error_metrics(yt, raw)['bias'],
      float(off_true.mean()), 0.05)
check('de-biased MAE <= raw MAE (as a difference)',
      pe.error_metrics(yt, dm)['mae'] - pe.error_metrics(yt, raw)['mae'],
      -0.028, 0.03)
# calibration must not move Pearson
cal, ca, cb = pe.calibrate(pe.debiased_mean(Xv, yv, Xv), yv, dm)
check('calibration preserves r', pe.pearson(yt, cal), pe.pearson(yt, dm), 1e-12)
vm, va, vb = pe.variance_match(pe.debiased_mean(Xv, yv, Xv), yv, dm)
check('variance matching preserves r', pe.pearson(yt, vm), pe.pearson(yt, dm),
      1e-12)
check('variance matching gives spread 1', pe.error_metrics(yt, vm)['spread_ratio'],
      1.0, 0.05)

print('\n' + '=' * 96)
print('3b. PARTIAL COVERAGE -- a model that only covers some rows')
print('=' * 96)
# 4th model present on 60% of rows only; missing entries are NaN, not 0.
cov = rng.random(n) < 0.6
x4 = np.full(n, np.nan)
x4[cov] = y[cov] + 0.7 + rng.normal(0, 1.0, cov.sum())   # planted offset +0.7
X4 = np.column_stack([X, x4])
X4v, X4t = X4[:nv], X4[nv:]

off4 = pe.fit_offsets(X4v, yv)
check('offset of the partial model, from its own rows',
      float(off4[3]), 0.7, 0.08, 'nanmean skips the missing rows')
for k in range(K):
    check(f'offsets of the full models unchanged by the partial one {k}',
          float(off4[k]), float(rec[k]), 1e-12)

dm4 = pe.debiased_mean(X4v, yv, X4t)
covt = cov[nv:]
check('no NaN leaks into the output', float(np.isnan(dm4).sum()), 0.0, 0)
check('rows without the 4th model are unchanged',
      float(np.abs(dm4[~covt] - pe.debiased_mean(Xv, yv, Xt)[~covt]).max()),
      0.0, 1e-12, 'same 3 models averaged')
check('rows WITH it do change', float(np.abs(
      dm4[covt] - pe.debiased_mean(Xv, yv, Xt)[covt]).mean()), 0.19, 0.10)
check('partial coverage improves r overall',
      pe.pearson(yt, dm4) - pe.pearson(yt, pe.debiased_mean(Xv, yv, Xt)),
      0.012, 0.012)
# same offset computed with zeros instead of NaN, for comparison
x4z = np.nan_to_num(x4, nan=0.0)
offz = (np.column_stack([X, x4z])[:nv] - yv[:, None]).mean(0)
check('zero-fill shifts the offset by (1-coverage)*mean(y)', float(offz[3]),
      0.6 * 0.7 + 0.4 * (-float(np.mean(yv))), 0.15)

print('\n' + '=' * 96)
print('4. THE AVERAGING FORMULA -- closed form vs Monte Carlo')
print('=' * 96)
print('  r_avg = r1 / sqrt( r1^2 + f (1 - r1^2) ),   f = (1 + (K-1) rho) / K')
print(f'  {"K":>3}{"rho":>7}{"sigma_e":>9}{"f":>9}{"r1 (sim)":>11}'
      f'{"r_avg formula":>15}{"r_avg sim":>12}')
for K_, rho_, se in ((3, 0.0, 1.0), (3, 0.5, 1.0), (3, 0.9, 1.0),
                     (5, 0.3, 2.0), (2, 0.6, 0.5), (10, 0.2, 1.5)):
    N = 400000
    yy = rng.normal(size=N)
    # errors with exact equicorrelation rho_
    common = rng.normal(size=N)
    indep = rng.normal(size=(N, K_))
    err = (np.sqrt(rho_) * common[:, None]
           + np.sqrt(1 - rho_) * indep) * se
    Zs = yy[:, None] + err
    r1 = float(np.mean([pe.pearson(yy, Zs[:, k]) for k in range(K_)]))
    f = (1 + (K_ - 1) * rho_) / K_
    pred = r1 / np.sqrt(r1 ** 2 + f * (1 - r1 ** 2))
    sim = pe.pearson(yy, Zs.mean(1))
    ok = abs(pred - sim) < 3e-3
    if not ok:
        FAIL.append(f'averaging formula K={K_} rho={rho_}')
    print(f'  {K_:>3}{rho_:>7.1f}{se:>9.1f}{f:>9.4f}{r1:>11.4f}'
          f'{pred:>15.4f}{sim:>12.4f}   {"PASS" if ok else "FAIL"}')

print('\n' + '=' * 96)
print('5. RIDGE -- closed form vs sklearn, and the alpha -> 0 limit')
print('=' * 96)
from sklearn.linear_model import Ridge
Zc = Xv - Xv.mean(0)
yc = yv - yv.mean()
for alpha in (0.1, 1.0, 10.0, 100.0):
    w_closed = np.linalg.solve(Zc.T @ Zc + alpha * np.eye(K), Zc.T @ yc)
    w_sk = Ridge(alpha=alpha).fit(Xv, yv).coef_
    check(f'ridge w, alpha={alpha:g}', float(np.abs(w_closed - w_sk).max()),
          0.0, 1e-10)
w0 = np.linalg.lstsq(np.column_stack([Xv, np.ones(nv)]), yv, rcond=None)[0][:K]
w_small = np.linalg.solve(Zc.T @ Zc + 1e-9 * np.eye(K), Zc.T @ yc)
check('alpha -> 0 recovers OLS', float(np.abs(w0 - w_small).max()), 0.0, 1e-6)

print('\n' + '=' * 96)
print('6. BOOTSTRAP -- calibration on synthetic data with a known true r')
print('=' * 96)
# 300 assays, 4 rows each, prediction with a known population correlation
cov = 0
for trial in range(200):
    rr = np.random.default_rng(1000 + trial)
    assay = np.repeat(np.arange(300), 4)
    yy = rr.normal(size=1200)
    pp = 0.5 * yy + np.sqrt(1 - 0.25) * rr.normal(size=1200)
    ci = pe.assay_bootstrap(yy, pp, assay, n=400, seed=trial)
    lo = ci['mean'] - (ci['mean'] - ci['lo'])
    if ci['lo'] <= 0.5 <= ci['hi']:
        cov += 1
print(f'  95% interval covered the true r=0.5 in {cov}/200 trials '
      f'({cov/2:.0f}%)  -- nominal 95%')
if not (88 <= cov / 2 <= 99):
    FAIL.append('bootstrap coverage')
print(f'  [{"PASS" if 88 <= cov/2 <= 99 else "FAIL"}] coverage within [88, 99]%')

print('\n' + '=' * 96)
print(f'{len(FAIL)} FAILURES' if FAIL else 'ALL TESTS PASSED')
if FAIL:
    for f in FAIL:
        print('   ', f)
print('=' * 96)
sys.exit(1 if FAIL else 0)

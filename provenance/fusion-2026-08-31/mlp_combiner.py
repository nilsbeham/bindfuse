#!/usr/bin/env python3
"""METHOD 3 -- an MLP per model-availability group, in place of method 2's
least-squares fit.

    canonical rows      MLP_A(gems, boltz_lig, boltz_res, plm) -> pAff
    non-canonical rows  MLP_B(gems, boltz_lig, boltz_res)      -> pAff

Same groups, same inputs and same fit/score halves as `run_analysis.py leastsq`,
so the comparison isolates the linear-to-nonlinear step.  Inputs are the raw
pAff scores, centred on their validation means; the output is pAff.

Hyperparameters are drawn at random rather than from a grid, following Bergstra
& Bengio, JMLR 13 (2012) 281-305: neural-net hyperparameter surfaces have low
effective dimensionality, so at equal budget random draws cover the axes that
matter better than a grid.  Learning rate is in the search space for the same
reason.  Each draw is scored by assay-grouped k-fold cross-validation inside
the validation half; test rows are not read during selection.

Three stages, deliberately separate, so the search cannot read test:

    tools/mlp_combiner.py search   random search on VALIDATION; writes the
                                   chosen configs to data/mlp_configs.json
    tools/mlp_combiner.py score    refits those configs and reads test ONCE
    tools/mlp_combiner.py diagnose why method 3 scores as it does; validation only
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import peptide_ensemble as pe   # noqa: E402

R = pe.pearson
SPACE = dict(units=(2, 32), alpha=(1e-4, 1e1), lr=(1e-4, 1e-2))


def hdr(t):
    print('\n' + '=' * 78 + f'\n{t}\n' + '=' * 78)


def draw(rng, n):
    """n hyperparameter settings, log-uniform on every axis."""
    out = []
    for _ in range(n):
        lo, hi = SPACE['units']
        u = int(round(np.exp(rng.uniform(np.log(lo), np.log(hi)))))
        a = float(np.exp(rng.uniform(*np.log(SPACE['alpha']))))
        l = float(np.exp(rng.uniform(*np.log(SPACE['lr']))))
        out.append(dict(units=u, alpha=a, lr=l))
    return out


def net(cfg, seed):
    from sklearn.neural_network import MLPRegressor
    return MLPRegressor(hidden_layer_sizes=(cfg['units'],), activation='relu',
                        solver='adam', alpha=cfg['alpha'],
                        learning_rate_init=cfg['lr'], max_iter=2000,
                        early_stopping=True, n_iter_no_change=20,
                        validation_fraction=0.1, random_state=seed)


def fit_predict(Xtr, ytr, Xte, cfg, seeds):
    """Mean prediction of `seeds` independently initialised nets.

    Inputs AND the target are centred on their training means, and the target
    mean is added back afterwards, so the net only has to learn deviations from
    the group's mean pAff.  Without this the output level has to come out of the
    net's own output bias, which strong weight decay and a low learning rate can
    prevent it from reaching: the predictions then keep their ordering (Pearson
    r inside the group is unaffected) but sit at the wrong absolute level, and
    pooling the two groups destroys the pooled correlation.
    """
    cx, cy = Xtr.mean(0), ytr.mean()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return cy + np.mean([net(cfg, s).fit(Xtr - cx, ytr - cy).predict(Xte - cx)
                             for s in seeds], axis=0)


def grouped_early_stop(Xtr, ytr, Xte, cfg, seed, groups, patience=20,
                       max_epochs=400, inner=0.15):
    """As `fit_predict`, but early stopping watches an ASSAY-GROUPED inner split.

    sklearn's own `early_stopping` holds out a random fraction, so rows from one
    assay land on both sides of it.  This variant splits by assay instead and is
    used by `cmd_diagnose` to measure whether that matters.
    """
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.neural_network import MLPRegressor
    tr, va = next(GroupShuffleSplit(1, test_size=inner, random_state=seed)
                  .split(Xtr, ytr, groups))
    cx, cy = Xtr[tr].mean(0), ytr[tr].mean()
    m = MLPRegressor(hidden_layer_sizes=(cfg['units'],), alpha=cfg['alpha'],
                     learning_rate_init=cfg['lr'], max_iter=1, warm_start=True,
                     early_stopping=False, random_state=seed)
    best, keep, bad = np.inf, None, 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for _ in range(max_epochs):
            m.fit(Xtr[tr] - cx, ytr[tr] - cy)
            e = float(np.mean((ytr[va] - cy - m.predict(Xtr[va] - cx)) ** 2))
            if e < best - 1e-6:
                best, bad = e, 0
                keep = ([w.copy() for w in m.coefs_]
                        + [b.copy() for b in m.intercepts_])
            else:
                bad += 1
                if bad >= patience:
                    break
        n = len(m.coefs_)
        m.coefs_, m.intercepts_ = keep[:n], keep[n:]
        return cy + m.predict(Xte - cx)


def plain_fit(Xtr, ytr, Xte, cfg, seed, early_stopping):
    """One net, with sklearn's own early stopping switched on or off."""
    from sklearn.neural_network import MLPRegressor
    cx, cy = Xtr.mean(0), ytr.mean()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = MLPRegressor(hidden_layer_sizes=(cfg['units'],), alpha=cfg['alpha'],
                         learning_rate_init=cfg['lr'], max_iter=2000,
                         early_stopping=early_stopping, n_iter_no_change=20,
                         validation_fraction=0.1, random_state=seed)
        return cy + m.fit(Xtr - cx, ytr - cy).predict(Xte - cx)


def cv_score(X, y, groups, cfg, folds, seed):
    """Assay-grouped k-fold Pearson r inside the fitting half."""
    from sklearn.model_selection import GroupKFold
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups=groups):
        p[te] = fit_predict(X[tr], y[tr], X[te], cfg, [seed])
    return R(y, p)


CFG_PATH = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'data', 'mlp_configs.json')

GROUPS = (('canonical', np.array([1, 1, 1, 1], bool)),
          ('non_canonical', np.array([1, 1, 1, 0], bool)))
VARIANTS = ('AS-IS', 'LEAK-FREE')


def cmd_search(a):
    """Random search on the validation half. Test is never loaded."""
    V = pe.load('val')
    FEATS = pe.CORE + ['plm']
    chosen = {}
    for variant in VARIANTS:
        vmask = np.ones(len(V['y']), bool) if variant == 'AS-IS' else ~V['leak']
        Xv, yv = pe.stack_matrix(V, FEATS, mask=vmask)
        av = V['assay'][vmask]
        hdr(f'METHOD 3 -- HYPERPARAMETER SEARCH -- {variant}   '
            f'({vmask.sum()} validation rows; test not read)')
        print(f'  {a.draws} draws per net, log-uniform over units '
              f'{SPACE["units"]}, alpha {SPACE["alpha"]}, lr {SPACE["lr"]}')
        print(f'  each draw scored by {a.folds}-fold assay-grouped CV inside '
              f'validation')
        rng = np.random.default_rng(a.seed)
        for label, cols in GROUPS:
            mv = (~np.isnan(Xv) == cols).all(1)
            X, y, g = Xv[np.ix_(mv, cols)], yv[mv], av[mv]
            print(f'\n  {label}: {mv.sum()} val rows, {len(set(g))} assays, '
                  f'{int(cols.sum())} inputs')
            print(f'    {"draw":>4}{"units":>7}{"alpha":>11}{"lr":>11}'
                  f'{"CV r":>9}')
            cfgs, scores = draw(rng, a.draws), []
            for i, c in enumerate(cfgs):
                sc = cv_score(X, y, g, c, a.folds, a.seed)
                scores.append(sc)
                print(f'    {i:>4}{c["units"]:>7}{c["alpha"]:>11.5f}'
                      f'{c["lr"]:>11.5f}{sc:>9.4f}')
            b = int(np.argmax(scores))
            print(f'    -> draw {b}: units {cfgs[b]["units"]}, alpha '
                  f'{cfgs[b]["alpha"]:.5f}, lr {cfgs[b]["lr"]:.5f}, '
                  f'CV r {scores[b]:.4f}')
            pv = fit_predict(X, y, X, cfgs[b], list(range(a.final_seeds)))
            print(f'    level check on validation: truth mean {y.mean():.3f}, '
                  f'fitted mean {pv.mean():.3f}, in-sample r {R(y, pv):.4f}')
            chosen[f'{variant}|{label}'] = dict(cfg=cfgs[b], cv_r=scores[b],
                                                n_val=int(mv.sum()))
    os.makedirs(os.path.dirname(CFG_PATH), exist_ok=True)
    with open(CFG_PATH, 'w') as fh:
        json.dump(dict(search=vars(a), space={k: list(v) for k, v in
                                             SPACE.items()},
                       chosen=chosen), fh, indent=2)
    print(f'\n  wrote {CFG_PATH}')
    print('  test has not been read. Run `mlp_combiner.py score` to evaluate.')


def cmd_score(a):
    """Refit the configs chosen on validation and read test once."""
    with open(CFG_PATH) as fh:
        saved = json.load(fh)
    V, T = pe.load('val'), pe.load('test')
    FEATS = pe.CORE + ['plm']
    for variant in VARIANTS:
        vmask = np.ones(len(V['y']), bool) if variant == 'AS-IS' else ~V['leak']
        tmask = np.ones(len(T['y']), bool) if variant == 'AS-IS' else ~T['leak']
        Xv, yv = pe.stack_matrix(V, FEATS, mask=vmask)
        Xt, yt = pe.stack_matrix(T, FEATS, mask=tmask)
        hdr(f'METHOD 3 -- MLP PER GROUP -- {variant}   '
            f'(fit {vmask.sum()} val rows -> score {tmask.sum()} test rows)')
        pm, pm_in = np.zeros(len(yt)), np.zeros(len(yv))
        seeds = list(range(saved['search']['final_seeds']))
        for label, cols in GROUPS:
            rec = saved['chosen'][f'{variant}|{label}']
            c = rec['cfg']
            mv = (~np.isnan(Xv) == cols).all(1)
            mt = (~np.isnan(Xt) == cols).all(1)
            X, y = Xv[np.ix_(mv, cols)], yv[mv]
            pm[mt] = fit_predict(X, y, Xt[np.ix_(mt, cols)], c, seeds)
            pm_in[mv] = fit_predict(X, y, X, c, seeds)
            print(f'  {label:<16} units {c["units"]:>3}  alpha '
                  f'{c["alpha"]:.5f}  lr {c["lr"]:.5f}   '
                  f'(val CV r {rec["cv_r"]:.4f})')
            print(f'  {"":<16} level: val truth {y.mean():.3f}, val fit '
                  f'{pm_in[mv].mean():.3f}, test pred {pm[mt].mean():.3f}')

        dm = pe.debiased_mean(Xv, yv, Xt)
        pg = pe.grouped_ols(Xv, yv, Xt)
        S = {k: m[tmask] for k, m in pe.subsets(T).items()}
        print(f'\n  {"combiner":<22}' + ''.join(f'{k:>14}' for k in S))
        print(f'  {"":<22}' + ''.join(f'{"n=" + str(m.sum()):>14}'
                                      for m in S.values()))
        rows = (('method 1  de-biased', dm), ('method 2  two regr.', pg),
                ('method 3  two MLPs', pm))
        for n, q in rows:
            print(f'  {n:<22}' + ''.join(f'{R(yt[m], q[m]):>14.4f}'
                                         for m in S.values()))
        print(f'\n  {"combiner":<22}{"r":>9}{"MAE":>8}{"RMSE":>8}{"bias":>8}'
              f'{"spread":>9}{"MAE kcal":>10}')
        for n, q in rows:
            e = pe.error_metrics(yt, q)
            print(f'  {n:<22}{e["r"]:>9.4f}{e["mae"]:>8.3f}{e["rmse"]:>8.3f}'
                  f'{e["bias"]:>+8.3f}{e["spread_ratio"]:>9.3f}'
                  f'{e["mae_kcal"]:>10.3f}')
        b = pe.assay_bootstrap(yt, pm, T['assay'][tmask], base=dm)
        print(f'  method 3 minus method 1, assay-clustered bootstrap '
              f'({b["n_assays"]} assays): {b["mean"]:+.4f}  '
              f'95% CI [{b["lo"]:+.3f}, {b["hi"]:+.3f}]  '
              f'P(>0) {b["p_positive"]*100:.0f}%')
        print(f'\n  in-sample on the fitting half: '
              f'de-biased {R(yv, pe.debiased_mean(Xv, yv, Xv)):.4f}, '
              f'two regr. {R(yv, pe.grouped_ols(Xv, yv, Xv)):.4f}, '
              f'two MLPs {R(yv, pm_in):.4f}')



def cmd_diagnose(a):
    """Why method 3 scores as it does. Validation only; test is not read.

    Three questions, in order:
      1. is the MLP already behind on honest validation CV, or only on test?
      2. does sklearn's random early-stopping split explain the gap?
      3. how much of the MLP's output is nonlinear at all?
    """
    from sklearn.model_selection import GroupKFold
    with open(CFG_PATH) as fh:
        saved = json.load(fh)
    V = pe.load('val')
    FEATS = pe.CORE + ['plm']
    Xv, yv = pe.stack_matrix(V, FEATS)
    av = V['assay']
    gg = np.array([{k: i for i, k in enumerate(dict.fromkeys(av))}[k]
                   for k in av])
    folds = list(GroupKFold(n_splits=a.folds).split(Xv, yv, groups=gg))
    cfgs = {lab: saved['chosen'][f'AS-IS|{lab}']['cfg'] for lab, _ in GROUPS}

    def cv_mlp(fit):
        p = np.zeros(len(yv))
        for tr, te in folds:
            for lab, cols in GROUPS:
                mtr = tr[(~np.isnan(Xv[tr]) == cols).all(1)]
                mte = te[(~np.isnan(Xv[te]) == cols).all(1)]
                if len(mte) == 0:
                    continue
                p[mte] = fit(Xv[np.ix_(mtr, cols)], yv[mtr],
                             Xv[np.ix_(mte, cols)], cfgs[lab], gg[mtr])
        return p

    hdr('METHOD 3 -- DIAGNOSTICS   (validation only; test not read)')
    p1, p2 = np.zeros(len(yv)), np.zeros(len(yv))
    for tr, te in folds:
        p1[te] = pe.debiased_mean(Xv[tr], yv[tr], Xv[te])
        p2[te] = pe.grouped_ols(Xv[tr], yv[tr], Xv[te])
    p3 = cv_mlp(lambda X, y, Q, c, g: fit_predict(X, y, Q, c, [a.seed]))
    print(f'  1. pooled assay-grouped {a.folds}-fold CV inside validation, '
          f'identical folds')
    for n, q in (('method 1  de-biased mean', p1),
                 ('method 2  two regressions', p2),
                 ('method 3  two MLPs', p3)):
        print(f'       {n:<28}{R(yv, q):>8.4f}')

    print(f'\n  2. does the early-stopping split explain the gap?')
    print(f'       sklearn holds out a RANDOM fraction, so rows from one assay '
          f'sit on both sides')
    for lab, fit in (
            ('random inner split (used by method 3)',
             lambda X, y, Q, c, g: plain_fit(X, y, Q, c, a.seed, True)),
            ('no early stopping, alpha only',
             lambda X, y, Q, c, g: plain_fit(X, y, Q, c, a.seed, False)),
            ('assay-grouped inner split',
             lambda X, y, Q, c, g: grouped_early_stop(X, y, Q, c, a.seed, g))):
        print(f'       {lab:<40}{R(yv, cv_mlp(fit)):>8.4f}')

    print(f'\n  3. how nonlinear is the MLP output?')
    seeds = list(range(saved['search']['final_seeds']))
    pm = np.zeros(len(yv))
    for lab, cols in GROUPS:
        mv = (~np.isnan(Xv) == cols).all(1)
        X = Xv[np.ix_(mv, cols)]
        pm[mv] = fit_predict(X, yv[mv], X, cfgs[lab], seeds)
        A = np.column_stack([np.ones(mv.sum()), X])
        lin = A @ np.linalg.lstsq(A, pm[mv], rcond=None)[0]
        print(f'       {lab}: R2 of a LINEAR map of its own inputs onto the '
              f'MLP output {R(pm[mv], lin) ** 2:.4f}')
    print(f'       r(MLP, two regressions) {R(pm, pe.grouped_ols(Xv, yv, Xv)):.4f}'
          f'   r(MLP, de-biased mean) '
          f'{R(pm, pe.debiased_mean(Xv, yv, Xv)):.4f}')


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('stage', choices=('search', 'score', 'diagnose'))
    ap.add_argument('--draws', type=int, default=20)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--final-seeds', type=int, default=5)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    {'search': cmd_search, 'score': cmd_score,
     'diagnose': cmd_diagnose}[a.stage](a)


if __name__ == '__main__':
    sys.exit(main())

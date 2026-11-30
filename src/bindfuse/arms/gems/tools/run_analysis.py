#!/usr/bin/env python3
"""Every reported number for the peptide-affinity ensemble, one entry point.

    tools/run_analysis.py units       unit conversions + the label-agreement check
    tools/run_analysis.py inventory   rank + select each architecture on validation
    tools/run_analysis.py zeroshot    pre- vs post-fine-tuning, same rows
    tools/run_analysis.py subsets     per-subset breakdown (linear/cyclic/...)
    tools/run_analysis.py leastsq     method 2: two least-squares fits on val
    tools/run_analysis.py leaks       leak audit, cyclic vs linear
    tools/run_analysis.py crosscheck  leave-one-model-out + prediction correlations
    tools/run_analysis.py math        the arithmetic behind the combiners
    tools/run_analysis.py all         everything above

Selection rule: checkpoints, arms and combiners are chosen on the validation
half.  Quantities refit on the rows they are scored on are labelled post-hoc.
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# peptide_ensemble.py is published at the repository root, in fusion/, not inside
# this package: it is the combiner, and this module is run with fusion/ on sys.path.
import peptide_ensemble as pe   # noqa: E402

R = pe.pearson


def hdr(t):
    print('\n' + '=' * 78 + f'\n{t}\n' + '=' * 78)


# ------------------------------------------------------------------- units
def cmd_units(_):
    hdr('UNITS')
    print(pe.__doc__.split('\nUNITS\n')[1]
          .split('SCALE OF A COMBINED PREDICTION')[0].rstrip('- \n'))
    print('\n  ladder')
    for nm, m in (('1 pM', 1e-12), ('1 nM', 1e-9), ('1 uM', 1e-6),
                  ('1 mM', 1e-3)):
        p = pe.molar_to_paff(m)
        print(f'    {nm:<6} = {m:.0e} M -> pAff {p:>5.1f} -> dG '
              f'{pe.paff_to_dg(p):>7.2f} kcal/mol  {pe.paff_to_dg(p, units="kJ"):>7.2f} kJ/mol')
    print(f'\n  1 pAff unit = {pe.KCAL_PER_PAFF:.4f} kcal/mol = '
          f'{pe.KJ_PER_PAFF:.4f} kJ/mol   at {pe.T_STANDARD} K')
    for half in ('val', 'test'):
        a = pe.verify_label_agreement(half)
        print(f'\n  label agreement, {half} (n={a["n"]}): '
              + ', '.join(f'{k}={v:.1e}' for k, v in a.items() if k != 'n'))
    print('  ~5e-5 is the Ankh files rounding pAff to 4 dp; a wrong conversion')
    print('  would disagree by whole units.')

    D = pe.load('test')
    print('\n  measurement types in the test half '
          '(dG is rigorous only for Kd, approximate for Ki):')
    import collections
    c = collections.Counter(D['mtype'])
    for k, v in c.most_common():
        print(f'    {k:<8}{v:>5}  {v/len(D["mtype"]):>6.1%}')


# --------------------------------------------------------------- inventory
def cmd_inventory(_):
    hdr('1. BOLTZ-2 VANILLA (LIGAND-ENCODED) HEAD, FINE-TUNED')
    rank = []
    for f in sorted(glob.glob(f'{pe.BOLTZ}/ckpt_run2/validation_predictions/*.csv')):
        ep = int(f.rsplit('_', 1)[1].split('.')[0])
        rows = list(csv.DictReader(open(f)))
        rank.append((ep, R(pe.boltz_to_paff([float(x['affinity_target']) for x in rows]),
                           pe.boltz_to_paff([float(x['affinity_pred']) for x in rows]))))
    rank.sort(key=lambda t: -t[1])
    for ep, v in rank[:5]:
        print(f'   epoch {ep:<4} val r {v:+.4f}' + ('   <== best on val' if ep == rank[0][0] else ''))
    print('   epochs with a test scoring on disk: [4, 40]')

    hdr('2. BOLTZ-2 RESIDUE-RESIDUE ENCODING, FINE-TUNED')
    me = list(csv.DictReader(open(os.path.join(
        os.path.dirname(pe.RES_VAL), 'val_metrics_by_epoch.csv'))))
    for x in sorted(me, key=lambda x: -float(x['r']))[:5]:
        print(f'   epoch {x["epoch"]:<4} val r {float(x["r"]):+.4f}')
    print('   epochs with a test scoring on disk: [13, 50] -> epoch 13 is both')

    hdr('3. PLM ARMS (canonical peptides only)')
    pv = list(csv.DictReader(open(f'{pe.PLM_DIR}/plm_val_all_arms.csv')))
    pt = list(csv.DictReader(open(f'{pe.PLM_DIR}/plm_test_all_arms.csv')))
    arms = [c for c in pv[0]
            if c not in ('dataset_row_id', 'assay_id', 'pAff', 'mw', 'pep_len')]
    yv = np.array([float(x['pAff']) for x in pv])
    yt = np.array([float(x['pAff']) for x in pt])
    rk = sorted(((a, R(yv, np.array([float(x[a]) for x in pv]))) for a in arms),
                key=lambda t: -t[1])
    for a, v in rk:
        tr = R(yt, np.array([float(x[a]) for x in pt])) if a in pt[0] else float('nan')
        print(f'   {a:<20} val r {v:+.4f}   test r {tr:+.4f}'
              + ('   <== best on val' if a == rk[0][0] else ''))

    hdr('4. GEMS18d (pretrain fold 2 -> v2 fine-tune, 5 seeds)')
    gv = list(csv.DictReader(open(f'{pe.ROOT}/data/cv/v2_val_predictions.csv')))
    gt = list(csv.DictReader(open(f'{pe.ROOT}/data/cv/v2_test_predictions.csv')))
    yv = np.array([float(x['true']) for x in gv])
    yt = np.array([float(x['true']) for x in gt])
    rk = sorted((([c for c in gv[0] if c.startswith('seed')] + ['ensemble']).index(c) and c or c,
                 R(yv, np.array([float(x[c]) for x in gv])))
                for c in [c for c in gv[0] if c.startswith('seed')] + ['ensemble'])
    rk = sorted(rk, key=lambda t: -t[1])
    for c, v in rk:
        print(f'   {c:<20} val r {v:+.4f}   test r '
              f'{R(yt, np.array([float(x[c]) for x in gt])):+.4f}')
    best = [t for t in rk if t[0] != 'ensemble'][0][0]
    print(f'   best single seed on val: {best}')

    hdr('5. ROW COVERAGE')
    for half in ('val', 'test'):
        D = pe.load(half)
        print(f'   {half:<5} all-three arena n={len(D["y"]):<5} '
              f'canonical(+PLM) n={D["has_plm"].sum():<5} '
              f'leak-flagged n={D["leak"].sum()}')


# ---------------------------------------------------------------- zeroshot
def cmd_zeroshot(_):
    hdr('ZERO-SHOT vs FINE-TUNED (identical rows, pAff scale)')
    for half in ('val', 'test'):
        D = pe.load(half)
        y = D['y']
        print(f'\n  {half.upper()}  n={len(y)}')
        print(f'  {"model":<34}{"r":>9}{"MAE":>8}{"spread":>9}')
        for k in pe.CORE:
            z = D['zeroshot'][k]
            if z is not None:
                print(f'  {k + "  ZERO-SHOT":<34}{R(y, z):>9.4f}'
                      f'{np.abs(y-z).mean():>8.3f}{z.std():>9.3f}')
        for k in pe.CORE:
            p = D['X'][k]
            print(f'  {k + "  fine-tuned":<34}{R(y, p):>9.4f}'
                  f'{np.abs(y-p).mean():>8.3f}{p.std():>9.3f}')
        for tag, src in (('3-model average, ZERO-SHOT', 'zeroshot'),
                         ('3-model average, fine-tuned', 'X')):
            cols = [D[src][k] for k in pe.CORE]
            if any(c is None for c in cols):
                continue
            M = np.column_stack(cols)
            print(f'  {tag:<34}{R(y, ((M - M.mean(0)) / M.std(0)).mean(1)):>9.4f}')


# ----------------------------------------------------------------- subsets
def cmd_subsets(_):
    V, T = pe.load('val'), pe.load('test')
    for variant, vmask, tmask in (
            ('AS-IS', np.ones(len(V['y']), bool), np.ones(len(T['y']), bool)),
            ('LEAK-FREE', ~V['leak'], ~T['leak'])):
        FEATS = pe.CORE + ['plm']     # the PLM contributes where it exists
        Xv, yv = pe.stack_matrix(V, FEATS, mask=vmask)
        Xt, yt = pe.stack_matrix(T, FEATS, mask=tmask)
        S = {k: m[tmask] for k, m in pe.subsets(T).items()}
        hdr(f'SUBSET BREAKDOWN -- {variant}   '
            f'(fit {vmask.sum()} val rows -> score {tmask.sum()} test rows)')
        print(f'  {"model":<16}' + ''.join(f'{k:>16}' for k in S))
        print(f'  {"":<16}' + ''.join(f'{"n=" + str(m.sum()):>16}'
                                      for m in S.values()))
        pl = T['has_plm'][tmask]
        for j, k in enumerate(FEATS):
            av = pl if k == 'plm' else np.ones(len(yt), bool)
            print(f'  {k:<16}' + ''.join(
                f'{R(yt[m & av], Xt[m & av, j]):>16.4f}'
                if (m & av).sum() >= 15 else f'{"-":>16}' for m in S.values()))
        print('  ' + '-' * (16 + 16 * len(S)))
        p = pe.combine(Xv, yv, Xt, 'debiased_mean')
        p2 = pe.combine(Xv, yv, Xt, 'grouped_ols')
        print(f'  {"1 DE-BIASED MEAN":<16}' + ''.join(f'{R(yt[m], p[m]):>16.4f}'
                                                      for m in S.values()))
        print(f'  {"2 TWO REGR.":<16}' + ''.join(f'{R(yt[m], p2[m]):>16.4f}'
                                                 for m in S.values()))
        print(f'  {"MW control":<16}' + ''.join(
            f'{R(yt[m], -T["mw"][tmask][m]):>16.4f}' for m in S.values()))

        off = pe.fit_offsets(Xv, yv)
        print(f'\n  offsets measured on validation (pAff): '
              + ', '.join(f'{n} {v:+.4f}' for n, v in zip(FEATS, off)))
        print(f'  models available per row: '
              f'{(pl).sum()} rows have 4, {(~pl).sum()} rows have 3')
        print(f'\n  {"model":<30}{"r":>9}{"MAE":>8}{"RMSE":>8}{"bias":>8}'
              f'{"spread":>9}{"MAE kcal":>10}')
        dm = pe.debiased_mean(Xv, yv, Xt)
        rows = [(k, Xt[:, j]) for j, k in enumerate(pe.CORE)]
        rows += [('method 1  de-biased mean', dm),
                 ('method 2  two regressions', p2)]
        for name, q in rows:
            e = pe.error_metrics(yt, q)
            print(f'  {name:<30}{e["r"]:>9.4f}{e["mae"]:>8.3f}{e["rmse"]:>8.3f}'
                  f'{e["bias"]:>+8.3f}{e["spread_ratio"]:>9.3f}'
                  f'{e["mae_kcal"]:>10.3f}')
        b = pe.assay_bootstrap(yt, dm, T['assay'][tmask],
                               base=Xt[:, int(np.argmax(
                                   [R(yt, Xt[:, j]) for j in range(len(pe.CORE))]))])
        print(f'\n  de-biased mean vs the best single model, assay-clustered '
              f'bootstrap ({b["n_assays"]} assays):')
        print(f'    delta r {b["mean"]:+.4f}  95% CI [{b["lo"]:+.3f}, '
              f'{b["hi"]:+.3f}]  P(>0) {b["p_positive"]*100:.0f}%')


# ------------------------------------------------------------------ method 2
def cmd_leastsq(_):
    """Least squares fitted on validation, applied to test."""
    V, T = pe.load('val'), pe.load('test')
    FEATS = pe.CORE + ['plm']
    for variant, vmask, tmask in (
            ('AS-IS', np.ones(len(V['y']), bool), np.ones(len(T['y']), bool)),
            ('LEAK-FREE', ~V['leak'], ~T['leak'])):
        Xv, yv = pe.stack_matrix(V, FEATS, mask=vmask)
        Xt, yt = pe.stack_matrix(T, FEATS, mask=tmask)
        hdr(f'METHOD 2 -- LEAST SQUARES -- {variant}   '
            f'(fit {vmask.sum()} val rows -> score {tmask.sum()} test rows)')

        # ---- the fitted parameters
        rep = []
        pg = pe.grouped_ols(Xv, yv, Xt, report=rep)
        print(f'\n  grouped_ols -- one regression per availability group')
        for pat, nv, nt, beta, borrowed in rep:
            names = [f for f, c in zip(FEATS, pat) if c]
            lab = 'canonical (all 4 models)' if all(pat) else \
                  'non-canonical (no plm)'
            print(f'    {lab:<28} fit {nv:>4} val -> {nt:>4} test'
                  + ('   [borrowed rows]' if borrowed else ''))
            print(f'      {"intercept":<12}{beta[0]:>+9.4f}')
            for n, b in zip(names, beta[1:]):
                print(f'      {n:<12}{b:>+9.4f}')
            print(f'      {"weight sum":<12}{beta[1:].sum():>+9.4f}')

        # ---- test, read once
        dm = pe.debiased_mean(Xv, yv, Xt)
        S = {k: m[tmask] for k, m in pe.subsets(T).items()}
        print(f'\n  {"combiner":<22}' + ''.join(f'{k:>14}' for k in S))
        print(f'  {"":<22}' + ''.join(f'{"n=" + str(m.sum()):>14}'
                                      for m in S.values()))
        for name, q in (('method 1  de-biased', dm),
                        ('method 2  two regr.', pg)):
            print(f'  {name:<22}' + ''.join(f'{R(yt[m], q[m]):>14.4f}'
                                            for m in S.values()))
        print(f'\n  {"combiner":<22}{"r":>9}{"MAE":>8}{"RMSE":>8}{"bias":>8}'
              f'{"spread":>9}{"MAE kcal":>10}')
        for name, q in (('method 1  de-biased', dm),
                        ('method 2  two regr.', pg)):
            e = pe.error_metrics(yt, q)
            print(f'  {name:<22}{e["r"]:>9.4f}{e["mae"]:>8.3f}{e["rmse"]:>8.3f}'
                  f'{e["bias"]:>+8.3f}{e["spread_ratio"]:>9.3f}'
                  f'{e["mae_kcal"]:>10.3f}')

        for name, q in (('two regressions', pg),):
            b = pe.assay_bootstrap(yt, q, T['assay'][tmask], base=dm)
            print(f'  {name} minus method 1, assay-clustered bootstrap '
                  f'({b["n_assays"]} assays): {b["mean"]:+.4f}  '
                  f'95% CI [{b["lo"]:+.3f}, {b["hi"]:+.3f}]  '
                  f'P(>0) {b["p_positive"]*100:.0f}%')

        # ---- diagnostics
        print(f'\n  WHY IT LOSES')
        pgv = pe.grouped_ols(Xv, yv, Xv)
        dmv = pe.debiased_mean(Xv, yv, Xv)
        print(f'    a) least squares wins WHERE IT IS FITTED, and only there')
        print(f'       {"":<22}{"val (in-sample)":>17}{"test":>10}')
        print(f'       {"de-biased mean":<22}{R(yv, dmv):>17.4f}{R(yt, dm):>10.4f}')
        print(f'       {"two regressions":<22}{R(yv, pgv):>17.4f}{R(yt, pg):>10.4f}')
        print(f'       {"refit on test (post-hoc ceiling, informs nothing)":<50}'
              f'{R(yt, pe.grouped_ols(Xt, yt, Xt)):>9.4f}')

        print(f'\n    b) the group intercepts copy a val/test difference')
        can, canv = T['has_plm'][tmask], V['has_plm'][vmask]
        print(f'       {"":<22}{"canonical":>11}{"non-canon":>11}{"gap":>8}')
        print(f'       {"truth, test":<22}{yt[can].mean():>11.3f}'
              f'{yt[~can].mean():>11.3f}{yt[~can].mean() - yt[can].mean():>+8.3f}')
        print(f'       {"truth, val":<22}{yv[canv].mean():>11.3f}'
              f'{yv[~canv].mean():>11.3f}{yv[~canv].mean() - yv[canv].mean():>+8.3f}')
        for n, q in (('de-biased mean', dm), ('two regressions', pg)):
            print(f'       {n:<22}{q[can].mean():>11.3f}{q[~can].mean():>11.3f}'
                  f'{q[~can].mean() - q[can].mean():>+8.3f}')

        def placed(q):
            q = q.copy()
            for m in (can, ~can):
                q[m] += yt[m].mean() - q[m].mean()
            return q
        print(f'       with the two group levels set to truth (post-hoc): '
              f'de-biased {R(yt, placed(dm)):.4f}, '
              f'two regressions {R(yt, placed(pg)):.4f}')

        print(f'\n    c) the weights are not identified '
              f'(assay-clustered bootstrap of the val fit)')
        pv = ~np.isnan(Xv)
        for pat, nv, nt, beta, _ in rep:
            cols = np.array(pat, bool)
            mv2 = (pv == cols).all(1)
            mu, sd, na = pe.ols_coef_bootstrap(
                Xv[np.ix_(mv2, cols)], yv[mv2], V['assay'][vmask][mv2])
            lab = 'canonical' if all(pat) else 'non-canonical'
            print(f'       {lab} (n={mv2.sum()}, {na} assays)')
            for n, m_, s_ in zip(['intercept']
                                 + [f for f, c in zip(FEATS, pat) if c], mu, sd):
                flag = '  <-- overlaps 0' if abs(m_) < 2 * s_ else ''
                print(f'         {n:<12}{m_:>+9.4f} +- {s_:.4f}{flag}')

        print(f'\n    d) per-model quality shifts between the halves')
        print(f'       {"model":<12}{"val r":>9}{"test r":>9}{"shift":>9}')
        for j, k in enumerate(FEATS):
            av, at = ~np.isnan(Xv[:, j]), ~np.isnan(Xt[:, j])
            rv, rt = R(yv[av], Xv[av, j]), R(yt[at], Xt[at, j])
            print(f'       {k:<12}{rv:>9.4f}{rt:>9.4f}{rt - rv:>+9.4f}')


# ------------------------------------------------------------------- leaks
def cmd_leaks(_):
    hdr('LEAK AUDIT -- cyclic vs linear')
    ann = {}
    for f in ('eval1_canonical.csv', 'eval2_ncaa.csv'):
        for x in csv.DictReader(open(f'{pe.EVAL_DIR}/{f}')):
            ann[x['dataset_row_id']] = x
    tr = {}
    for f in ('train_residue.csv', 'train_smiles.csv', 'train_canonical_plm.csv'):
        for x in csv.DictReader(open(f'{pe.EVAL_DIR}/{f}')):
            tr.setdefault(x['dataset_row_id'], x)
    test = pe._rd(pe.RES_TEST, 'sample_id')
    val = pe._rd(pe.RES_VAL, 'sample_id')
    T_pep = {x['peptide_seq'] for x in tr.values() if x['peptide_seq']}
    T_smi = {x['peptide_smiles'] for x in tr.values() if x['peptide_smiles']}
    T_rec = {x['receptor_id'] for x in tr.values() if x['receptor_id']}
    T_clu = {x.get('seq_cluster_90') for x in tr.values()}
    T_as = {x['assay_id'] for x in tr.values()}
    vids = [i for i in val if i in ann]
    V_pep = {ann[i]['peptide_seq'] for i in vids}
    V_clu = {ann[i].get('seq_cluster_90') for i in vids}
    ids = [i for i in test if i in ann]
    grp = [('CYCLIC', [i for i in ids if ann[i]['cyclic_flag'] == 'Cyclic']),
           ('LINEAR', [i for i in ids if ann[i]['cyclic_flag'] == 'Linear'])]
    checks = [('row id in TRAIN', lambda a: a['dataset_row_id'] in tr),
              ('peptide_seq in TRAIN', lambda a: a['peptide_seq'] in T_pep),
              ('peptide_smiles in TRAIN',
               lambda a: bool(a['peptide_smiles']) and a['peptide_smiles'] in T_smi),
              ('receptor_id in TRAIN', lambda a: a['receptor_id'] in T_rec),
              ('seq_cluster_90 in TRAIN', lambda a: a.get('seq_cluster_90') in T_clu),
              ('assay_id in TRAIN', lambda a: a['assay_id'] in T_as),
              ('peptide_seq in VAL', lambda a: a['peptide_seq'] in V_pep),
              ('seq_cluster_90 in VAL', lambda a: a.get('seq_cluster_90') in V_clu)]
    print(f'  {"channel":<28}' + ''.join(f'{g:>22}' for g, _ in grp))
    for name, fn in checks:
        line = f'  {name:<28}'
        for _, gi in grp:
            n = sum(1 for i in gi if fn(ann[i]))
            line += f'{n:>10} / {len(gi):<4}{n/len(gi):>6.1%}'
        print(line)
    line = f'  {"receptor-cluster leak flag":<28}'
    for _, gi in grp:
        n = sum(1 for i in gi if test[i]['val_cluster_shared'] != '0')
        line += f'{n:>10} / {len(gi):<4}{n/len(gi):>6.1%}'
    print(line)
    for g, gi in grp:
        print(f'  {g}: {len({ann[i]["assay_id"] for i in gi})} assays, '
              f'{len({ann[i]["receptor_id"] for i in gi})} receptors, '
              f'{len({ann[i]["peptide_seq"] for i in gi})} distinct peptides')


# ------------------------------------------------------------- crosscheck
def cmd_crosscheck(_):
    """Leave-one-model-out on method 1, and how far apart the combiners are."""
    import itertools
    V, T = pe.load('val'), pe.load('test')
    FEATS = pe.CORE + ['plm']
    Xv, yv = pe.stack_matrix(V, FEATS)
    Xt, yt = pe.stack_matrix(T, FEATS)
    full = pe.debiased_mean(Xv, yv, Xt)

    hdr('LEAVE-ONE-MODEL-OUT -- method 1, fitted on val, scored once on test')
    print(f'  {"models":<40}{"n":>6}{"test r":>10}{"delta":>9}')
    print(f'  {"all four":<40}{len(yt):>6}{R(yt, full):>10.4f}{"":>9}')
    for j, k in enumerate(FEATS):
        keep = [i for i in range(len(FEATS)) if i != j]
        p = pe.debiased_mean(Xv[:, keep], yv, Xt[:, keep])
        m = ~np.isnan(p)
        print(f'  {"drop " + k:<40}{m.sum():>6}{R(yt[m], p[m]):>10.4f}'
              f'{R(yt[m], p[m]) - R(yt, full):>+9.4f}')

    hdr('EVERY SUBSET OF THE FOUR MODELS -- method 1')
    rows = []
    for size in range(1, len(FEATS) + 1):
        for cols in itertools.combinations(range(len(FEATS)), size):
            p = pe.debiased_mean(Xv[:, list(cols)], yv, Xt[:, list(cols)])
            m = ~np.isnan(p)
            rows.append(('+'.join(FEATS[c] for c in cols), int(m.sum()),
                         R(yt[m], p[m])))
    print(f'  {"models":<40}{"n":>6}{"test r":>10}')
    for n, nn, r in sorted(rows, key=lambda t: -t[2]):
        print(f'  {n:<40}{nn:>6}{r:>10.4f}')

    hdr('PAIRED BOOTSTRAP -- method 1 against each component, its own rows')
    for j, k in enumerate(FEATS):
        m = ~np.isnan(Xt[:, j])
        b = pe.assay_bootstrap(yt[m], full[m], T['assay'][m], base=Xt[m, j])
        print(f'  vs {k:<12} n={m.sum():>4}  {b["mean"]:+.4f}  '
              f'95% CI [{b["lo"]:+.3f}, {b["hi"]:+.3f}]  '
              f'P(>0) {b["p_positive"]*100:.0f}%  ({b["n_assays"]} assays)')

    hdr('INTER-MODEL AND INTER-COMBINER PREDICTION CORRELATIONS')
    for half, D in (('val', V), ('test', T)):
        M = np.column_stack([D['X'][k] for k in FEATS])
        m = ~np.isnan(M).any(1)
        C = np.corrcoef(M[m].T)
        print(f'\n  {half} (canonical rows, n={m.sum()})')
        print(f'  {"":<12}' + ''.join(f'{k:>12}' for k in FEATS))
        for i, k in enumerate(FEATS):
            print(f'  {k:<12}' + ''.join(f'{C[i, j]:>12.4f}'
                                        for j in range(len(FEATS))))
    combs = {'method 1  de-biased': full,
             'method 2  two regr.': pe.grouped_ols(Xv, yv, Xt),
             'method 2b shared':    pe.shared_ols(Xv, yv, Xt)}
    names = list(combs)
    print(f'\n  test, between combiners')
    print(f'  {"":<22}' + ''.join(f'{n:>22}' for n in names))
    for a in names:
        print(f'  {a:<22}' + ''.join(f'{R(combs[a], combs[b]):>22.4f}'
                                     for b in names))


# -------------------------------------------------------------------- math
def cmd_math(_):
    V, T = pe.load('val'), pe.load('test')
    Xv, yv = pe.stack_matrix(V)
    Xt, yt = pe.stack_matrix(T)
    K = Xv.shape[1]

    hdr('METHOD 1 -- de-biased mean')
    print('  offset_k = mean over validation rows of (prediction_k - truth)')
    off = pe.fit_offsets(Xv, yv)
    for k in range(K):
        print(f'    offset[{pe.CORE[k]:<10}] = {off[k]:+.4f} pAff')
    print('\n  yhat_i = (1/K) * sum_k ( p_ik - offset_k )')
    print(f'    K = {K} models, {K} numbers fitted in total, all on validation.')
    print('    Output is in pAff, so it compares directly with an experimental')
    print('    value -- no calibration step, no ranking score.')
    dm = pe.debiased_mean(Xv, yv, Xt)
    e = pe.error_metrics(yt, dm)
    print(f'\n    test r {e["r"]:.4f}   MAE {e["mae"]:.3f} pAff '
          f'= {e["mae_kcal"]:.2f} kcal/mol   bias {e["bias"]:+.3f}')

    print('\n  WHY averaging gains, in closed form:')
    Zv = (Xv - Xv.mean(0)) / Xv.std(0)
    C = np.corrcoef(Zv.T)
    rho = (C.sum() - K) / (K * (K - 1))
    f = (1 + (K - 1) * rho) / K
    r1 = np.mean([R(yv, Xv[:, j]) for j in range(K)])
    print('    model each prediction as  z_k = a*y + e_k, with error variance')
    print('    s^2 and pairwise error correlation rho. Then')
    print('        Var[mean of errors] = s^2 * f,   f = (1 + (K-1)*rho) / K')
    print('        r_avg = r1 / sqrt( r1^2 + f*(1 - r1^2) )')
    print(f'\n    measured on validation: rho = {rho:.4f}, so f = {f:.4f}')
    print(f'    error sd shrinks by sqrt(f) = {np.sqrt(f):.4f}')
    print(f'    from mean single-model r = {r1:.4f} this predicts '
          f'{r1 / np.sqrt(r1**2 + f*(1-r1**2)):.4f}')
    print(f'    observed on validation: {R(yv, pe.debiased_mean(Xv, yv, Xv)):.4f}')
    print('\n    f = 1/K for independent errors, f = 1 for identical ones.')
    print('    Verified against Monte Carlo at six (K, rho) settings in')
    print('    test_methods.py.')



CMDS = {'units': cmd_units, 'math': cmd_math, 'inventory': cmd_inventory, 'zeroshot': cmd_zeroshot,
        'subsets': cmd_subsets, 'leastsq': cmd_leastsq, 'leaks': cmd_leaks,
        'crosscheck': cmd_crosscheck}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=list(CMDS) + ['all'])
    a = ap.parse_args()
    for c in (CMDS if a.command == 'all' else [a.command]):
        CMDS[c](a)


if __name__ == '__main__':
    sys.exit(main())

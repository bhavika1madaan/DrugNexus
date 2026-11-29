#!/usr/bin/env python3
"""
Gate 1 - patient-level cluster bootstrap CI for the M5 - M4 AUROC gain.

Decision points are clustered within patients and CV was patient-grouped,
so the bootstrap resamples PATIENTS (with replacement), not rows. Resampling
rows would ignore within-patient correlation and give CIs that are too narrow.

Operates on the pooled out-of-fold predictions from the primary seed.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_BOOT = 2000
SEED = 12345
TARGET = 'label_objective_response'

pred = pd.read_csv('phase1_out/predictions_nsclc.csv') if False else pd.read_csv('phase1_out/predictions.csv')

d = pred[(pred.target == TARGET) & (pred.model == 'xgb') & (pred.rung.isin([4, 5]))]

wide = d.pivot_table(index=['decision_point_id', 'patient_id', 'decision_line', 'y_true'],
                     columns='rung', values='y_prob').reset_index()
wide.columns = ['decision_point_id', 'patient_id', 'decision_line', 'y_true', 'p_M4', 'p_M5']
wide = wide.dropna(subset=['p_M4', 'p_M5'])

print('=' * 68)
print('GATE 1 - patient-level cluster bootstrap, dAUROC (M5 - M4)')
print('=' * 68)
print(f'target            : {TARGET}  (XGBoost, primary seed 42)')
print(f'decision points   : {len(wide)}')
print(f'unique patients   : {wide.patient_id.nunique()}')
print(f'positives         : {int(wide.y_true.sum())} '
      f'({wide.y_true.mean():.3f} prevalence)')
print(f'pts/patient       : mean {len(wide)/wide.patient_id.nunique():.2f}, '
      f'max {wide.groupby("patient_id").size().max()}')


def boot(sub, label, n_boot=N_BOOT, seed=SEED):
    """Cluster bootstrap over patients within `sub`."""
    y = sub.y_true.values
    if len(np.unique(y)) < 2:
        print(f'\n[{label}] degenerate labels - skipped')
        return None
    a4 = roc_auc_score(y, sub.p_M4.values)
    a5 = roc_auc_score(y, sub.p_M5.values)
    obs = a5 - a4

    pats = sub.patient_id.unique()
    by_pat = {p: g for p, g in sub.groupby('patient_id')}
    rng = np.random.default_rng(seed)
    deltas, m4s, m5s = [], [], []
    skipped = 0
    for _ in range(n_boot):
        draw = rng.choice(pats, size=len(pats), replace=True)
        rs = pd.concat([by_pat[p] for p in draw], ignore_index=True)
        yy = rs.y_true.values
        if len(np.unique(yy)) < 2:
            skipped += 1
            continue
        b4 = roc_auc_score(yy, rs.p_M4.values)
        b5 = roc_auc_score(yy, rs.p_M5.values)
        m4s.append(b4); m5s.append(b5); deltas.append(b5 - b4)
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_gt0 = float((deltas > 0).mean())

    print(f'\n--- {label} ---')
    print(f'  n = {len(sub)} decision points, {len(pats)} patients, '
          f'{int(y.sum())} positives')
    print(f'  pooled OOF AUROC   M4 = {a4:.4f}   M5 = {a5:.4f}')
    print(f'  observed dAUROC    {obs:+.4f}')
    print(f'  bootstrap mean     {deltas.mean():+.4f}   sd {deltas.std():.4f}')
    print(f'  95% CI             [{lo:+.4f}, {hi:+.4f}]')
    print(f'  P(dAUROC > 0)      {p_gt0:.4f}      '
          f'(one-sided p = {1 - p_gt0:.4f})')
    print(f'  M4 95% CI          [{np.percentile(m4s,2.5):.3f}, {np.percentile(m4s,97.5):.3f}]')
    print(f'  M5 95% CI          [{np.percentile(m5s,2.5):.3f}, {np.percentile(m5s,97.5):.3f}]')
    if skipped:
        print(f'  ({skipped} degenerate replicates skipped)')
    return dict(label=label, n=len(sub), n_pat=len(pats), M4=a4, M5=a5,
                obs=obs, lo=lo, hi=hi, p_gt0=p_gt0, deltas=deltas)


res = {}
res['overall'] = boot(wide, 'OVERALL (all lines)')

# Gate 2 - line-stratified, same machinery
res['line2'] = boot(wide[wide.decision_line == 2], 'LINE 2 only')
res['line3'] = boot(wide[wide.decision_line >= 3], 'LINE 3+ only')

# does the line-3+ gain exceed the line-2 gain?
if res['line2'] and res['line3']:
    diff = res['line3']['deltas'] - res['line2']['deltas']
    lo, hi = np.percentile(diff, [2.5, 97.5])
    print(f'\n--- GRADIENT TEST: (line3+ dAUROC) - (line2 dAUROC) ---')
    print(f'  observed           {res["line3"]["obs"] - res["line2"]["obs"]:+.4f}')
    print(f'  95% CI             [{lo:+.4f}, {hi:+.4f}]')
    print(f'  P(gradient > 0)    {float((diff > 0).mean()):.4f}')
    print('  NOTE: line2/line3+ replicates share patients, so this difference is')
    print('        correlated, not independent. Treat as descriptive.')

rows = [{k: v for k, v in r.items() if k != 'deltas'}
        for r in res.values() if r is not None]
pd.DataFrame(rows).to_csv('phase1_out/gate1_bootstrap.csv', index=False)
print('\nwrote phase1_out/gate1_bootstrap.csv')

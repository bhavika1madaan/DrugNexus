#!/usr/bin/env python3
"""
Gate 1b - two additions:
  (A) disease control as a NEGATIVE CONTROL (same bootstrap, different target)
  (B) the out-of-time split (<2016 -> >=2016), which is currently a single
      point estimate with no uncertainty attached at all.

Both use the same patient-level cluster bootstrap as Gate 1.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import phase1_baseline_ladder as P

N_BOOT = 2000
SEED = 12345


def cluster_boot(sub, label, n_boot=N_BOOT, seed=SEED, quiet=False):
    y = sub.y_true.values
    if len(np.unique(y)) < 2:
        print(f'\n[{label}] degenerate - skipped')
        return None
    a4 = roc_auc_score(y, sub.p_M4.values)
    a5 = roc_auc_score(y, sub.p_M5.values)
    obs = a5 - a4
    pats = sub.patient_id.unique()
    by_pat = {p: g for p, g in sub.groupby('patient_id')}
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        draw = rng.choice(pats, size=len(pats), replace=True)
        rs = pd.concat([by_pat[p] for p in draw], ignore_index=True)
        yy = rs.y_true.values
        if len(np.unique(yy)) < 2:
            continue
        deltas.append(roc_auc_score(yy, rs.p_M5.values)
                      - roc_auc_score(yy, rs.p_M4.values))
    deltas = np.array(deltas)
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p_gt0 = float((deltas > 0).mean())
    if not quiet:
        print(f'\n--- {label} ---')
        print(f'  n = {len(sub)} points, {len(pats)} patients, {int(y.sum())} pos '
              f'({y.mean():.3f})')
        print(f'  pooled AUROC   M4 = {a4:.4f}   M5 = {a5:.4f}')
        print(f'  dAUROC         {obs:+.4f}   (boot sd {deltas.std():.4f})')
        print(f'  95% CI         [{lo:+.4f}, {hi:+.4f}]')
        print(f'  P(dAUROC > 0)  {p_gt0:.4f}')
    return dict(label=label, n=len(sub), n_pat=len(pats), M4=a4, M5=a5,
                obs=obs, lo=lo, hi=hi, p_gt0=p_gt0, deltas=deltas)


def to_wide(pred, target):
    d = pred[(pred.target == target) & (pred.model == 'xgb')
             & (pred.rung.isin([4, 5]))]
    w = d.pivot_table(index=['decision_point_id', 'patient_id',
                             'decision_line', 'y_true'],
                      columns='rung', values='y_prob').reset_index()
    w.columns = ['decision_point_id', 'patient_id', 'decision_line',
                 'y_true', 'p_M4', 'p_M5']
    return w.dropna(subset=['p_M4', 'p_M5'])


print('=' * 68)
print('(A) NEGATIVE CONTROL - disease control target')
print('=' * 68)
print('If the pipeline is sound, this should show NO history effect.')

pred = pd.read_csv('phase1_out/predictions.csv')
dc = to_wide(pred, 'label_disease_control')
res = []
res.append(cluster_boot(dc, 'DISEASE CONTROL - overall'))
res.append(cluster_boot(dc[dc.decision_line == 2], 'DISEASE CONTROL - line 2'))
res.append(cluster_boot(dc[dc.decision_line >= 3], 'DISEASE CONTROL - line 3+'))

print('\n' + '=' * 68)
print('(B) OUT-OF-TIME SPLIT - train <2016, test >=2016')
print('=' * 68)

df = pd.read_csv('decision_points_nsclc.csv').reset_index(drop=True)
df['decision_point_id'] = (df['patient_id'].astype(str) + '_L'
                           + df['decision_line'].astype(str)
                           + '_r' + df.index.astype(str))
drug_cols = [c for c in df.columns if c.startswith(P.DRUG_PREFIX) and df[c].sum() > 0]

for target in ['label_objective_response', 'label_disease_control']:
    tr = df[(df.diagnosis_year < 2016) & df[target].notna()].copy()
    te = df[(df.diagnosis_year >= 2016) & df[target].notna()].copy()
    tr[target] = tr[target].astype(int); te[target] = te[target].astype(int)
    if te[target].nunique() < 2:
        continue
    p4 = P.fit_predict(4, 'xgb', tr, te, drug_cols, target)
    p5 = P.fit_predict(5, 'xgb', tr, te, drug_cols, target)
    w = pd.DataFrame({'decision_point_id': te.decision_point_id.values,
                      'patient_id': te.patient_id.values,
                      'decision_line': te.decision_line.values,
                      'y_true': te[target].values.astype(int),
                      'p_M4': p4, 'p_M5': p5})
    tag = target.replace('label_', '')
    print(f'\n  [train n={len(tr)}  test n={len(te)}]')
    res.append(cluster_boot(w, f'OUT-OF-TIME - {tag}'))
    if (w.decision_line >= 3).sum() > 30:
        res.append(cluster_boot(w[w.decision_line >= 3],
                                f'OUT-OF-TIME - {tag} - line 3+'))

print('\n  NOTE: this bootstrap captures uncertainty in the TEST set only;')
print('        the training set and the split year are held fixed.')

out = pd.DataFrame([{k: v for k, v in r.items() if k != 'deltas'}
                    for r in res if r is not None])
out.to_csv('phase1_out/gate1b_additions.csv', index=False)
print('\nwrote phase1_out/gate1b_additions.csv')

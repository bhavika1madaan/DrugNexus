#!/usr/bin/env python3
"""
Gate 4 - patient-level cluster bootstrap for the Phase 3 ranking metrics.

Every headline ranking number is currently a bare point estimate.
Same bootstrap machinery as Gates 1/1b: resample PATIENTS with replacement.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

N_BOOT = 2000
SEED = 12345

o = pd.read_csv('phase3_out/observed_regimen_rank.csv')
o = o[o.exploratory == 0].copy()

print('=' * 70)
print('GATE 4 - ranking metrics with patient-level bootstrap CIs')
print('=' * 70)
print(f'non-exploratory decision points : {len(o)}')
print(f'unique patients                 : {o.patient_id.nunique()}')
print(f'successes / failures            : {int(o.observed_success.sum())} / '
      f'{int((1-o.observed_success).sum())}')
print(f'median candidate set size       : {o.n_candidates.median():.0f}')


def metrics(d):
    """All headline ranking metrics on one (re)sample."""
    s = d[d.observed_success == 1]
    f = d[d.observed_success == 0]
    out = {}
    if len(s) and len(f):
        out['sep_auc'] = roc_auc_score(d.observed_success.values,
                                       d.percentile_rank.values)
        out['med_pct_success'] = s.percentile_rank.median()
        out['med_pct_failure'] = f.percentile_rank.median()
    else:
        return None
    out['top1_recall'] = s.in_top1.mean()
    out['top3_recall'] = s.in_top3.mean()
    out['top5_recall'] = s.in_top5.mean()
    return out


obs = metrics(o)
pats = o.patient_id.unique()
by_pat = {p: g for p, g in o.groupby('patient_id')}
rng = np.random.default_rng(SEED)
boots = []
for _ in range(N_BOOT):
    draw = rng.choice(pats, size=len(pats), replace=True)
    rs = pd.concat([by_pat[p] for p in draw], ignore_index=True)
    m = metrics(rs)
    if m:
        boots.append(m)
B = pd.DataFrame(boots)

NULL = {'sep_auc': 0.50, 'top1_recall': None, 'top3_recall': None,
        'top5_recall': None, 'med_pct_success': 0.50, 'med_pct_failure': 0.50}

print(f'\n{"metric":22s} {"observed":>9s} {"95% CI":>22s}   note')
print('-' * 70)
rows = []
for k in ['sep_auc', 'med_pct_success', 'med_pct_failure',
          'top1_recall', 'top3_recall', 'top5_recall']:
    lo, hi = np.percentile(B[k], [2.5, 97.5])
    note = ''
    if NULL[k] is not None:
        excl = 'EXCLUDES' if (lo > NULL[k] or hi < NULL[k]) else 'includes'
        note = f'{excl} null={NULL[k]:.2f}'
    print(f'{k:22s} {obs[k]:9.3f}   [{lo:7.3f}, {hi:7.3f}]   {note}')
    rows.append(dict(metric=k, observed=obs[k], lo=lo, hi=hi, note=note))

# separation AUC by line
print('\n--- separation AUC by decision line ---')
for lab, mask in [('line 2', o.decision_line == 2), ('line 3+', o.decision_line >= 3)]:
    sub = o[mask]
    m = metrics(sub)
    if m is None:
        continue
    sp = sub.patient_id.unique()
    bp = {p: g for p, g in sub.groupby('patient_id')}
    r2 = np.random.default_rng(SEED)
    vals = []
    for _ in range(N_BOOT):
        dr = r2.choice(sp, size=len(sp), replace=True)
        rr = pd.concat([bp[p] for p in dr], ignore_index=True)
        mm = metrics(rr)
        if mm:
            vals.append(mm['sep_auc'])
    lo, hi = np.percentile(vals, [2.5, 97.5])
    excl = 'EXCLUDES' if lo > 0.5 else 'includes'
    print(f'  {lab:8s} n={len(sub):4d}  AUC={m["sep_auc"]:.3f}  '
          f'[{lo:.3f}, {hi:.3f}]  {excl} 0.50')
    rows.append(dict(metric=f'sep_auc_{lab}', observed=m['sep_auc'],
                     lo=lo, hi=hi, note=f'{excl} 0.50'))

# top-k against a random-ranking reference
print('\n--- top-k vs random-ranking reference ---')
s = o[o.observed_success == 1]
for k, col in [(1, 'in_top1'), (3, 'in_top3'), (5, 'in_top5')]:
    rand = np.minimum(k / s.n_candidates.values, 1.0).mean()
    print(f'  top-{k}: observed {s[col].mean():.3f}   random-ranking '
          f'reference {rand:.3f}')
    rows.append(dict(metric=f'top{k}_random_reference', observed=rand,
                     lo=np.nan, hi=np.nan, note='reference'))

pd.DataFrame(rows).to_csv('phase3_out/gate4_ranking_bootstrap.csv', index=False)
print('\nwrote phase3_out/gate4_ranking_bootstrap.csv')

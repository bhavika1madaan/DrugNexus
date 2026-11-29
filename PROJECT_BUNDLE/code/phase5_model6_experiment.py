#!/usr/bin/env python3
"""
Phase 5B/5C - Model 6 experiment: does neurosymbolic enrichment beat Model 5?
=============================================================================
Same task, same folds, same metrics, same inside-fold discipline as Phase 1.
The ONLY change is appending Phase 5 symbolic features to the Model 5 feature set.

    Model 5  = locked full model (history-aware)              [Phase 1]
    Model 6a = Model 5 + raw DrugBank DDI count features      [Phase 5 family 6a]
    Model 6b = Model 5 + Horn-rule inferred features          [Phase 5 family 6b]
    Model 6c = Model 5 + both                                 [for completeness]

Primary target: objective response. Secondary/descriptive: disease control.
Primary family: XGBoost (where Phase 1 showed the history gain). LR reported too.

We do NOT modify locked Phase 0-4. Symbolic features are JOINED at runtime from
phase5_out/phase5_symbolic_features.csv by decision_point_id.

HONEST HYPOTHESIS: symbolic/DDI features give pharmacological context, not causal
efficacy signal. A null result (Model 6 ~ Model 5) is expected and publishable.

OUTPUTS (phase5_out/)
  model6_results.csv          mean+-sd over folds, per target/model/variant
  model6_multiseed.csv        per-seed Model6 - Model5 deltas (objective resp)
  model6_summary.txt          verdict

USAGE
  python3 phase5_model6_experiment.py
"""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from phase1_baseline_ladder import (FoldPreprocessor, make_xgb, LADDER, PRIMARY_SEED,
                                     N_SPLITS, DRUG_PREFIX)
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings('ignore')
SEEDS = [0, 1, 2, 3, 4, 42, 100]
OUTDIR = 'phase5_out'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'
SYMB = 'phase5_out/phase5_symbolic_features.csv'
TWOHOP = 'phase5_out/phase5_twohop_features.csv'
TARGETS = ['label_objective_response', 'label_disease_control']

# drop zero-variance symbolic features (decided empirically in 5A)
DROP_CONST = ['n_absorption_ddi']  # excretion rule now has variance after the direction fix


def load():
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))
    sf = pd.read_csv(SYMB)
    df = dp.merge(sf, on='decision_point_id', how='left')
    if os.path.exists(TWOHOP):
        th = pd.read_csv(TWOHOP)
        df = df.merge(th, on='decision_point_id', how='left')
    assert len(df) == len(dp), 'join changed row count'
    return df


def symbolic_cols(df):
    raw = [c for c in df.columns if ((c.startswith('n_') and c.endswith('_ddi'))
           or (c.startswith('has_') and c.endswith('_ddi')))]
    raw = [c for c in raw if c not in DROP_CONST]
    rule = [c for c in df.columns if c.startswith('rule_') and c not in DROP_CONST]
    twohop = [c for c in df.columns if c.startswith('n_twohop') or c.startswith('has_twohop')]
    return raw, rule, twohop


class Model6Preprocessor(FoldPreprocessor):
    """Phase 1 Model 5 preprocessing, plus appended symbolic columns (already numeric,
    so they bypass one-hot; they are standardized with everything else)."""
    def __init__(self, spec, drug_cols, extra_cols):
        super().__init__(spec, drug_cols)
        self.extra_cols = extra_cols

    def _design(self, df):
        X = super()._design(df)
        for c in self.extra_cols:
            X = X.copy()
            X[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).values
        return X


def fit_predict_m6(family, tr, te, drug_cols, extra_cols, target):
    pre = Model6Preprocessor(LADDER[5], drug_cols, extra_cols).fit(tr)
    Xtr, Xte = pre.transform(tr), pre.transform(te)
    ytr = tr[target].values.astype(int)
    if family == 'logreg':
        clf = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0)
    else:
        clf = make_xgb(ytr)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def eval_variant(df, target, drug_cols, extra_cols, family, seed):
    d = df[df[target].notna()].copy()
    d[target] = d[target].astype(int)
    g = d['patient_id'].values; y = d[target].values
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    au, ap, br = [], [], []
    for tr_i, te_i in sgkf.split(d, y, g):
        tr, te = d.iloc[tr_i], d.iloc[te_i]
        yte = te[target].values.astype(int)
        p = fit_predict_m6(family, tr, te, drug_cols, extra_cols, target)
        if len(np.unique(yte)) > 1:
            au.append(roc_auc_score(yte, p)); ap.append(average_precision_score(yte, p))
        br.append(brier_score_loss(yte, p, pos_label=1))
    return np.mean(au), np.std(au), np.mean(ap), np.std(ap), np.mean(br), np.std(br)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = load()
    drug_cols = [c for c in df.columns if c.startswith(DRUG_PREFIX) and df[c].sum() > 0]
    raw_cols, rule_cols, twohop_cols = symbolic_cols(df)
    variants = {
        'M5 (locked)': [],
        'M6a (+raw DDI counts)': raw_cols,
        'M6b (+Horn rules)': rule_cols,
        'M6c (+one-hop+Horn)': raw_cols + rule_cols,
        'M6d (+two-hop KG paths)': twohop_cols,
        'M6e (+all symbolic)': raw_cols + rule_cols + twohop_cols,
    }
    print('Symbolic feature counts -> raw:', len(raw_cols), '| rule:', len(rule_cols),
          '| two-hop:', len(twohop_cols))

    # main table at primary seed
    rows = []
    for target in TARGETS:
        for family in ['xgb', 'logreg']:
            for vname, extra in variants.items():
                au, ausd, ap, apsd, br, brsd = eval_variant(df, target, drug_cols, extra, family, PRIMARY_SEED)
                rows.append({'target': target, 'model': family, 'variant': vname,
                             'AUROC_mean': au, 'AUROC_sd': ausd, 'AUPRC_mean': ap,
                             'AUPRC_sd': apsd, 'Brier_mean': br, 'Brier_sd': brsd})
    res = pd.DataFrame(rows)
    res.to_csv(f'{OUTDIR}/model6_results.csv', index=False)

    # multi-seed stability of Model6 - Model5 (objective response, xgb)
    ms = []
    for seed in SEEDS:
        base = eval_variant(df, 'label_objective_response', drug_cols, [], 'xgb', seed)[0]
        for vname, extra in variants.items():
            if vname == 'M5 (locked)':
                continue
            au = eval_variant(df, 'label_objective_response', drug_cols, extra, 'xgb', seed)[0]
            ms.append({'seed': seed, 'variant': vname, 'M5_AUROC': base,
                       'M6_AUROC': au, 'dAUROC': au - base})
    msd = pd.DataFrame(ms)
    msd.to_csv(f'{OUTDIR}/model6_multiseed.csv', index=False)

    _report(res, msd)


def _report(res, msd):
    lines = []
    def show(target):
        lines.append(f'\n=== {target} ===')
        for family in ['xgb', 'logreg']:
            lines.append(f'  {family}:')
            sub = res[(res.target == target) & (res.model == family)]
            base = sub[sub.variant == 'M5 (locked)']['AUROC_mean'].iloc[0]
            for _, r in sub.iterrows():
                d = r['AUROC_mean'] - base
                tag = '' if r['variant'] == 'M5 (locked)' else f'  (dAUROC {d:+.3f})'
                lines.append(f'    {r["variant"]:<26} AUROC={r["AUROC_mean"]:.3f}+-{r["AUROC_sd"]:.2f}  '
                             f'AUPRC={r["AUPRC_mean"]:.3f}  Brier={r["Brier_mean"]:.3f}{tag}')
    show('label_objective_response')
    show('label_disease_control')

    lines.append('\n=== Multi-seed Model6 - Model5 (objective response, xgb) ===')
    piv = msd.groupby('variant')['dAUROC'].agg(['mean', 'std', 'min', 'max'])
    for v, r in piv.iterrows():
        pos = (msd[msd.variant == v]['dAUROC'] > 0).sum()
        n = (msd.variant == v).sum()
        lines.append(f'  {v:<26} mean {r["mean"]:+.3f}  (>0 in {pos}/{n} seeds; '
                     f'min {r["min"]:+.3f}, max {r["max"]:+.3f})')

    # verdict
    best = piv['mean'].max()
    lines.append('\n=== VERDICT ===')
    if best > 0.01 and (msd.groupby('variant')['dAUROC'].apply(lambda s: (s > 0).all()).any()):
        lines.append('  Symbolic enrichment shows a consistent positive gain over Model 5.')
    elif best > 0.005:
        lines.append('  Symbolic enrichment shows a small, not-clearly-consistent gain over Model 5.')
    else:
        lines.append('  NULL RESULT: symbolic/DDI enrichment does NOT improve objective-response')
        lines.append('  prediction over Model 5. This supports keeping DrugBank knowledge in the')
        lines.append('  safety/rationale channel (Phase 4) rather than the efficacy model.')

    txt = '\n'.join(lines)
    print(txt)
    open(f'{OUTDIR}/model6_summary.txt', 'w').write(txt)
    print(f'\nFiles written to ./{OUTDIR}/')


if __name__ == '__main__':
    main()

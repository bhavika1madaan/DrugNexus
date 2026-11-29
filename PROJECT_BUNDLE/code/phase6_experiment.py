#!/usr/bin/env python3
"""
Phase 6 combined experiment - does Rivas-style KG score or clinical efficacy rules
improve locked Model 5?
    Model 5  = locked full model
    Model 7A = Model 5 + KG link-prediction response score (Phase 6A)
    Model 7B = Model 5 + clinical efficacy-rule features (Phase 6B)
    Model 7C = Model 5 + KG score + efficacy rules
Same patient-grouped CV, same seeds, inside-fold preprocessing. Primary target:
objective response (XGBoost). The KG score is a precomputed per-decision-point
feature from the fold-safe Phase 6A run (response edges were train-only).
"""
import os, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from phase1_baseline_ladder import FoldPreprocessor, make_xgb, LADDER, PRIMARY_SEED, N_SPLITS, DRUG_PREFIX
warnings.filterwarnings('ignore')

SEEDS = [0, 1, 2, 3, 4, 42, 100]
OUTDIR = 'phase6_out'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'
KG = 'phase6_out/phase6a_kg_scores.csv'
RULES = 'phase6_out/phase6b_efficacy_rule_features.csv'
TARGET = 'label_objective_response'


def load():
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))
    kg = pd.read_csv(KG)[['decision_point_id', 'kg_response_score']]
    rules = pd.read_csv(RULES)
    df = dp.merge(kg, on='decision_point_id', how='left').merge(rules, on='decision_point_id', how='left')
    df['kg_response_score'] = df['kg_response_score'].fillna(0.0)
    return df, [c for c in rules.columns if c.startswith('rule_')]


class P6Pre(FoldPreprocessor):
    def __init__(self, spec, drug_cols, extra): super().__init__(spec, drug_cols); self.extra = extra
    def _design(self, df):
        X = super()._design(df).copy()
        for c in self.extra:
            X[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).values
        return X


def evalv(df, extra, seed):
    d = df[df[TARGET].notna()].copy(); d[TARGET] = d[TARGET].astype(int)
    g = d['patient_id'].values; y = d[TARGET].values
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    au, ap, br = [], [], []
    for tr_i, te_i in sgkf.split(d, y, g):
        tr, te = d.iloc[tr_i], d.iloc[te_i]
        pre = P6Pre(LADDER[5], [c for c in df.columns if c.startswith(DRUG_PREFIX) and df[c].sum() > 0], extra).fit(tr)
        clf = make_xgb(tr[TARGET].values.astype(int)); clf.fit(pre.transform(tr), tr[TARGET].values.astype(int))
        p = clf.predict_proba(pre.transform(te))[:, 1]; yte = te[TARGET].values.astype(int)
        if len(np.unique(yte)) > 1:
            au.append(roc_auc_score(yte, p)); ap.append(average_precision_score(yte, p))
        br.append(brier_score_loss(yte, p, pos_label=1))
    return np.mean(au), np.std(au), np.mean(ap), np.mean(br)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df, rule_cols = load()
    variants = {'M5 (locked)': [], 'M7A (+KG score)': ['kg_response_score'],
                'M7B (+efficacy rules)': rule_cols,
                'M7C (+KG+rules)': ['kg_response_score'] + rule_cols}
    rows = []
    for vname, extra in variants.items():
        au, ausd, ap, br = evalv(df, extra, PRIMARY_SEED)
        rows.append({'variant': vname, 'AUROC_mean': au, 'AUROC_sd': ausd, 'AUPRC_mean': ap, 'Brier_mean': br})
    res = pd.DataFrame(rows)
    base = res[res.variant == 'M5 (locked)']['AUROC_mean'].iloc[0]
    res['dAUROC_vs_M5'] = res['AUROC_mean'] - base
    res.to_csv(f'{OUTDIR}/phase6_results.csv', index=False)

    # multi-seed deltas
    ms = []
    for seed in SEEDS:
        b = evalv(df, [], seed)[0]
        for vname, extra in variants.items():
            if vname == 'M5 (locked)': continue
            a = evalv(df, extra, seed)[0]
            ms.append({'seed': seed, 'variant': vname, 'dAUROC': a - b})
    msd = pd.DataFrame(ms); msd.to_csv(f'{OUTDIR}/phase6_multiseed.csv', index=False)

    lines = ['PHASE 6 - Rivas-style KG + clinical efficacy rules vs locked Model 5',
             '(objective response, XGBoost, patient-grouped CV)', '']
    for _, r in res.iterrows():
        tag = '' if r.variant == 'M5 (locked)' else f"  (dAUROC {r.dAUROC_vs_M5:+.3f})"
        lines.append(f"  {r.variant:<24} AUROC={r.AUROC_mean:.3f}+-{r.AUROC_sd:.2f}  AUPRC={r.AUPRC_mean:.3f}  Brier={r.Brier_mean:.3f}{tag}")
    lines.append('\nMulti-seed dAUROC vs M5:')
    for v, gg in msd.groupby('variant'):
        pos = (gg.dAUROC > 0).sum()
        lines.append(f"  {v:<24} mean {gg.dAUROC.mean():+.3f}  (>0 in {pos}/{len(gg)} seeds; min {gg.dAUROC.min():+.3f}, max {gg.dAUROC.max():+.3f})")
    best = msd.groupby('variant')['dAUROC'].mean().max()
    allpos = msd.groupby('variant')['dAUROC'].apply(lambda s: (s > 0).all()).any()
    lines.append('\nVERDICT:')
    if best > 0.01 and allpos:
        lines.append('  A neurosymbolic variant shows a consistent positive gain over Model 5.')
    elif best > 0.005:
        lines.append('  Small, not-clearly-consistent gain; treat as exploratory, likely noise.')
    else:
        lines.append('  NULL: neither the Rivas-style KG score nor clinical efficacy rules')
        lines.append('  improve objective-response prediction over Model 5. Combined with Phase 5,')
        lines.append('  the neurosymbolic layer contributes inspectability/rationale, not prediction.')
    txt = '\n'.join(lines); print(txt); open(f'{OUTDIR}/phase6_summary.txt', 'w').write(txt)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Phase 1 - Baseline ladder & the load-bearing experiment (paper-ready version)
=============================================================================
Question the whole paper rests on:
    Does treatment HISTORY improve next-line response prediction
    over static / clinical-rule baselines?

5-rung feature ladder. Decisive comparison: Model 5 (history) vs Model 4.
    Model 1  majority/prevalence baseline
    Model 2  decision_line + stage + histology
    Model 3  + molecular marker status (EGFR/ALK 3-state, tested flag, dx year)
    Model 4  + current candidate regimen (class + drug multi-hot + exact-if-frequent)
    Model 5  + treatment history (prior lines/responses/progression/exposure/reuse)
Plus a strong FREQUENCY baseline (most common response by line+histology+marker,
fit inside the training fold only) as an additional reference point.

Two model families per rung: Logistic Regression and XGBoost (tabular-first).

DISCIPLINE (the scientific value):
  * Patient-grouped CV (StratifiedGroupKFold on patient_id). No patient in
    both train and test. Verified via fold_assignments.csv.
  * EVERYTHING fit inside the training fold only: imputation, one-hot categories,
    scaling, rare exact-regimen collapse, and frequency-baseline group tables.
  * Dual targets; NE dropped (primary) + NE-as-unfavorable (sensitivity).
  * Metrics: AUROC, AUPRC, Brier. Accuracy not used as headline (imbalanced).
  * MULTI-SEED stability: CV repeated over several seeds; Model5-Model4 tracked.
  * Feature importance computed for BOTH targets (averaged across folds).

OUTPUTS (./phase1_out/):
  results_main.csv               mean±sd over folds (seed 42), per target/model/rung
  results_ne_sensitivity.csv     same, NE-as-unfavorable
  per_fold_metrics.csv           one row per (seed,target,model,rung,fold)
  predictions.csv                row-level: patient_id,fold,target,model,rung,y_true,y_prob
  fold_assignments.csv           patient_id -> fold per seed (audit no-leakage)
  multiseed_results.csv          per-seed summary, incl. Model5-Model4 deltas
  feature_importance_<target>.csv  permutation importance, both targets, fold-averaged
  calibration_<...>.csv          reliability-curve points (full models)
  console summary

USAGE:
  python3 phase1_baseline_ladder.py phase0_out/decision_points_nsclc.csv
  python3 phase1_baseline_ladder.py phase0_out/decision_points_all_lung.csv --tag all_lung
"""

import sys, os, warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
import xgboost as xgb

warnings.filterwarnings('ignore')

SEEDS = [0, 1, 2, 3, 4, 42, 100]
PRIMARY_SEED = 42
N_SPLITS = 5
RARE_REGIMEN_MIN = 10
OUTDIR = 'phase1_out'

CAT_STATIC   = ['stage_initial', 'histology']
CAT_MARKER   = ['egfr_status', 'alk_status']
NUM_MARKER   = ['molmar_tested', 'diagnosis_year']
NUM_STATIC   = ['decision_line']
CAT_REGIMEN  = ['candidate_regimen_class']
DRUG_PREFIX  = 'cand_drug__'
HIST_NUM     = ['n_prior_lines', 'prior_any_progression', 'prior_best_was_response',
                'n_prior_distinct_drugs', 'prior_platinum_exposed', 'prior_io_exposed',
                'cand_reuses_prior_drug', 'cand_class_seen_before',
                'progression_before_decision']
HIST_CAT     = ['prior_last_code']

LADDER = {
    1: dict(name='majority',         cat=[], num=[], regimen=False, drugs=False),
    2: dict(name='+stage+histology', cat=CAT_STATIC, num=NUM_STATIC, regimen=False, drugs=False),
    3: dict(name='+markers',         cat=CAT_STATIC+CAT_MARKER, num=NUM_STATIC+NUM_MARKER, regimen=False, drugs=False),
    4: dict(name='+current_regimen', cat=CAT_STATIC+CAT_MARKER+CAT_REGIMEN, num=NUM_STATIC+NUM_MARKER, regimen=True, drugs=True),
    5: dict(name='+history (FULL)',  cat=CAT_STATIC+CAT_MARKER+CAT_REGIMEN+HIST_CAT, num=NUM_STATIC+NUM_MARKER+HIST_NUM, regimen=True, drugs=True),
}
TARGETS = ['label_disease_control', 'label_objective_response']


class FoldPreprocessor:
    """Fit on TRAIN rows only; apply to any rows."""
    def __init__(self, spec, drug_cols):
        self.spec = spec; self.drug_cols = drug_cols
        self.kept_regimens_ = None; self.cat_levels_ = {}
        self.num_medians_ = {}; self.scaler_ = None; self.feature_names_ = None

    def _collapse(self, s):
        return s.where(s.isin(self.kept_regimens_), other='OTHER_RARE_REGIMEN')

    def fit(self, df):
        spec = self.spec
        if spec['regimen']:
            vc = df['candidate_exact_regimen'].value_counts()
            self.kept_regimens_ = set(vc[vc >= RARE_REGIMEN_MIN].index)
        for c in spec['cat']:
            self.cat_levels_[c] = sorted(df[c].fillna('NA').astype(str).unique())
        if spec['regimen']:
            col = self._collapse(df['candidate_exact_regimen'].fillna('NONE'))
            self.cat_levels_['candidate_exact_regimen'] = sorted(col.unique())
        for c in spec['num']:
            self.num_medians_[c] = pd.to_numeric(df[c], errors='coerce').median()
        X = self._design(df)
        self.feature_names_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X.values)
        return self

    def _design(self, df):
        spec = self.spec; parts = []
        for c in spec['num']:
            v = pd.to_numeric(df[c], errors='coerce').fillna(self.num_medians_.get(c, 0.0))
            parts.append(v.rename(c))
        for c in spec['cat']:
            col = df[c].fillna('NA').astype(str)
            for lvl in self.cat_levels_[c]:
                parts.append((col == lvl).astype(float).rename(f'{c}={lvl}'))
        if spec['regimen']:
            col = self._collapse(df['candidate_exact_regimen'].fillna('NONE'))
            for lvl in self.cat_levels_['candidate_exact_regimen']:
                parts.append((col == lvl).astype(float).rename(f'exact={lvl}'))
        if spec['drugs']:
            for c in self.drug_cols:
                parts.append(df[c].astype(float).rename(c))
        if not parts:
            return pd.DataFrame({'_const': np.ones(len(df))})
        return pd.concat(parts, axis=1)

    def transform(self, df):
        X = self._design(df).reindex(columns=self.feature_names_, fill_value=0.0)
        return self.scaler_.transform(X.values)


def make_xgb(ytr):
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    return xgb.XGBClassifier(
        n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
        scale_pos_weight=spw, eval_metric='logloss', random_state=PRIMARY_SEED, n_jobs=2)


def fit_predict(rung, family, tr, te, drug_cols, target):
    spec = LADDER[rung]
    ytr = tr[target].values.astype(int)
    if rung == 1:
        return np.full(len(te), ytr.mean())
    pre = FoldPreprocessor(spec, drug_cols).fit(tr)
    Xtr, Xte = pre.transform(tr), pre.transform(te)
    if family == 'logreg':
        clf = LogisticRegression(max_iter=2000, class_weight='balanced', C=1.0)
    else:
        clf = make_xgb(ytr)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def freq_baseline(tr, te, target, regimen_aware=False):
    """Frequency baseline: P(favorable) by clinical subgroup, estimated on TRAIN only,
    with backoff to coarser groups then global mean for unseen cells.
    regimen_aware=True adds candidate_regimen_class to the grouping key (a stronger
    baseline that already 'knows' the proposed regimen)."""
    def marker_of(df):
        return np.where(df['egfr_status'].eq('positive'), 'EGFR+',
               np.where(df['alk_status'].eq('positive'), 'ALK+',
               np.where(df['egfr_status'].eq('negative') | df['alk_status'].eq('negative'),
                        'driver-neg', 'untested')))
    tr = tr.copy(); te = te.copy()
    tr['_m'] = marker_of(tr); te['_m'] = marker_of(te)
    base = tr['decision_line'].astype(str) + '|' + tr['histology'].astype(str) + '|' + tr['_m']
    baseT = te['decision_line'].astype(str) + '|' + te['histology'].astype(str) + '|' + te['_m']
    if regimen_aware:
        tr['_k'] = base + '|' + tr['candidate_regimen_class'].astype(str)
        te['_k'] = baseT + '|' + te['candidate_regimen_class'].astype(str)
    else:
        tr['_k'] = base; te['_k'] = baseT
    g = tr.groupby('_k')[target].mean()
    # backoff 1: line+histology+marker (no regimen)
    tr['_k2'] = base; te['_k2'] = baseT
    g2 = tr.groupby('_k2')[target].mean()
    # backoff 2: line+histology
    tr['_k3'] = tr['decision_line'].astype(str) + '|' + tr['histology'].astype(str)
    te['_k3'] = te['decision_line'].astype(str) + '|' + te['histology'].astype(str)
    g3 = tr.groupby('_k3')[target].mean()
    glob = tr[target].mean()
    p = te['_k'].map(g).fillna(te['_k2'].map(g2)).fillna(te['_k3'].map(g3)).fillna(glob)
    return p.values


def cv_one_seed(df, target, drug_cols, seed, collect_preds=False, collect_folds=False):
    d = df[df[target].notna()].copy()
    d[target] = d[target].astype(int)
    groups = d['patient_id'].values; y = d[target].values
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)

    per_fold = []; preds = []; fold_assign = []
    calib = {}
    fold_pred_store = {}
    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(d, y, groups)):
        tr, te = d.iloc[tr_idx], d.iloc[te_idx]
        yte = te[target].values.astype(int)
        if collect_folds:
            for pid in te['patient_id'].unique():
                fold_assign.append({'seed': seed, 'target': target, 'patient_id': pid, 'fold': fold})
        # frequency baseline
        for family in ['logreg', 'xgb']:
            for rung in LADDER:
                p = fit_predict(rung, family, tr, te, drug_cols, target)
                _log_fold(per_fold, preds, seed, target, family, rung,
                          LADDER[rung]['name'], fold, yte, p,
                          te, collect_preds)
                fold_pred_store.setdefault((family, rung), ([], []))
                fold_pred_store[(family, rung)][0].append(yte)
                fold_pred_store[(family, rung)][1].append(p)
        # frequency baselines (model-family-agnostic): subgroup-only and regimen-aware
        pf = freq_baseline(tr, te, target, regimen_aware=False)
        _log_fold(per_fold, preds, seed, target, 'freq_baseline', 0, 'freq(line+hist+marker)',
                  fold, yte, pf, te, collect_preds)
        pfr = freq_baseline(tr, te, target, regimen_aware=True)
        _log_fold(per_fold, preds, seed, target, 'freq_baseline_regimen', 0,
                  'freq(+regimen_class)', fold, yte, pfr, te, collect_preds)

    # calibration for full models (primary seed only, pooled folds)
    for family in ['logreg', 'xgb']:
        ys, ps = fold_pred_store[(family, 5)]
        ay, ap = np.concatenate(ys), np.concatenate(ps)
        if len(np.unique(ay)) > 1:
            fp, mp = calibration_curve(ay, ap, n_bins=8, strategy='quantile')
            calib[f'{target}__{family}'] = pd.DataFrame({'mean_predicted': mp, 'fraction_positive': fp})
    return pd.DataFrame(per_fold), pd.DataFrame(preds), pd.DataFrame(fold_assign), calib


def _log_fold(per_fold, preds, seed, target, family, rung, rungname, fold, yte, p, te, collect_preds):
    auroc = roc_auc_score(yte, p) if len(np.unique(yte)) > 1 else np.nan
    auprc = average_precision_score(yte, p) if len(np.unique(yte)) > 1 else np.nan
    brier = brier_score_loss(yte, p, pos_label=1)
    per_fold.append({'seed': seed, 'target': target, 'model': family, 'rung': rung,
                     'features': rungname, 'fold': fold, 'AUROC': auroc, 'AUPRC': auprc,
                     'Brier': brier, 'n_test': len(yte), 'pos_rate': float(np.mean(yte))})
    if collect_preds:
        pids = te['patient_id'].values
        dlines = te['decision_line'].values
        dpids = te['decision_point_id'].values if 'decision_point_id' in te.columns else te.index.values
        regs = te['candidate_regimen_class'].values
        for i in range(len(yte)):
            preds.append({'seed': seed, 'target': target, 'model': family, 'rung': rung,
                          'fold': fold, 'decision_point_id': dpids[i], 'patient_id': pids[i],
                          'decision_line': dlines[i], 'candidate_regimen_class': regs[i],
                          'y_true': int(yte[i]), 'y_prob': float(p[i])})


def feature_importance_both_targets(df, drug_cols):
    """Permutation importance for the FULL XGBoost model, for BOTH targets,
    averaged across CV folds (primary seed)."""
    out = {}
    for target in TARGETS:
        d = df[df[target].notna()].copy(); d[target] = d[target].astype(int)
        groups = d['patient_id'].values; y = d[target].values
        sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=PRIMARY_SEED)
        acc = {}
        for tr_idx, te_idx in sgkf.split(d, y, groups):
            tr, te = d.iloc[tr_idx], d.iloc[te_idx]
            pre = FoldPreprocessor(LADDER[5], drug_cols).fit(tr)
            Xtr, Xte = pre.transform(tr), pre.transform(te)
            ytr, yte = tr[target].values.astype(int), te[target].values.astype(int)
            if len(np.unique(yte)) < 2:
                continue
            clf = make_xgb(ytr); clf.fit(Xtr, ytr)
            r = permutation_importance(clf, Xte, yte, n_repeats=8,
                                       random_state=PRIMARY_SEED, scoring='roc_auc')
            for f, v in zip(pre.feature_names_, r.importances_mean):
                acc.setdefault(f, []).append(v)
        imp = pd.DataFrame([{'feature': f, 'importance_mean': np.mean(v),
                             'importance_sd': np.std(v), 'n_folds': len(v)}
                            for f, v in acc.items()])
        out[target] = imp.sort_values('importance_mean', ascending=False).head(25)
    return out


def summarize(per_fold):
    g = per_fold.groupby(['target', 'model', 'rung', 'features'], as_index=False).agg(
        AUROC_mean=('AUROC', 'mean'), AUROC_sd=('AUROC', 'std'),
        AUPRC_mean=('AUPRC', 'mean'), AUPRC_sd=('AUPRC', 'std'),
        Brier_mean=('Brier', 'mean'), Brier_sd=('Brier', 'std'))
    return g.sort_values(['target', 'model', 'rung'])


def no_dxyear_check(df, drug_cols):
    """Re-run the M4-vs-M5 multi-seed delta with diagnosis_year REMOVED, to test
    whether the history effect depends on the (possibly era-confounded) top feature."""
    global NUM_MARKER
    saved = NUM_MARKER[:]
    NUM_MARKER = [c for c in NUM_MARKER if c != 'diagnosis_year']
    _rebuild_ladder()
    rows = []
    try:
        for seed in SEEDS:
            for target in TARGETS:
                pf, _, _, _ = cv_one_seed(df, target, drug_cols, seed)
                s = summarize(pf)
                for family in ['logreg', 'xgb']:
                    m4 = s[(s.model == family) & (s.rung == 4)]
                    m5 = s[(s.model == family) & (s.rung == 5)]
                    if len(m4) and len(m5):
                        rows.append({'seed': seed, 'target': target, 'model': family,
                                     'dAUROC_no_dxyear': m5.AUROC_mean.iloc[0] - m4.AUROC_mean.iloc[0]})
    finally:
        NUM_MARKER = saved
        _rebuild_ladder()
    return pd.DataFrame(rows)


def temporal_validation(df, drug_cols, split_year=2016):
    """Train on diagnosis_year < split_year, test on >= split_year (single split).
    Tests whether the model generalizes across treatment eras rather than learning
    period artifacts. Reports M4 and M5 for both targets."""
    tr = df[df['diagnosis_year'] < split_year].copy()
    te = df[df['diagnosis_year'] >= split_year].copy()
    rows = []
    for target in TARGETS:
        trg = tr[tr[target].notna()].copy(); teg = te[te[target].notna()].copy()
        trg[target] = trg[target].astype(int); teg[target] = teg[target].astype(int)
        if teg[target].nunique() < 2 or len(trg) < 30:
            continue
        for rung in [4, 5]:
            p = fit_predict(rung, 'xgb', trg, teg, drug_cols, target)
            yte = teg[target].values.astype(int)
            rows.append({'target': target, 'rung': rung, 'features': LADDER[rung]['name'],
                         'AUROC': roc_auc_score(yte, p),
                         'AUPRC': average_precision_score(yte, p),
                         'Brier': brier_score_loss(yte, p, pos_label=1),
                         'n_train': len(trg), 'n_test': len(teg)})
    return pd.DataFrame(rows)


def line_specific(per_fold_predictions):
    """Compute M5-vs-M4 AUROC delta separately for line-2 and line-3+ decision points,
    using the saved row-level predictions (primary seed, xgb)."""
    p = per_fold_predictions
    p = p[(p.model == 'xgb')]
    rows = []
    for target in TARGETS:
        for grp, mask in [('line2', p.decision_line == 2), ('line3plus', p.decision_line >= 3)]:
            sub = p[(p.target == target) & mask]
            out = {}
            for rung in [4, 5]:
                r = sub[sub.rung == rung]
                if r['y_true'].nunique() > 1 and len(r) > 10:
                    out[rung] = roc_auc_score(r['y_true'], r['y_prob'])
            if 4 in out and 5 in out:
                rows.append({'target': target, 'group': grp, 'n': int((sub.rung == 5).sum()),
                             'M4_AUROC': out[4], 'M5_AUROC': out[5],
                             'dAUROC': out[5] - out[4]})
    return pd.DataFrame(rows)


def _rebuild_ladder():
    """Rebuild LADDER specs after mutating feature group globals."""
    LADDER[3] = dict(name='+markers', cat=CAT_STATIC+CAT_MARKER, num=NUM_STATIC+NUM_MARKER, regimen=False, drugs=False)
    LADDER[4] = dict(name='+current_regimen', cat=CAT_STATIC+CAT_MARKER+CAT_REGIMEN, num=NUM_STATIC+NUM_MARKER, regimen=True, drugs=True)
    LADDER[5] = dict(name='+history (FULL)', cat=CAT_STATIC+CAT_MARKER+CAT_REGIMEN+HIST_CAT, num=NUM_STATIC+NUM_MARKER+HIST_NUM, regimen=True, drugs=True)


def main(path, tag='nsclc'):
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(path)
    # stable decision-point id (patient can have several): patient + line + original row index
    df = df.reset_index(drop=True)
    df['decision_point_id'] = (df['patient_id'].astype(str) + '_L'
                               + df['decision_line'].astype(str) + '_r' + df.index.astype(str))
    drug_cols = [c for c in df.columns if c.startswith(DRUG_PREFIX) and df[c].sum() > 0]
    print('=' * 72)
    print(f'PHASE 1 [{tag}] | {path} | rows={len(df)} | drugs={len(drug_cols)} | seeds={SEEDS}')
    print('=' * 72)

    # ---- primary seed: full outputs (per-fold, predictions, folds, calibration) ----
    pf_all, pred_all, fold_all, calib_all = [], [], [], {}
    for target in TARGETS:
        pf, pred, fa, calib = cv_one_seed(df, target, drug_cols, PRIMARY_SEED,
                                          collect_preds=True, collect_folds=True)
        pf_all.append(pf); pred_all.append(pred); fold_all.append(fa); calib_all.update(calib)
    pf_primary = pd.concat(pf_all, ignore_index=True)
    predictions = pd.concat(pred_all, ignore_index=True)
    fold_assignments = pd.concat(fold_all, ignore_index=True).drop_duplicates()

    results_main = summarize(pf_primary)

    # ---- NE-as-unfavorable sensitivity (primary seed) ----
    pf_ne = []
    for target in TARGETS:
        d2 = df.copy()
        ne = d2['resp_code'].eq('NE') & d2[target].isna()
        d2.loc[ne, target] = 0
        pf, _, _, _ = cv_one_seed(d2, target, drug_cols, PRIMARY_SEED)
        pf['target'] = target + '__NE_unfavorable'
        pf_ne.append(pf)
    results_ne = summarize(pd.concat(pf_ne, ignore_index=True))

    # ---- multi-seed stability ----
    multi = []
    for seed in SEEDS:
        for target in TARGETS:
            pf, _, _, _ = cv_one_seed(df, target, drug_cols, seed)
            s = summarize(pf)
            for family in ['logreg', 'xgb']:
                m4 = s[(s.model == family) & (s.rung == 4)]
                m5 = s[(s.model == family) & (s.rung == 5)]
                if len(m4) and len(m5):
                    multi.append({
                        'seed': seed, 'target': target, 'model': family,
                        'M4_AUROC': m4.AUROC_mean.iloc[0], 'M5_AUROC': m5.AUROC_mean.iloc[0],
                        'dAUROC': m5.AUROC_mean.iloc[0] - m4.AUROC_mean.iloc[0],
                        'M4_AUPRC': m4.AUPRC_mean.iloc[0], 'M5_AUPRC': m5.AUPRC_mean.iloc[0],
                        'dAUPRC': m5.AUPRC_mean.iloc[0] - m4.AUPRC_mean.iloc[0]})
    multiseed = pd.DataFrame(multi)

    # ---- feature importance, both targets ----
    imp = feature_importance_both_targets(df, drug_cols)

    # ---- Phase 1.1 robustness checks ----
    no_dxy = no_dxyear_check(df, drug_cols)
    temporal = temporal_validation(df, drug_cols, split_year=2016)
    lines = line_specific(predictions)

    # ---- write ----
    sfx = '' if tag == 'nsclc' else f'_{tag}'
    results_main.to_csv(f'{OUTDIR}/results_main{sfx}.csv', index=False)
    results_ne.to_csv(f'{OUTDIR}/results_ne_sensitivity{sfx}.csv', index=False)
    pf_primary.to_csv(f'{OUTDIR}/per_fold_metrics{sfx}.csv', index=False)
    predictions.to_csv(f'{OUTDIR}/predictions{sfx}.csv', index=False)
    fold_assignments.to_csv(f'{OUTDIR}/fold_assignments{sfx}.csv', index=False)
    multiseed.to_csv(f'{OUTDIR}/multiseed_results{sfx}.csv', index=False)
    no_dxy.to_csv(f'{OUTDIR}/sensitivity_no_diagnosis_year{sfx}.csv', index=False)
    temporal.to_csv(f'{OUTDIR}/temporal_validation{sfx}.csv', index=False)
    lines.to_csv(f'{OUTDIR}/line_specific_results{sfx}.csv', index=False)
    for t, im in imp.items():
        im.to_csv(f'{OUTDIR}/feature_importance_{t}{sfx}.csv', index=False)
    for k, c in calib_all.items():
        c.to_csv(f'{OUTDIR}/calibration_{k}{sfx}.csv', index=False)

    _verify_no_leakage(fold_assignments)
    _print(results_main, multiseed, tag)

    # robustness summaries
    key = no_dxy[(no_dxy.target == 'label_objective_response') & (no_dxy.model == 'xgb')]
    if len(key):
        print(f'\n=== No-diagnosis-year sensitivity (objective_response + xgb) ===')
        print(f'  M5-M4 dAUROC without diagnosis_year: mean {key.dAUROC_no_dxyear.mean():+.3f} '
              f'({(key.dAUROC_no_dxyear>0).sum()}/{len(key)} seeds positive)')
    if len(temporal):
        print(f'\n=== Temporal validation (train <2016, test >=2016, xgb) ===')
        for tgt in temporal.target.unique():
            s = temporal[temporal.target == tgt]
            m4 = s[s.rung == 4]['AUROC']; m5 = s[s.rung == 5]['AUROC']
            if len(m4) and len(m5):
                print(f'  {tgt}: M4={m4.iloc[0]:.3f}  M5={m5.iloc[0]:.3f}  '
                      f'dAUROC={m5.iloc[0]-m4.iloc[0]:+.3f}  (n_test={s.n_test.iloc[0]})')
    if len(lines):
        print(f'\n=== Line-specific M5-M4 dAUROC (xgb) ===')
        for _, r in lines.iterrows():
            print(f'  {r.target:<28} {r.group:<10} n={r.n:<4} dAUROC={r.dAUROC:+.3f}')
    print(f'\nFiles written to ./{OUTDIR}/  (tag={tag})')


def _verify_no_leakage(fold_assignments):
    # within a single (seed, target) CV run, each patient must be in exactly one fold.
    # (across targets, folds legitimately differ because NE-dropping removes different rows.)
    dup = fold_assignments.groupby(['seed', 'target', 'patient_id'])['fold'].nunique()
    bad = (dup > 1).sum()
    print(f'\n[leakage check] patients in >1 fold within a (seed,target) run: {bad} (should be 0)')


def _print(results_main, multiseed, tag):
    for target in results_main['target'].unique():
        print(f'\n=== {target} ({tag}) ===')
        sub = results_main[results_main.target == target]
        for family in ['freq_baseline', 'logreg', 'xgb']:
            s = sub[sub.model == family].sort_values('rung')
            if not len(s):
                continue
            print(f'  {family}:')
            for _, r in s.iterrows():
                print(f'    {r.features:<26}AUROC={r.AUROC_mean:.3f}  '
                      f'AUPRC={r.AUPRC_mean:.3f}  Brier={r.Brier_mean:.3f}')
    print('\n=== Multi-seed stability: Model5 - Model4 (dAUROC) ===')
    piv = multiseed.pivot_table(index=['target', 'model'], values='dAUROC',
                                aggfunc=['mean', 'std', 'min', 'max'])
    print(piv.round(3).to_string())
    # headline: objective response + xgb
    key = multiseed[(multiseed.target == 'label_objective_response') & (multiseed.model == 'xgb')]
    if len(key):
        pos = (key.dAUROC > 0).sum()
        print(f'\n  objective_response + xgb: dAUROC>0 in {pos}/{len(key)} seeds '
              f'(mean {key.dAUROC.mean():+.3f}, min {key.dAUROC.min():+.3f}, max {key.dAUROC.max():+.3f})')


if __name__ == '__main__':
    args = sys.argv[1:]
    tag = 'nsclc'
    if '--tag' in args:
        i = args.index('--tag'); tag = args[i+1]; args = args[:i] + args[i+2:]
    path = args[0] if args else 'phase0_out/decision_points_nsclc.csv'
    main(path, tag=tag)

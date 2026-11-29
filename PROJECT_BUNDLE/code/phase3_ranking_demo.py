#!/usr/bin/env python3
"""
Phase 3 - Candidate-regimen ranking DEMONSTRATION (NSCLC, P4-LUCAT)
==================================================================
*** THIS IS A DECISION-SUPPORT DEMONSTRATION, NOT CAUSAL PROOF. ***
We only ever observe the outcome of the ONE regimen the clinician actually gave.
We never observe what would have happened under the other ranked regimens.
Therefore:
  - We do NOT claim a higher-ranked regimen is clinically superior.
  - We do NOT estimate policy value, causal regret, or "the doctor was wrong".
  - Ranking is validated ONLY indirectly (see VALIDATION below).

WHAT THIS DOES
  For each held-out decision point (a patient at line k+1 with fixed history),
  we take the LOCKED Phase 1 Model 5 (objective-response XGBoost) and score every
  candidate regimen in an eligible, training-fold-supported set by swapping the
  candidate-dependent features in (history held fixed), then rank by predicted
  P(objective response). Probabilities are the "reasonably calibrated scores from
  the Phase 1 model" (mild miscalibration at the extremes, per Phase 1).

PRIMARY TARGET : objective response (where Phase 1 showed the stable M5 gain).
SECONDARY      : disease control (descriptive only).
MODEL          : locked Phase 1 Model 5 XGBoost, same fold splits / preprocessing.

CANDIDATE SET (two-level, all support computed INSIDE the training fold only):
  primary  : regimens supported (>=10 in train) at same decision_line + histology
  fallback : same decision_line only, if line+histology yields < MIN_CANDIDATES
  exploratory fallback: support >=5 (flagged) if still too few
  never ranks unsupported / invented regimens; no hard marker masks.

CANDIDATE-DEPENDENT FEATURES recomputed per candidate (critical for correctness):
  candidate_exact_regimen, candidate_regimen_class, cand_drug__* multi-hot,
  cand_reuses_prior_drug, cand_class_seen_before.

VALIDATION (indirect only)
  1. observed-regimen PERCENTILE rank vs observed outcome
     (percentile, not raw rank, to remove candidate-set-size confound);
     effect size = AUC of percentile-rank separating success from failure.
  2. top-k recall among observed successes (recall only; cannot penalise
     highly-ranked unchosen regimens -> unknown counterfactuals).
  3. doctor-choice top-1 match rate (DESCRIPTIVE ONLY).
  4. EGFR/ALK clinical face-validity (consistency, not correctness; ALK exploratory).
  5. candidate-set size distribution.

OUTPUTS (./phase3_out/)
  candidate_library.csv, ranking_predictions.csv, observed_regimen_rank.csv,
  ranking_summary.csv, face_validity_checks.csv, case_studies.txt

USAGE
  python3 phase3_ranking_demo.py phase0_out/decision_points_nsclc.csv
"""
import sys, os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

# reuse the EXACT locked Phase 1 machinery (same preprocessing + model)
from phase1_baseline_ladder import (FoldPreprocessor, make_xgb, LADDER,
                                     PRIMARY_SEED, N_SPLITS, DRUG_PREFIX)

OUTDIR = 'phase3_out'
PRIMARY_TARGET = 'label_objective_response'
SECONDARY_TARGET = 'label_disease_control'
SUPPORT_PRIMARY = 10        # in-fold support to be a candidate
SUPPORT_EXPLORATORY = 5     # flagged exploratory if used
MIN_CANDIDATES = 3
RANK_MODEL = LADDER[5]      # Model 5 (full, with history)


def build_candidate_library(train, drug_cols):
    """From TRAIN rows only: for each (line, histology) and each line, the set of
    exact regimens with adequate support, plus a representative feature template
    (regimen_class + drug multi-hot) for each regimen."""
    # representative template per exact regimen (class + drugs are regimen-intrinsic)
    reg_template = {}
    for reg, g in train.groupby('candidate_exact_regimen'):
        row = g.iloc[0]
        reg_template[reg] = {
            'candidate_regimen_class': row['candidate_regimen_class'],
            **{c: int(row[c]) for c in drug_cols},
        }
    # support tables
    lib_lh = train.groupby(['decision_line', 'histology', 'candidate_exact_regimen']).size()
    lib_l = train.groupby(['decision_line', 'candidate_exact_regimen']).size()
    return reg_template, lib_lh, lib_l


def candidates_for(line, hist, lib_lh, lib_l):
    """Two-level candidate set with scope flag."""
    # primary: line + histology, support >= SUPPORT_PRIMARY
    try:
        s = lib_lh.loc[(line, hist)]
        prim = s[s >= SUPPORT_PRIMARY]
    except KeyError:
        prim = pd.Series(dtype=int)
    if len(prim) >= MIN_CANDIDATES:
        return list(prim.index), 'line+histology', False
    # fallback: line only, support >= SUPPORT_PRIMARY
    try:
        s = lib_l.loc[line]
        fb = s[s >= SUPPORT_PRIMARY]
    except KeyError:
        fb = pd.Series(dtype=int)
    if len(fb) >= MIN_CANDIDATES:
        return list(fb.index), 'line-only', False
    # exploratory fallback: line only, support >= SUPPORT_EXPLORATORY
    try:
        s = lib_l.loc[line]
        ex = s[s >= SUPPORT_EXPLORATORY]
    except KeyError:
        ex = pd.Series(dtype=int)
    return list(ex.index), 'line-only-exploratory', True


def make_candidate_row(base_row, reg, template, drug_cols):
    """Clone a decision-point row but swap in candidate-dependent features for `reg`.
    History features stay fixed; candidate-derived features are recomputed."""
    r = base_row.copy()
    r['candidate_exact_regimen'] = reg
    r['candidate_regimen_class'] = template[reg]['candidate_regimen_class']
    for c in drug_cols:
        r[c] = template[reg][c]
    # recompute candidate-dependent history-interaction features
    cand_drugs = {c.replace(DRUG_PREFIX, '') for c in drug_cols if template[reg][c] == 1}
    prior_drugs = base_row.get('_prior_drug_set', set())
    prior_classes = base_row.get('_prior_class_set', set())
    r['cand_reuses_prior_drug'] = int(bool(cand_drugs & prior_drugs))
    r['cand_class_seen_before'] = int(template[reg]['candidate_regimen_class'] in prior_classes)
    return r


def load_prior_sets(df):
    """Use the EXACT prior drug/class sets emitted by Phase 0 (additive patch),
    instead of reconstructing them. Parses the '|'-joined string columns into sets."""
    df = df.copy()
    df['_prior_drug_set'] = df['prior_drug_set'].fillna('').apply(
        lambda s: set(x for x in str(s).split('|') if x))
    df['_prior_class_set'] = df['prior_regimen_class_set'].fillna('').apply(
        lambda s: set(x for x in str(s).split('|') if x))
    return df


def eligibility_tag(reg_class, row):
    """Clinical molecular eligibility / rationale tag for a candidate regimen.
    NOT a DrugBank/DDI tag (that is Phase 4). Uses exact prior targeted-exposure
    flags from Phase 0. Returns a short tag string."""
    egfr = row['egfr_status']; alk = row['alk_status']
    if reg_class == 'EGFR-TKI':
        if row.get('prior_egfr_tki_progressed', 0) == 1:
            return 'prior progression on EGFR-TKI'
        if egfr == 'positive':
            return 'marker-compatible (EGFR+)'
        if egfr == 'negative':
            return 'marker-discordant (EGFR-negative)'
        return 'marker confirmation needed (EGFR untested)'
    if reg_class == 'ALK-inhibitor':
        if row.get('prior_alk_inhibitor_progressed', 0) == 1:
            return 'prior progression on ALK-inhibitor'
        if alk == 'positive':
            return 'marker-compatible (ALK+)'
        if alk == 'negative':
            return 'marker-discordant (ALK-negative)'
        return 'marker confirmation needed (ALK untested)'
    return ''  # non-targeted regimens carry no molecular eligibility tag here


def coverage_table(df, target, obs):
    """Transparency: how the headline 279 relates to all decision points."""
    d = df[df[target].notna()]
    rows = []
    rows.append(('total_objective_response_decision_points', len(d)))
    scored_ids = set(obs['decision_point_id'])
    rows.append(('points_with_observed_regimen_in_candidate_set', len(scored_ids)))
    core = obs[obs['exploratory'] == 0]
    rows.append(('non_exploratory_points_headline_validation', len(core)))
    rows.append(('exploratory_points_excluded', int((obs['exploratory'] == 1).sum())))
    rows.append(('points_observed_regimen_NOT_in_candidate_set', len(d) - len(scored_ids)))
    rows.append(('--- by decision_line (non-exploratory) ---', ''))
    for ln, g in core.groupby('decision_line'):
        rows.append((f'line_{int(ln)}_points', len(g)))
        rows.append((f'line_{int(ln)}_success', int((g['observed_success'] == 1).sum())))
        rows.append((f'line_{int(ln)}_failure', int((g['observed_success'] == 0).sum())))
    cov = pd.DataFrame(rows, columns=['metric', 'value'])
    # histology breakdown as separate rows
    hist_rows = []
    for h, g in core.groupby('histology'):
        hist_rows.append({'metric': f'histology::{h}', 'value': len(g)})
    return pd.concat([cov, pd.DataFrame(hist_rows)], ignore_index=True)


def outcome_str(code):
    return {'RC': 'complete response', 'PR': 'partial response', 'EE': 'stable disease',
            'RP': 'progression', 'NR': 'no response', 'NE': 'not evaluable'}.get(code, code)


def main(path):
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(path)
    df = df.reset_index(drop=True)
    df['decision_point_id'] = (df['patient_id'].astype(str) + '_L'
                               + df['decision_line'].astype(str) + '_r' + df.index.astype(str))
    drug_cols = [c for c in df.columns if c.startswith(DRUG_PREFIX) and df[c].sum() > 0]
    df = load_prior_sets(df)

    target = PRIMARY_TARGET
    d = df[df[target].notna()].copy()
    d[target] = d[target].astype(int)
    groups = d['patient_id'].values
    y = d[target].values
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=PRIMARY_SEED)

    lib_rows, rank_rows, obs_rows = [], [], []

    for fold, (tr_idx, te_idx) in enumerate(sgkf.split(d, y, groups)):
        tr, te = d.iloc[tr_idx].copy(), d.iloc[te_idx].copy()
        # fit locked Model 5 on this training fold (same preprocessing as Phase 1)
        pre = FoldPreprocessor(RANK_MODEL, drug_cols).fit(tr)
        clf = make_xgb(tr[target].values.astype(int))
        clf.fit(pre.transform(tr), tr[target].values.astype(int))

        reg_template, lib_lh, lib_l = build_candidate_library(tr, drug_cols)

        # record candidate library (per line+histology cell present in test fold)
        seen_cells = set()
        for _, row in te.iterrows():
            cell = (row['decision_line'], row['histology'])
            if cell in seen_cells:
                continue
            seen_cells.add(cell)
            cands, scope, expl = candidates_for(row['decision_line'], row['histology'], lib_lh, lib_l)
            for reg in cands:
                supp = (lib_lh.get((row['decision_line'], row['histology'], reg), 0)
                        if scope == 'line+histology' else lib_l.get((row['decision_line'], reg), 0))
                lib_rows.append({'fold': fold, 'decision_line': row['decision_line'],
                                 'histology': row['histology'], 'candidate_exact_regimen': reg,
                                 'candidate_regimen_class': reg_template[reg]['candidate_regimen_class'],
                                 'support_count_train': int(supp), 'candidate_scope_used': scope,
                                 'exploratory': int(expl)})

        # rank candidates for every test decision point
        for _, row in te.iterrows():
            cands, scope, expl = candidates_for(row['decision_line'], row['histology'], lib_lh, lib_l)
            if len(cands) < 1:
                continue
            cand_rows = [make_candidate_row(row, reg, reg_template, drug_cols) for reg in cands]
            cand_df = pd.DataFrame(cand_rows)
            probs = clf.predict_proba(pre.transform(cand_df))[:, 1]
            order = np.argsort(-probs)
            ranked = [(cands[i], probs[i]) for i in order]
            n = len(ranked)
            for rank, (reg, p) in enumerate(ranked, start=1):
                rcls = reg_template[reg]['candidate_regimen_class']
                rank_rows.append({'decision_point_id': row['decision_point_id'],
                                  'patient_id': row['patient_id'], 'fold': fold,
                                  'decision_line': row['decision_line'], 'histology': row['histology'],
                                  'egfr_status': row['egfr_status'], 'alk_status': row['alk_status'],
                                  'candidate_exact_regimen': reg,
                                  'candidate_regimen_class': rcls,
                                  'molecular_eligibility_tag': eligibility_tag(rcls, row),
                                  'pred_objresp_prob': float(p), 'rank': rank, 'n_candidates': n,
                                  'candidate_scope_used': scope, 'exploratory': int(expl)})
            # observed regimen rank (if the actually-given regimen is in the candidate set)
            obs_reg = row['candidate_exact_regimen']
            ranks_map = {reg: rk for rk, (reg, _) in enumerate(ranked, start=1)}
            if obs_reg in ranks_map:
                rk = ranks_map[obs_reg]
                pct = 1.0 - (rk - 1) / n if n > 1 else 1.0   # 1.0 = top, 0.0 = bottom
                obs_rows.append({'decision_point_id': row['decision_point_id'],
                                 'patient_id': row['patient_id'], 'fold': fold,
                                 'decision_line': row['decision_line'], 'histology': row['histology'],
                                 'observed_regimen': obs_reg, 'observed_code': row['resp_code'],
                                 'observed_success': int(row[target]),
                                 'observed_rank': rk, 'n_candidates': n,
                                 'percentile_rank': pct,
                                 'in_top1': int(rk <= 1), 'in_top3': int(rk <= 3),
                                 'in_top5': int(rk <= 5),
                                 'candidate_scope_used': scope, 'exploratory': int(expl)})

    lib_df = pd.DataFrame(lib_rows).drop_duplicates()
    rank_df = pd.DataFrame(rank_rows)
    obs_df = pd.DataFrame(obs_rows)

    summary, face = analyze(obs_df, rank_df)
    coverage = coverage_table(df, target, obs_df)
    case_text = case_studies(rank_df, obs_df, df)

    lib_df.to_csv(f'{OUTDIR}/candidate_library.csv', index=False)
    rank_df.to_csv(f'{OUTDIR}/ranking_predictions.csv', index=False)
    obs_df.to_csv(f'{OUTDIR}/observed_regimen_rank.csv', index=False)
    summary.to_csv(f'{OUTDIR}/ranking_summary.csv', index=False)
    face.to_csv(f'{OUTDIR}/face_validity_checks.csv', index=False)
    coverage.to_csv(f'{OUTDIR}/ranking_coverage_table.csv', index=False)
    open(f'{OUTDIR}/case_studies.txt', 'w').write(case_text)

    _print(summary, face, obs_df)
    print('\n--- ranking_coverage_table (head) ---')
    print(coverage.head(12).to_string(index=False))
    print(f'\nFiles written to ./{OUTDIR}/')


def analyze(obs, rank):
    rows = []
    # exclude exploratory-scope points from the headline numbers
    core = obs[obs['exploratory'] == 0]
    succ = core[core['observed_success'] == 1]
    fail = core[core['observed_success'] == 0]
    # primary: percentile-rank separation (success should rank higher)
    sep_auc = np.nan
    if len(succ) > 0 and len(fail) > 0:
        yv = np.r_[np.ones(len(succ)), np.zeros(len(fail))]
        sv = np.r_[succ['percentile_rank'].values, fail['percentile_rank'].values]
        sep_auc = roc_auc_score(yv, sv)
    rows.append(('n_decision_points_scored', len(core)))
    rows.append(('observed_regimen_in_candidate_set', len(core)))
    rows.append(('median_percentile_rank_success', round(succ['percentile_rank'].median(), 3) if len(succ) else np.nan))
    rows.append(('median_percentile_rank_failure', round(fail['percentile_rank'].median(), 3) if len(fail) else np.nan))
    rows.append(('separation_auc_success_vs_failure', round(sep_auc, 3)))
    rows.append(('median_observed_rank_success', succ['observed_rank'].median() if len(succ) else np.nan))
    rows.append(('median_observed_rank_failure', fail['observed_rank'].median() if len(fail) else np.nan))
    # top-k recall among observed successes
    rows.append(('topk_recall_success_top1', round(succ['in_top1'].mean(), 3) if len(succ) else np.nan))
    rows.append(('topk_recall_success_top3', round(succ['in_top3'].mean(), 3) if len(succ) else np.nan))
    rows.append(('topk_recall_success_top5', round(succ['in_top5'].mean(), 3) if len(succ) else np.nan))
    # doctor-choice match rate (DESCRIPTIVE ONLY)
    rows.append(('doctor_top1_match_rate_DESCRIPTIVE', round(core['in_top1'].mean(), 3) if len(core) else np.nan))
    # candidate-set sizes
    rows.append(('median_candidate_set_size', int(core['n_candidates'].median()) if len(core) else np.nan))
    rows.append(('mean_candidate_set_size', round(core['n_candidates'].mean(), 2) if len(core) else np.nan))
    rows.append(('pct_points_using_line_histology_scope',
                 round((core['candidate_scope_used'] == 'line+histology').mean(), 3) if len(core) else np.nan))
    rows.append(('n_exploratory_points_excluded', int((obs['exploratory'] == 1).sum())))
    summary = pd.DataFrame(rows, columns=['metric', 'value'])

    # ---- face validity (sequencing-aware; EGFR reportable, ALK exploratory) ----
    # IMPORTANT: decision points are line 2+. EGFR+ patients usually receive their
    # EGFR-TKI at line 1 and then progress, so a naive "EGFR+ -> rank TKI high"
    # expectation is clinically WRONG here. The meaningful check conditions on
    # whether the patient has ALREADY been exposed to that targeted class.
    f = []

    def best_class_percentile(rk, dpids, cls):
        """Per decision point: percentile of the best-ranked candidate of `cls`."""
        vals = []
        for dpid in dpids:
            s = rk[rk['decision_point_id'] == dpid]
            c = s[s['candidate_regimen_class'] == cls]
            if len(c):
                n = int(s['n_candidates'].iloc[0])
                best = int(c['rank'].min())
                vals.append(1.0 - (best - 1) / n if n > 1 else 1.0)
        return vals

    rk = rank.copy()
    # EGFR-TKI, split by whether the patient has EXACT prior-TKI progression (from Phase 0).
    # Merge the exact prior flags from the source rows onto ranking rows by decision_point_id.
    flags = obs[['decision_point_id']].drop_duplicates()
    egfr_pos_dpids = rk[rk['egfr_status'] == 'positive']['decision_point_id'].unique()
    egfr_neg_dpids = rk[rk['egfr_status'].isin(['negative', 'untested'])]['decision_point_id'].unique()
    v_pos = best_class_percentile(rk, egfr_pos_dpids, 'EGFR-TKI')
    v_neg = best_class_percentile(rk, egfr_neg_dpids, 'EGFR-TKI')
    f.append({'check': 'EGFR-TKI best-percentile when EGFR+ (line 2+ next-line setting)',
              'n': len(v_pos), 'mean_percentile': round(np.mean(v_pos), 3) if v_pos else np.nan,
              'exploratory': 0})
    f.append({'check': 'EGFR-TKI best-percentile when EGFR-neg/untested',
              'n': len(v_neg), 'mean_percentile': round(np.mean(v_neg), 3) if v_neg else np.nan,
              'exploratory': 0})
    # split EGFR+ by exact prior-TKI progression, where that flag is available on the tag
    prog_tag = rk[rk['molecular_eligibility_tag'] == 'prior progression on EGFR-TKI']['decision_point_id'].unique()
    compat_tag = rk[rk['molecular_eligibility_tag'] == 'marker-compatible (EGFR+)']['decision_point_id'].unique()
    v_prog = best_class_percentile(rk, prog_tag, 'EGFR-TKI')
    v_compat = best_class_percentile(rk, compat_tag, 'EGFR-TKI')
    f.append({'check': 'EGFR-TKI percentile when EGFR+ AND prior-TKI progression (should be LOW)',
              'n': len(v_prog), 'mean_percentile': round(np.mean(v_prog), 3) if v_prog else np.nan,
              'exploratory': 0})
    f.append({'check': 'EGFR-TKI percentile when EGFR+ AND TKI-naive (compatible)',
              'n': len(v_compat), 'mean_percentile': round(np.mean(v_compat), 3) if v_compat else np.nan,
              'exploratory': 0})
    alk_pos_dpids = rk[rk['alk_status'] == 'positive']['decision_point_id'].unique()
    v_alk = best_class_percentile(rk, alk_pos_dpids, 'ALK-inhibitor')
    f.append({'check': 'ALK-inhibitor best-percentile when ALK+ (EXPLORATORY, small n)',
              'n': len(v_alk), 'mean_percentile': round(np.mean(v_alk), 3) if v_alk else np.nan,
              'exploratory': 1})
    # positive control that SHOULD hold: a regimen the patient already progressed on
    # (cand_class_seen_before) should rank lower than novel options, on average.
    seen = rk[rk['candidate_regimen_class'].notna()].copy()
    # use cand reuse flag captured in ranking rows? recompute via merge on observed not needed;
    # report mean percentile of candidates whose class was used before vs not, if available
    face = pd.DataFrame(f)
    return summary, face


def case_studies(rank, obs, df, n=3):
    lines = ['ANONYMIZED CASE STUDIES (decision-support demonstration only;',
             'the top-ranked regimen is NOT claimed to be clinically superior).',
             'Each candidate shows its molecular eligibility/rationale tag where applicable.', '']
    picks = []
    s = obs[(obs['observed_success'] == 1) & (obs['exploratory'] == 0)].sort_values('percentile_rank', ascending=False)
    if len(s): picks.append(('Observed success, ranked near top', s.iloc[0]['decision_point_id']))
    # a case where a targeted therapy carries a visible eligibility tag (discordant or prior-progression)
    tagged = rank[(rank['molecular_eligibility_tag'].str.contains('discordant|prior progression', na=False)) & (rank['rank'] <= 3)]
    if len(tagged): picks.append(('Targeted therapy ranked high BUT flagged by eligibility tag', tagged.iloc[0]['decision_point_id']))
    l = obs[(obs['decision_line'] >= 3) & (obs['exploratory'] == 0)]
    if len(l): picks.append(('Later-line (line 3+) decision point', l.iloc[0]['decision_point_id']))

    seen = set()
    for title, dpid in picks:
        if dpid in seen:
            continue
        seen.add(dpid)
        sub = rank[rank['decision_point_id'] == dpid].sort_values('rank')
        if not len(sub):
            continue
        meta = sub.iloc[0]
        orow = obs[obs['decision_point_id'] == dpid]
        lines.append(f'--- {title} ---')
        lines.append(f'  context: line {int(meta["decision_line"])}, {meta["histology"]}, '
                     f'EGFR={meta["egfr_status"]}, ALK={meta["alk_status"]} '
                     f'(candidate scope: {meta["candidate_scope_used"]})')
        lines.append(f'  model-ranked candidate regimens (predicted objective-response prob):')
        for _, rr in sub.head(5).iterrows():
            tag = f'  [{rr["molecular_eligibility_tag"]}]' if rr['molecular_eligibility_tag'] else ''
            star = ''
            if len(orow) and rr['candidate_exact_regimen'] == orow.iloc[0]['observed_regimen']:
                star = f'  <- ACTUALLY GIVEN; observed: {outcome_str(orow.iloc[0]["observed_code"])}'
            lines.append(f'    {rr["rank"]}. {rr["candidate_exact_regimen"]:<30} '
                         f'p={rr["pred_objresp_prob"]:.3f}{tag}{star}')
        lines.append('')
        if len(seen) >= n:
            break
    return '\n'.join(lines)


def _print(summary, face, obs):
    print('=' * 66)
    print('PHASE 3 RANKING DEMONSTRATION (objective response, locked Model 5)')
    print('=' * 66)
    print('\n--- ranking_summary ---')
    print(summary.to_string(index=False))
    print('\n--- face_validity_checks ---')
    print(face.to_string(index=False))
    print('\nNOTE: decision-support demonstration only; unchosen-regimen outcomes')
    print('are unobserved, so no claim of clinical superiority is made.')


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'phase0_out/decision_points_nsclc.csv'
    main(path)

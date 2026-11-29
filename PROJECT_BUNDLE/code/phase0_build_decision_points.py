#!/usr/bin/env python3
"""
Phase 0 - Decision-point dataset construction for P4-LUCAT
==========================================================
Turns the flat per-patient P4-LUCAT export into a LEAKAGE-CONTROLLED,
time-indexed set of next-line decision points for history-aware
next-line NSCLC response prediction.

This is the core novelty artifact of the project. It does NOT need DrugBank.

KEY DESIGN RULES (each maps to a reviewer concern we already identified):
  * Strict timing: a feature is admissible only if its timestamp <= t_decision
    (the start date of line k+1). Forbidden post-decision fields are never
    emitted at all (dropped at the schema level, not "trusted to be unused").
  * Survivor bias is made explicit: the population for transition k->k+1 is
    "patients who reached a documented next-line decision". We emit an
    attrition table rather than silently filtering.
  * "untested" molecular status is modelled explicitly (3-state) PLUS a
    `tested` indicator and diagnosis year, because untested is NOT random.
  * Rare-regimen collapsing (OTHER_RARE_REGIMEN) is *deliberately NOT done here*.
    It must happen INSIDE each CV training fold to avoid leaking full-dataset
    frequencies. Phase 0 stores raw exact regimens + raw counts only.
  * Three regimen representations are emitted (hybrid plan):
        candidate_exact_regimen   (string, drug-set joined by '+')
        candidate_regimen_class   (coarse clinical class)
        candidate_drug_<DRUG>     (multi-hot columns, one per drug in vocab)

OUTPUTS (written to ./phase0_out/):
  decision_points.csv          one row per (patient, transition k->k+1)
  line1_points.csv             one row per patient with a line-1 record (static task)
  attrition_table.csv          patient flow / survivor-bias accounting
  missingness_table.csv        included-vs-excluded covariate comparison
  regimen_counts.csv           raw exact-regimen and class frequencies (whole data)
  data_dictionary.csv          every emitted column + whether it is input/label/meta
  console diagnostics          counts per transition, per class, per line x class

USAGE:
  python3 phase0_build_decision_points.py P4-LUCAT_Research_Data_pub.csv
"""

import sys, os, ast, json
from datetime import datetime
from collections import Counter, defaultdict
import pandas as pd
import numpy as np

# ----------------------------------------------------------------------
# 0. Config
# ----------------------------------------------------------------------
SEP = ';'
MAX_LINES = 8                      # phartreat / schema / response go 1..8
MODEL_TRANSITIONS = [1, 2, 3]      # we model k->k+1 for k in {1,2,3} (line 4+ too sparse)
OUTDIR = 'phase0_out'

# ----- NSCLC cohort definition (editable; review with clinician) -------------
# Histologies EXCLUDED from the NSCLC-only main analysis. We still emit an
# all-lung-cancer file for the sensitivity analysis.
NON_NSCLC_HISTOLOGY = {
    'Small cell carcinoma  (microcytic)',
    'Large cell neuroendocrine carcinoma',
}

# ----- Drug-name normalization (strip trial-arm labels / placeholders) -------
# Maps raw schema tokens -> clean drug name, or to None to drop the token.
# Anything not listed passes through unchanged.
DRUG_NAME_FIXES = {
    '-': None,
    'Bevacizumab vs Placebo': 'Bevacizumab',
    'Pembrolizumab vs placebo': 'Pembrolizumab',
    'Durvalumab(MEDI4736) vs Placebo': 'Durvalumab (MEDI4736)',
    'Demcizumab vs Placebo': 'Demcizumab',
    'Onartuzumab (MetMAb) vs Placebo': 'Onartuzumab (MetMAb)',
    'Veliparib(ABT-888) vs Placebo': 'Veliparib(ABT-888)',
}


def clean_drug_name(name):
    """Normalize a raw drug token. Returns cleaned name or None if it should be dropped."""
    if name is None:
        return None
    n = str(name).strip()
    if n in DRUG_NAME_FIXES:
        return DRUG_NAME_FIXES[n]
    if n in ('', '-', 'Other', 'Otro'):
        return None
    return n

# Response coding (dual targets, decided earlier)
#   disease control  : RC/PR/EE  vs  RP/NR     (NE handled via sensitivity flag)
#   objective response: RC/PR    vs  EE/RP/NR  (NE handled via sensitivity flag)
DISEASE_CONTROL_POS = {'RC', 'PR', 'EE'}
DISEASE_CONTROL_NEG = {'RP', 'NR'}
OBJECTIVE_POS       = {'RC', 'PR'}
OBJECTIVE_NEG       = {'EE', 'RP', 'NR'}
# 'NE' (not evaluable) is kept as its own value so Phase 2 can run NE sensitivity.

DATE_FMT = '%d/%m/%Y'

# Coarse regimen-class mapping. Drug-level -> class. Kept deliberately simple
# and auditable; refine with your professor. Anything unmapped -> 'Other/Unknown'.
TARGETED_EGFR = {'Erlotinib', 'Gefitinib', 'Afatinib', 'Osimertinib'}
TARGETED_ALK  = {'Crizotinib', 'Alectinib', 'Brigatinib', 'Ceritinib', 'Lorlatinib'}
IMMUNO        = {'Nivolumab', 'Pembrolizumab', 'Atezolizumab', 'Durvalumab (MEDI4736)',
                 'Ipilimumab', 'Pembrolizumab vs placebo', 'Durvalumab'}
PLATINUM      = {'Carboplatin', 'Cisplatin'}
ANTIANGIO     = {'Bevacizumab', 'Nintedanib', 'Ramucirumab'}


# ----------------------------------------------------------------------
# 1. Helpers
# ----------------------------------------------------------------------
def parse_list(cell):
    """schema/comorbidity cells are python-list-literal strings or single strings."""
    if pd.isna(cell):
        return []
    s = str(cell).strip()
    if s.startswith('['):
        try:
            return [str(x).strip() for x in ast.literal_eval(s) if str(x).strip()]
        except Exception:
            return []
    return [s] if s else []


def parse_date(cell):
    if pd.isna(cell):
        return None
    s = str(cell).strip()
    if not s:
        return None
    try:
        return datetime.strptime(s, DATE_FMT)
    except Exception:
        return None


def resp_code(cell):
    """'RP - C1275833' -> 'RP'; None if missing."""
    if pd.isna(cell):
        return None
    return str(cell).split(' - ')[0].strip() or None


def regimen_drugs(row, i):
    """Drug-set for line i from schema{i}; returns sorted tuple (may be empty).
    Drug names are normalized (trial-arm labels stripped, placeholders dropped)."""
    raw = parse_list(row.get(f'schema{i}'))
    drugs = [clean_drug_name(d) for d in raw]
    drugs = [d for d in drugs if d]  # drop None/empty after cleaning
    return tuple(sorted(set(drugs)))


def regimen_class(drug_tuple):
    """Map a drug-set to one coarse clinical class. Order of checks matters."""
    if not drug_tuple:
        return 'None/Unknown'
    s = set(drug_tuple)
    has_plat = bool(s & PLATINUM)
    has_egfr = bool(s & TARGETED_EGFR)
    has_alk  = bool(s & TARGETED_ALK)
    has_io   = bool(s & IMMUNO)
    n = len(s)

    if has_egfr and n == 1:
        return 'EGFR-TKI'
    if has_alk and n == 1:
        return 'ALK-inhibitor'
    if has_io and has_plat:
        return 'Chemo-immunotherapy'
    if has_io and not (s - IMMUNO):
        return 'Immunotherapy'
    if has_plat and n >= 2:
        return 'Platinum-doublet'
    if has_plat and n == 1:
        return 'Platinum-single'
    if n == 1:
        return 'Single-agent-chemo'
    return 'Multi-agent-chemo'


def disease_control_label(code):
    if code in DISEASE_CONTROL_POS:
        return 1
    if code in DISEASE_CONTROL_NEG:
        return 0
    return np.nan  # NE or unknown -> handled in sensitivity analysis


def objective_label(code):
    if code in OBJECTIVE_POS:
        return 1
    if code in OBJECTIVE_NEG:
        return 0
    return np.nan


def collect_markers(row):
    """Return dict marker -> result_string from molmar{i}/result{i} pairs."""
    out = {}
    for i in range(1, 9):
        m = row.get(f'molmar{i}')
        r = row.get(f'result{i}')
        if pd.notna(m):
            out[str(m).strip()] = (str(r).strip() if pd.notna(r) else 'NA')
    return out


def egfr_status(markers):
    if 'EGFR' not in markers:
        return 'untested'
    v = markers['EGFR'].lower()
    if 'exon' in v or 'positive' in v or 'mut' in v:
        return 'positive'
    if 'negative' in v:
        return 'negative'
    return 'tested_other'


def alk_status(markers):
    if 'ALK' not in markers:
        return 'untested'
    v = markers['ALK'].lower()
    if 'traslocated' in v and 'non' not in v:   # "Traslocated FISH" = positive
        return 'positive'
    if 'non-traslocated' in v or 'negative' in v:
        return 'negative'
    return 'tested_other'


# ----------------------------------------------------------------------
# 2. Build all line records per patient (with timing)
# ----------------------------------------------------------------------
def build_line_records(row):
    """List of dicts, one per line that has at least a regimen OR a response."""
    recs = []
    for i in range(1, MAX_LINES + 1):
        drugs = regimen_drugs(row, i)
        code  = resp_code(row.get(f'response_pharmtreat{i}_CUI'))
        start = parse_date(row.get(f'phartreatstartdate{i}'))
        end   = parse_date(row.get(f'phartreatenddate{i}'))
        tox   = row.get(f'toxicity_pharmtreat{i}')
        if not drugs and code is None and start is None:
            continue
        recs.append({
            'line': i,
            'drugs': drugs,
            'regimen_class': regimen_class(drugs),
            'resp_code': code,
            'start': start,
            'end': end,
            'toxicity_recorded': pd.notna(tox),
        })
    return recs


# ----------------------------------------------------------------------
# 3. Main extraction
# ----------------------------------------------------------------------
def main(path):
    os.makedirs(OUTDIR, exist_ok=True)
    df = pd.read_csv(path, sep=SEP, dtype=str)
    N = len(df)

    # ----- drug vocabulary (for multi-hot). From schema cols, whole data.
    drug_vocab = set()
    for _, row in df.iterrows():
        for i in range(1, MAX_LINES + 1):
            drug_vocab |= set(regimen_drugs(row, i))
    drug_vocab = sorted(drug_vocab)

    # ----- accumulators
    dp_rows = []          # next-line decision points
    l1_rows = []          # line-1 static points
    attrition = Counter()
    exact_counter = Counter()
    class_counter = Counter()
    line_class_counter = Counter()
    line_exact_counter = Counter()
    # for missingness table
    incl_patient_ids, excl_patient_ids = set(), set()

    for pid, row in df.iterrows():
        recs = build_line_records(row)
        by_line = {r['line']: r for r in recs}

        attrition['patients_total'] += 1
        if 1 in by_line and by_line[1]['drugs']:
            attrition['patients_with_line1_regimen'] += 1

        # ---------- Line-1 static prediction points ----------
        if 1 in by_line and by_line[1]['drugs'] and by_line[1]['resp_code'] is not None:
            r1 = by_line[1]
            l1_rows.append(_emit_row(
                pid, row, decision_line=1, prev_recs=[], cand=r1,
                drug_vocab=drug_vocab, t_decision=r1['start']))

        # ---------- Next-line decision points (k -> k+1) ----------
        patient_contributed = False
        for k in MODEL_TRANSITIONS:
            kp1 = k + 1
            if k not in by_line or kp1 not in by_line:
                continue
            prev = by_line[k]
            cand = by_line[kp1]
            # require: previous line has a response (history signal) AND
            #          candidate line has BOTH a regimen and a response (label)
            if prev['resp_code'] is None:
                attrition[f'skip_t{k}_no_prev_response'] += 1
                continue
            if not cand['drugs'] or cand['resp_code'] is None:
                attrition[f'skip_t{k}_no_candidate_regimen_or_label'] += 1
                continue

            t_decision = cand['start']  # may be None -> conservative handling below
            prev_recs = [by_line[j] for j in range(1, kp1) if j in by_line]

            dp_rows.append(_emit_row(
                pid, row, decision_line=kp1, prev_recs=prev_recs, cand=cand,
                drug_vocab=drug_vocab, t_decision=t_decision))

            exact_counter['+'.join(cand['drugs'])] += 1
            class_counter[cand['regimen_class']] += 1
            line_class_counter[(kp1, cand['regimen_class'])] += 1
            line_exact_counter[(kp1, '+'.join(cand['drugs']))] += 1
            patient_contributed = True
            attrition[f'decision_points_t{k}'] += 1

        if patient_contributed:
            incl_patient_ids.add(pid)
        else:
            excl_patient_ids.add(pid)

    # ----- assemble frames
    dp = pd.DataFrame(dp_rows)
    l1 = pd.DataFrame(l1_rows)

    # ----- attrition table
    attr_df = pd.DataFrame(sorted(attrition.items()), columns=['attrition_step', 'count'])

    # ----- missingness / included-vs-excluded comparison (survivor bias check)
    miss = _missingness_table(df, incl_patient_ids, excl_patient_ids)

    # ----- regimen counts (RAW, whole-data; collapsing happens later in-fold)
    rc_rows = [{'level': 'exact', 'key': k, 'count': v} for k, v in exact_counter.most_common()]
    rc_rows += [{'level': 'class', 'key': k, 'count': v} for k, v in class_counter.most_common()]
    rc_df = pd.DataFrame(rc_rows)

    # ----- write
    dp.to_csv(f'{OUTDIR}/decision_points_all_lung.csv', index=False)
    # NSCLC-only main-analysis file (sensitivity analysis uses the all-lung file)
    dp_nsclc = dp[dp['is_nsclc'] == 1].copy()
    dp_nsclc.to_csv(f'{OUTDIR}/decision_points_nsclc.csv', index=False)
    l1_nsclc = l1[l1['is_nsclc'] == 1].copy() if len(l1) else l1
    l1.to_csv(f'{OUTDIR}/line1_points_all_lung.csv', index=False)
    l1_nsclc.to_csv(f'{OUTDIR}/line1_points_nsclc.csv', index=False)
    attr_df.to_csv(f'{OUTDIR}/attrition_table.csv', index=False)
    miss.to_csv(f'{OUTDIR}/missingness_table.csv', index=False)
    rc_df.to_csv(f'{OUTDIR}/regimen_counts.csv', index=False)
    _write_data_dictionary(dp, drug_vocab)

    # ----- diagnostics
    _print_diagnostics(dp, l1, attrition, class_counter, exact_counter,
                       line_class_counter, line_exact_counter, drug_vocab)


def _emit_row(pid, row, decision_line, prev_recs, cand, drug_vocab, t_decision):
    """Build one decision-point row. ONLY pre-decision info is included."""
    markers = collect_markers(row)
    d = {
        # ----- meta (not features) -----
        'patient_id': pid,
        'decision_line': decision_line,        # the line being predicted (k+1)
        't_decision': t_decision.strftime(DATE_FMT) if t_decision else '',
        't_decision_missing': int(t_decision is None),

        # ----- baseline covariates (known at diagnosis; pre-decision) -----
        'gender': row.get('Gender'),
        'age_group': row.get('AgeGroup'),
        'smoking': row.get('smokinghabit'),
        'stage_initial': row.get('inistage'),
        'histology': row.get('histology'),
        'comorbidity_any': row.get('comorind'),
        'n_comorbidity': len(parse_list(row.get('comorbidity'))),
        'diagnosis_year': (parse_date(row.get('diagnosisdate')).year
                           if parse_date(row.get('diagnosisdate')) else np.nan),
        'is_nsclc': int(str(row.get('histology')).strip() not in NON_NSCLC_HISTOLOGY),

        # ----- molecular: 3-state + tested indicator (untested is informative) -----
        'egfr_status': egfr_status(markers),
        'alk_status': alk_status(markers),
        'molmar_tested': 1 if str(row.get('molmarind')).strip() == 'Yes' else 0,
        'pdl1_value': row.get('positividad_pdl1') if pd.notna(row.get('positividad_pdl1')) else '',

        # ----- candidate regimen: three representations -----
        'candidate_exact_regimen': '+'.join(cand['drugs']) if cand['drugs'] else 'NONE',
        'candidate_regimen_class': cand['regimen_class'],

        # ----- label (dual) -----
        'resp_code': cand['resp_code'],
        'label_disease_control': disease_control_label(cand['resp_code']),
        'label_objective_response': objective_label(cand['resp_code']),
    }

    # candidate drug multi-hot
    cand_set = set(cand['drugs'])
    for dr in drug_vocab:
        d[f'cand_drug__{dr}'] = int(dr in cand_set)

    # ----- treatment HISTORY features (strictly from lines < decision_line) -----
    hist = [r for r in prev_recs if r['line'] < decision_line]
    d['n_prior_lines'] = len(hist)

    # prior responses (only lines whose end-date <= t_decision, or no timing conflict)
    prior_codes = []
    prior_drug_union = set()
    prior_classes = []
    any_prior_progression = 0
    for r in hist:
        # conservative timing: include a prior line's outcome only if it plausibly
        # precedes the decision. If t_decision known and prior end known, require end<=t_decision.
        if t_decision is not None and r['end'] is not None and r['end'] > t_decision:
            continue
        if r['resp_code'] is not None:
            prior_codes.append(r['resp_code'])
            if r['resp_code'] == 'RP':   # progression on a prior line
                any_prior_progression = 1
        prior_drug_union |= set(r['drugs'])
        prior_classes.append(r['regimen_class'])

    d['prior_any_progression'] = any_prior_progression
    d['prior_best_was_response'] = int(any(c in OBJECTIVE_POS for c in prior_codes))
    d['prior_last_code'] = prior_codes[-1] if prior_codes else ''
    d['n_prior_distinct_drugs'] = len(prior_drug_union)
    d['prior_platinum_exposed'] = int(bool(prior_drug_union & PLATINUM))
    d['prior_io_exposed'] = int(bool(prior_drug_union & IMMUNO))

    # prior-failure signal vs the CANDIDATE: does candidate reuse a previously-progressed drug/class?
    cand_class = cand['regimen_class']
    d['cand_reuses_prior_drug'] = int(bool(cand_set & prior_drug_union))
    d['cand_class_seen_before'] = int(cand_class in prior_classes)

    # progression recorded BEFORE this decision (from fecrelprog dates)
    d['progression_before_decision'] = _progression_before(row, t_decision)

    # ===== ADDITIVE METADATA for Phase 3 ranking (NOT used by Phase 1) =====
    # Exact prior drug-set / class-set, and targeted-therapy exposure+progression.
    # These reuse the SAME prior_drug_union / prior_classes / hist already computed
    # above; they add columns only and do not modify any existing feature.
    d['prior_drug_set'] = '|'.join(sorted(prior_drug_union))
    d['prior_regimen_class_set'] = '|'.join(sorted(set(prior_classes)))
    # targeted-therapy exposure (any prior line whose drug-set intersects the class)
    egfr_exposed = egfr_progressed = 0
    alk_exposed = alk_progressed = 0
    for r in hist:
        if t_decision is not None and r['end'] is not None and r['end'] > t_decision:
            continue
        ds = set(r['drugs'])
        if ds & TARGETED_EGFR:
            egfr_exposed = 1
            if r['resp_code'] == 'RP':
                egfr_progressed = 1
        if ds & TARGETED_ALK:
            alk_exposed = 1
            if r['resp_code'] == 'RP':
                alk_progressed = 1
    d['prior_egfr_tki_exposed'] = egfr_exposed
    d['prior_egfr_tki_progressed'] = egfr_progressed
    d['prior_alk_inhibitor_exposed'] = alk_exposed
    d['prior_alk_inhibitor_progressed'] = alk_progressed

    return d


def _progression_before(row, t_decision):
    """Count progression events with date <= t_decision. Conservative if t_decision missing."""
    if t_decision is None:
        return 0  # cannot verify timing -> do not assert progression (avoid leakage)
    cnt = 0
    for i in range(1, 7):
        dt = parse_date(row.get(f'fecrelprog{i}'))
        if dt is not None and dt <= t_decision:
            cnt += 1
    return cnt


def _missingness_table(df, incl_ids, excl_ids):
    """Compare included vs excluded patients on key covariates (survivor-bias check)."""
    def summarize(ids, name):
        sub = df.loc[sorted(ids)]
        out = {'group': name, 'n': len(sub)}
        # stage distribution (top categories)
        for stg in ['IV', 'IIIA', 'IIIB', 'IB', 'IA']:
            out[f'stage_{stg}'] = int((sub['inistage'] == stg).sum())
        out['adenocarcinoma'] = int(sub['histology'].str.contains('Adeno', na=False).sum())
        out['molmar_tested'] = int((sub['molmarind'] == 'Yes').sum())
        out['deceased'] = int((sub['deceasedind'] == 'Yes').sum())
        return out
    rows = [summarize(incl_ids, 'included_in_decision_points'),
            summarize(excl_ids, 'excluded')]
    return pd.DataFrame(rows)


def _write_data_dictionary(dp, drug_vocab):
    role = {}
    meta = {'patient_id', 'decision_line', 't_decision', 't_decision_missing', 'resp_code'}
    labels = {'label_disease_control', 'label_objective_response'}
    rows = []
    for c in dp.columns:
        if c in meta:
            r = 'meta'
        elif c in labels:
            r = 'label'
        else:
            r = 'input_feature'
        rows.append({'column': c, 'role': r})
    pd.DataFrame(rows).to_csv(f'{OUTDIR}/data_dictionary.csv', index=False)


def _print_diagnostics(dp, l1, attrition, class_counter, exact_counter,
                       line_class_counter, line_exact_counter, drug_vocab):
    print('=' * 64)
    print('PHASE 0 DIAGNOSTICS')
    print('=' * 64)
    print(f'Drug vocabulary size (after cleaning): {len(drug_vocab)}')
    print(f'Line-1 static points: {len(l1)}')
    print(f'Next-line decision points (k->k+1): {len(dp)}')
    n_nsclc = int((dp["is_nsclc"] == 1).sum())
    print(f'  of which NSCLC-only (main analysis): {n_nsclc}')
    print(f'  excluded small-cell/neuroendocrine:  {len(dp) - n_nsclc}')
    print()
    print('--- NSCLC-only decision points by transition ---')
    print(dp[dp["is_nsclc"] == 1]["decision_line"].value_counts().sort_index().to_string())
    print()
    print('--- Decision points by transition (decision_line = k+1) ---')
    print(dp['decision_line'].value_counts().sort_index().to_string())
    print()
    print('--- t_decision missing (no start date -> conservative timing) ---')
    print(f"{int(dp['t_decision_missing'].sum())} / {len(dp)} "
          f"({100*dp['t_decision_missing'].mean():.1f}%)")
    print()
    print('--- Label availability (NE/unknown -> NaN, used in sensitivity) ---')
    print('disease_control:   pos={}, neg={}, NaN(NE/unk)={}'.format(
        int((dp['label_disease_control'] == 1).sum()),
        int((dp['label_disease_control'] == 0).sum()),
        int(dp['label_disease_control'].isna().sum())))
    print('objective_response: pos={}, neg={}, NaN(NE/unk)={}'.format(
        int((dp['label_objective_response'] == 1).sum()),
        int((dp['label_objective_response'] == 0).sum()),
        int(dp['label_objective_response'].isna().sum())))
    print()
    print('--- Regimen CLASS counts (candidate, next-line) ---')
    for k, v in class_counter.most_common():
        print(f'  {v:4d}  {k}')
    print()
    print('--- Exact regimens with count >= 10 (candidate, next-line) ---')
    ge10 = [(k, v) for k, v in exact_counter.most_common() if v >= 10]
    print(f'  {len(ge10)} regimens qualify; total distinct exact = {len(exact_counter)}')
    for k, v in ge10:
        print(f'  {v:4d}  {k}')
    print()
    print('--- line x class cell counts (sparsity check for ranking) ---')
    for (ln, cl), v in sorted(line_class_counter.items()):
        print(f'  line {ln:>1}  {cl:<22}  {v}')
    print()
    print('--- History feature sanity (decision points only) ---')
    print(f"  mean n_prior_lines: {dp['n_prior_lines'].mean():.2f}")
    print(f"  prior_any_progression rate: {dp['prior_any_progression'].mean():.2f}")
    print(f"  prior_platinum_exposed rate: {dp['prior_platinum_exposed'].mean():.2f}")
    print(f"  cand_reuses_prior_drug rate: {dp['cand_reuses_prior_drug'].mean():.2f}")
    print()
    print(f'Files written to ./{OUTDIR}/')
    print('  decision_points_nsclc.csv      <- MAIN analysis dataset')
    print('  decision_points_all_lung.csv   <- sensitivity (all lung cancer)')
    print('  line1_points_nsclc.csv, line1_points_all_lung.csv,')
    print('  attrition_table.csv, missingness_table.csv,')
    print('  regimen_counts.csv, data_dictionary.csv')


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'P4-LUCAT_Research_Data_pub.csv'
    main(path)

#!/usr/bin/env python3
"""
Phase 4 - Two-channel clinical rationale layer (NSCLC, P4-LUCAT)
===============================================================
Annotates the LOCKED Phase 3 ranked candidates with structured clinical rationale
tags. This layer NEVER changes the calibrated objective-response probability or the
ranking order. It only ADDS human-readable tags, implementing the two-channel design:

  CHANNEL 1 (molecular eligibility)  -- already produced in Phase 3
      e.g. "marker-compatible (EGFR+)", "marker-discordant (EGFR-negative)",
           "prior progression on EGFR-TKI"
  CHANNEL 2 (DrugBank DDI / safety)  -- ADDED HERE
      For each candidate regimen (a drug-set), look up pairwise DrugBank interactions
      AMONG the drugs in that regimen, AND between regimen drugs and the patient's
      prior-line drugs. Summarise as typed, directional safety tags, e.g.
           "DDI: serum_concentration increase (Etoposide<->Docetaxel)"
           "DDI: metabolism interaction (Paclitaxel<->Etoposide)"
           "DDI: 2 adverse-effect-risk interactions (monitoring)"

IMPORTANT FRAMING (kept consistent with the locked project):
  * DDI tags are SAFETY / monitoring signals, NOT efficacy signals. The DrugBank data
    confirm this: most standard-doublet pairs are "increased risk or severity of
    adverse effects" (toxicity), not pharmacokinetic efficacy changes.
  * Tags are "structured clinical rationale tags", evaluated by COVERAGE and
    CONSISTENCY, not claimed to be faithful model explanations.
  * Nothing here is causal; nothing overrides the model probability.

INPUTS
  phase3_out/ranking_predictions.csv      (locked Phase 3 ranked candidates + Ch.1 tags)
  drugbank_53_interactions.csv            (your derived DrugBank table)
  phase0_out/decision_points_nsclc.csv    (for each decision point's prior_drug_set)

OUTPUTS (./phase4_out/)
  ranking_with_rationale.csv   ranking rows + ddi_within_regimen, ddi_with_history,
                               ddi_safety_tag, n_ddi_within, n_ddi_history
  rationale_coverage.csv       coverage/consistency metrics for both tag channels
  case_studies_rationale.txt   case studies showing BOTH channels per candidate

USAGE
  python3 phase4_rationale_layer.py
"""
import os
import pandas as pd
import numpy as np
from collections import defaultdict
from itertools import combinations

OUTDIR = 'phase4_out'
RANKING = 'phase3_out/ranking_predictions.csv'
DDI = 'drugbank_53_interactions.csv'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'
DRUG_PREFIX = 'cand_drug__'


def load_ddi(path):
    """Build an undirected lookup: frozenset({drugA,drugB}) -> list of (type, direction, desc)."""
    ddi = pd.read_csv(path)
    lut = defaultdict(list)
    for _, r in ddi.iterrows():
        key = frozenset([r['drugA'], r['drugB']])
        lut[key].append((r['interaction_type'], r['direction'], r['interaction_description']))
    return lut


def regimen_drug_set(row, drug_cols):
    return {c.replace(DRUG_PREFIX, '') for c in drug_cols if row.get(c, 0) == 1}


def summarise_ddi(pairs_with_meta):
    """Turn a list of (type, direction, (d1,d2)) into a compact safety tag string."""
    if not pairs_with_meta:
        return ''
    typed = [p for p in pairs_with_meta if p[0] != 'other/unknown']
    risk = [p for p in pairs_with_meta if p[0] == 'other/unknown']
    parts = []
    for itype, direction, (d1, d2) in typed[:3]:  # cap to keep tag readable
        dirtxt = f' {direction}' if direction != 'unknown' else ''
        parts.append(f'{itype}{dirtxt} ({d1}<->{d2})')
    if risk:
        parts.append(f'{len(risk)} adverse-effect-risk interaction'
                     f'{"s" if len(risk) > 1 else ""} (monitoring)')
    return 'DDI: ' + '; '.join(parts)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    rank = pd.read_csv(RANKING)
    ddi_lut = load_ddi(DDI)

    # prior-drug set per decision point (exact, from Phase 0 additive columns)
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))
    prior_map = dp.set_index('decision_point_id')['prior_drug_set'].fillna('').to_dict()

    # candidate regimen -> drug set, from the exact-regimen string (drugs joined by '+')
    def cand_drugs(reg):
        return set(x for x in str(reg).split('+') if x)

    within_tags, hist_tags, safety_tags = [], [], []
    n_within, n_hist = [], []
    for _, row in rank.iterrows():
        cand = cand_drugs(row['candidate_exact_regimen'])
        priors = set(x for x in str(prior_map.get(row['decision_point_id'], '')).split('|') if x)

        # (a) interactions WITHIN the candidate regimen
        wpairs = []
        for d1, d2 in combinations(sorted(cand), 2):
            for (t, dirn, desc) in ddi_lut.get(frozenset([d1, d2]), []):
                wpairs.append((t, dirn, (d1, d2)))
        # (b) interactions between candidate drugs and PRIOR-line drugs
        hpairs = []
        for cd in sorted(cand):
            for pd_ in sorted(priors):
                if cd == pd_:
                    continue
                for (t, dirn, desc) in ddi_lut.get(frozenset([cd, pd_]), []):
                    hpairs.append((t, dirn, (cd, pd_)))

        within_tags.append(summarise_ddi(wpairs))
        hist_tags.append(summarise_ddi(hpairs))
        # combined single safety tag (within takes priority, then history)
        combined = summarise_ddi(wpairs + hpairs)
        safety_tags.append(combined)
        n_within.append(len(wpairs))
        n_hist.append(len(hpairs))

    rank['ddi_within_regimen'] = within_tags
    rank['ddi_with_history'] = hist_tags
    rank['ddi_safety_tag'] = safety_tags
    rank['n_ddi_within'] = n_within
    rank['n_ddi_history'] = n_hist
    rank.to_csv(f'{OUTDIR}/ranking_with_rationale.csv', index=False)

    _coverage(rank).to_csv(f'{OUTDIR}/rationale_coverage.csv', index=False)
    open(f'{OUTDIR}/case_studies_rationale.txt', 'w').write(_case_studies(rank))

    _print(rank)
    print(f'\nFiles written to ./{OUTDIR}/')


def _coverage(rank):
    n = len(rank)
    rows = []
    has_mol = rank['molecular_eligibility_tag'].fillna('').str.len() > 0
    has_ddi = rank['ddi_safety_tag'].fillna('').str.len() > 0
    rows.append(('total_ranked_candidate_rows', n))
    rows.append(('rows_with_molecular_eligibility_tag (Ch.1)', int(has_mol.sum())))
    rows.append(('pct_with_molecular_tag', round(has_mol.mean(), 3)))
    rows.append(('rows_with_ddi_safety_tag (Ch.2)', int(has_ddi.sum())))
    rows.append(('pct_with_ddi_tag', round(has_ddi.mean(), 3)))
    rows.append(('rows_with_any_rationale_tag', int((has_mol | has_ddi).sum())))
    rows.append(('pct_with_any_tag', round((has_mol | has_ddi).mean(), 3)))
    rows.append(('mean_ddi_within_per_candidate', round(rank['n_ddi_within'].mean(), 2)))
    rows.append(('mean_ddi_history_per_candidate', round(rank['n_ddi_history'].mean(), 2)))
    # consistency check: marker-discordant tags should fire on targeted classes only
    disc = rank[rank['molecular_eligibility_tag'].str.contains('discordant', na=False)]
    rows.append(('marker_discordant_rows', len(disc)))
    rows.append(('marker_discordant_all_targeted_class',
                 bool((disc['candidate_regimen_class'].isin(['EGFR-TKI', 'ALK-inhibitor'])).all())
                 if len(disc) else True))
    return pd.DataFrame(rows, columns=['metric', 'value'])


def _case_studies(rank, n=3):
    out = ['ANONYMIZED CASE STUDIES WITH BOTH RATIONALE CHANNELS',
           '(decision-support demonstration only; tags annotate, never override the',
           'calibrated probability or the ranking order).',
           'Ch.1 = molecular eligibility | Ch.2 = DrugBank DDI/safety.', '']
    # pick points that exhibit (1) a DDI safety tag, (2) a molecular-discordant tag, (3) later line
    picks = []
    d1 = rank[rank['ddi_safety_tag'].str.len() > 0]
    if len(d1): picks.append(('Candidate regimen with DrugBank DDI safety tags',
                              d1.sort_values('n_ddi_within', ascending=False).iloc[0]['decision_point_id']))
    d2 = rank[rank['molecular_eligibility_tag'].str.contains('discordant|prior progression', na=False)]
    if len(d2): picks.append(('Molecular eligibility flag on a targeted-therapy candidate',
                              d2.iloc[0]['decision_point_id']))
    d3 = rank[rank['decision_line'] >= 3]
    if len(d3): picks.append(('Later-line decision point', d3.iloc[0]['decision_point_id']))

    seen = set()
    for title, dpid in picks:
        if dpid in seen:
            continue
        seen.add(dpid)
        sub = rank[rank['decision_point_id'] == dpid].sort_values('rank')
        if not len(sub):
            continue
        m = sub.iloc[0]
        out.append(f'--- {title} ---')
        out.append(f'  context: line {int(m["decision_line"])}, {m["histology"]}, '
                   f'EGFR={m["egfr_status"]}, ALK={m["alk_status"]}')
        out.append('  ranked candidates (predicted objective-response prob | Ch.1 | Ch.2):')
        for _, r in sub.head(5).iterrows():
            c1 = r['molecular_eligibility_tag'] if isinstance(r['molecular_eligibility_tag'], str) and r['molecular_eligibility_tag'] else '-'
            c2 = r['ddi_safety_tag'] if isinstance(r['ddi_safety_tag'], str) and r['ddi_safety_tag'] else '-'
            out.append(f'    {int(r["rank"])}. {r["candidate_exact_regimen"]:<28} p={r["pred_objresp_prob"]:.3f}')
            out.append(f'         Ch.1: {c1}')
            out.append(f'         Ch.2: {c2}')
        out.append('')
        if len(seen) >= n:
            break
    return '\n'.join(out)


def _print(rank):
    print('=' * 66)
    print('PHASE 4 RATIONALE LAYER  (two channels; annotation only)')
    print('=' * 66)
    cov = _coverage(rank)
    print(cov.to_string(index=False))
    # show a few example DDI tags
    ex = rank[rank['ddi_safety_tag'].str.len() > 0].drop_duplicates('candidate_exact_regimen')
    print('\nExample DDI safety tags (distinct regimens):')
    for _, r in ex.head(8).iterrows():
        print(f'  {r["candidate_exact_regimen"]:<30} {r["ddi_safety_tag"]}')


if __name__ == '__main__':
    main()

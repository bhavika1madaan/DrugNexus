#!/usr/bin/env python3
"""
Phase 5A - Neurosymbolic (Horn-rule + DDI-count) FEATURE computation
====================================================================
Builds a SEPARATE feature table for the Model 6 experiment. Does NOT modify any
locked Phase 0-4 artifact. Features are computed for the OBSERVED regimen at each
supervised decision point (one row per decision_point_id), from:
    phase0_out/decision_points_nsclc.csv   (observed regimen + exact prior_drug_set)
    drugbank_53_interactions.csv           (your derived typed DrugBank table)

NOT computed from ranking_with_rationale.csv (that is per-candidate-alternative;
Model 6 is supervised on the actually-given regimen).

HYPOTHESIS FRAMING (kept honest):
    DrugBank / Horn-rule features provide PHARMACOLOGICAL CONTEXT, not causal
    efficacy signals. Phase 1/4 already indicated DDI signal is mostly toxicity-
    related. A null result for Model 6 vs Model 5 is an expected, publishable
    outcome (it supports keeping DrugBank in the safety/rationale channel).

TWO FEATURE FAMILIES
  (6a) raw DDI counts: typed interaction counts within the observed regimen and
       between the observed regimen and prior-line drugs.
  (6b) Horn-rule flags: a small set of auditable pharmacological rules materialised
       as binary features (e.g. a candidate drug whose metabolism is decreased by a
       prior drug -> elevated-exposure-risk flag).

OUTPUT
  phase5_out/phase5_symbolic_features.csv   (decision_point_id + features)
  phase5_out/phase5_feature_dictionary.csv  (feature -> family + description)

USAGE
  python3 phase5_symbolic_features.py
"""
import os
import pandas as pd
import numpy as np
from collections import defaultdict
from itertools import combinations

OUTDIR = 'phase5_out'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'
DDI = 'drugbank_53_interactions.csv'

PK_TYPES = ['metabolism', 'serum_concentration', 'excretion', 'absorption']


def load_ddi(path):
    """Undirected lookup: frozenset({A,B}) -> list of (type, direction, descLower).
    Also a directed lookup keyed by (precipitant, object) parsed from the description,
    so Horn rules can use direction-on-a-specific-drug where the text allows it."""
    ddi = pd.read_csv(path)
    undirected = defaultdict(list)
    # directed: map (affected_drug) <- (other_drug) with (type, direction)
    # DrugBank templates: "The <process> of <AFFECTED> can be <dir> when combined with <OTHER>."
    directed = defaultdict(list)   # key: affected_drug name -> list of (other, type, direction)
    for _, r in ddi.iterrows():
        a, bx = r['drugA'], r['drugB']
        t, d = r['interaction_type'], r['direction']
        desc = str(r['interaction_description'])
        undirected[frozenset([a, bx])].append((t, d, desc.lower()))
        # parse which drug is the AFFECTED one (the one whose process changes)
        affected = None
        low = desc.lower()
        for cand in (a, bx):
            # "the <process> of <cand>" pattern
            if f' of {cand.lower()}' in low:
                affected = cand
                break
        if affected:
            other = bx if affected == a else a
            directed[affected].append((other, t, d))
    return undirected, directed


def drugset(s):
    return set(x for x in str(s).split('+') if x and x != 'NONE')


def priorset(s):
    return set(x for x in str(s).split('|') if x)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))
    undirected, directed = load_ddi(DDI)

    rows = []
    for _, r in dp.iterrows():
        reg = drugset(r['candidate_exact_regimen'])      # observed regimen drugs
        prior = priorset(r.get('prior_drug_set', ''))     # exact prior-line drugs

        # ---- (6a) raw DDI counts ----
        # within-regimen pairs
        within = []
        for d1, d2 in combinations(sorted(reg), 2):
            within += undirected.get(frozenset([d1, d2]), [])
        # candidate(observed)-vs-prior pairs
        hist = []
        for cd in sorted(reg):
            for pd_ in sorted(prior):
                if cd == pd_:
                    continue
                hist += undirected.get(frozenset([cd, pd_]), [])

        allints = within + hist
        def count_type(lst, t):
            return sum(1 for (tt, dd, ds) in lst if tt == t)

        feat = {
            'decision_point_id': r['decision_point_id'],
            # raw counts (6a)
            'n_ddi_within_regimen': len(within),
            'n_ddi_with_history': len(hist),
            'n_pk_ddi_total': sum(count_type(allints, t) for t in PK_TYPES),
            'n_metabolism_ddi': count_type(allints, 'metabolism'),
            'n_serum_concentration_ddi': count_type(allints, 'serum_concentration'),
            'n_excretion_ddi': count_type(allints, 'excretion'),
            'n_absorption_ddi': count_type(allints, 'absorption'),
            'n_adverse_effect_risk_ddi': count_type(allints, 'other/unknown'),
            'has_pk_ddi': int(any(tt in PK_TYPES for (tt, _, _) in allints)),
            'has_adverse_effect_monitoring_ddi': int(count_type(allints, 'other/unknown') > 0),
        }

        # ---- (6b) Horn-rule flags ----
        # Rule helpers over directional info: does any regimen drug have its <process>
        # <direction>d by a PRIOR drug (candidate-prior PK interaction)?
        def rule_dir(process, direction, scope_pairs):
            for (tt, dd, ds) in scope_pairs:
                if tt == process and dd == direction:
                    return 1
            return 0

        # candidate-prior directed: regimen drug is AFFECTED by a prior drug
        cp_serum_inc = cp_serum_dec = cp_metab_dec = cp_excr_dec = 0
        cp_any_pk = 0
        for cd in reg:
            for (other, tt, dd) in directed.get(cd, []):
                if other in prior:
                    cp_any_pk = 1 if tt in PK_TYPES else cp_any_pk
                    if tt == 'serum_concentration' and dd == 'increase':
                        cp_serum_inc = 1
                    if tt == 'serum_concentration' and dd == 'decrease':
                        cp_serum_dec = 1
                    if tt == 'metabolism' and dd == 'decrease':
                        cp_metab_dec = 1
                    if tt == 'excretion' and dd == 'decrease':
                        cp_excr_dec = 1

        feat.update({
            # Horn-rule materialized flags (6b)
            'rule_serum_concentration_increase': max(cp_serum_inc, rule_dir('serum_concentration', 'increase', within)),
            'rule_serum_concentration_decrease': max(cp_serum_dec, rule_dir('serum_concentration', 'decrease', within)),
            'rule_metabolism_decrease': max(cp_metab_dec, rule_dir('metabolism', 'decrease', within)),
            'rule_excretion_decrease': max(cp_excr_dec, rule_dir('excretion', 'decrease', within)),
            'rule_candidate_prior_pk_interaction': cp_any_pk,
            'rule_within_regimen_adverse_effect_risk': int(count_type(within, 'other/unknown') > 0),
        })
        rows.append(feat)

    feats = pd.DataFrame(rows)
    feats.to_csv(f'{OUTDIR}/phase5_symbolic_features.csv', index=False)

    # data dictionary
    fam = {
        'n_ddi_within_regimen': ('6a raw-count', 'DDIs among drugs in the observed regimen'),
        'n_ddi_with_history': ('6a raw-count', 'DDIs between observed-regimen drugs and prior-line drugs'),
        'n_pk_ddi_total': ('6a raw-count', 'total pharmacokinetic-typed DDIs (metab/serum/excr/absorp)'),
        'n_metabolism_ddi': ('6a raw-count', 'metabolism-type DDIs'),
        'n_serum_concentration_ddi': ('6a raw-count', 'serum-concentration-type DDIs'),
        'n_excretion_ddi': ('6a raw-count', 'excretion-type DDIs'),
        'n_absorption_ddi': ('6a raw-count', 'absorption-type DDIs'),
        'n_adverse_effect_risk_ddi': ('6a raw-count', 'risk/severity (other) DDIs = monitoring flags'),
        'has_pk_ddi': ('6a raw-count', 'any pharmacokinetic DDI present (0/1)'),
        'has_adverse_effect_monitoring_ddi': ('6a raw-count', 'any adverse-effect-risk DDI present (0/1)'),
        'rule_serum_concentration_increase': ('6b Horn-rule', 'a regimen drug serum conc increased by a prior/co-drug'),
        'rule_serum_concentration_decrease': ('6b Horn-rule', 'a regimen drug serum conc decreased by a prior/co-drug'),
        'rule_metabolism_decrease': ('6b Horn-rule', 'a regimen drug metabolism decreased (elevated exposure risk)'),
        'rule_excretion_decrease': ('6b Horn-rule', 'a regimen drug excretion decreased (elevated exposure risk)'),
        'rule_candidate_prior_pk_interaction': ('6b Horn-rule', 'observed regimen has any PK interaction with a prior-line drug'),
        'rule_within_regimen_adverse_effect_risk': ('6b Horn-rule', 'observed regimen has within-regimen adverse-effect-risk DDI'),
    }
    dd = pd.DataFrame([{'feature': k, 'family': v[0], 'description': v[1]} for k, v in fam.items()])
    dd.to_csv(f'{OUTDIR}/phase5_feature_dictionary.csv', index=False)

    # console summary: how often each feature fires (sparsity check)
    print('=' * 60)
    print('PHASE 5A - symbolic feature summary (637 decision points)')
    print('=' * 60)
    raw_cols = [c for c in feats.columns if c.startswith('n_') or c.startswith('has_')]
    rule_cols = [c for c in feats.columns if c.startswith('rule_')]
    print('\n(6a) raw-count features  [mean / nonzero-rate]:')
    for c in raw_cols:
        print(f'  {c:<34} {feats[c].mean():6.2f}   {(feats[c] > 0).mean():5.2f}')
    print('\n(6b) Horn-rule flags  [fire-rate]:')
    for c in rule_cols:
        print(f'  {c:<42} {feats[c].mean():5.3f}')
    print(f'\nWritten: {OUTDIR}/phase5_symbolic_features.csv  ({feats.shape[1]-1} features)')
    print(f'         {OUTDIR}/phase5_feature_dictionary.csv')
    # warn about all-constant features (useless, and a red flag)
    const = [c for c in raw_cols + rule_cols if feats[c].nunique() == 1]
    if const:
        print(f'\nNOTE: constant (zero-variance) features -> will add nothing to Model 6: {const}')


if __name__ == '__main__':
    main()

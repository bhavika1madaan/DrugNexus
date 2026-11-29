#!/usr/bin/env python3
"""
Phase 6B - Clinical symbolic EFFICACY-rule features (exploratory)
=================================================================
Distinct from Phase 5: those were DrugBank PK/safety features. THESE are
efficacy-oriented clinical rules (marker x targeted-therapy compatibility,
prior-progression on a reused class, etc.) -- knowledge that plausibly relates
to tumour response, unlike pharmacokinetic interaction burden.

Computed per supervised decision point from the OBSERVED regimen, from
decision_points_nsclc.csv only (DrugBank not needed). Does NOT modify locked
Phases 0-5. Features joined at runtime for the Model 7B experiment.

These rules encode clinical knowledge as binary features. NOTE: several overlap
conceptually with Model 5's existing history features (cand_reuses_prior_drug,
cand_class_seen_before, marker status) -- so we expect limited *additional* lift
beyond Model 5. We test it honestly.

OUTPUT
  phase6_out/phase6b_efficacy_rule_features.csv
  phase6_out/phase6b_dictionary.csv
"""
import os
import pandas as pd

OUTDIR = 'phase6_out'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'

TARGETED_EGFR = {'Erlotinib', 'Gefitinib', 'Afatinib', 'Osimertinib'}
TARGETED_ALK = {'Crizotinib', 'Alectinib', 'Brigatinib', 'Ceritinib', 'Lorlatinib'}
IMMUNO = {'Nivolumab', 'Pembrolizumab', 'Atezolizumab', 'Durvalumab (MEDI4736)', 'Ipilimumab'}


def drugset(s):
    return set(x for x in str(s).split('+') if x and x != 'NONE')


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))

    rows = []
    for _, r in dp.iterrows():
        reg = drugset(r['candidate_exact_regimen'])
        cls = str(r['candidate_regimen_class'])
        egfr = str(r['egfr_status']); alk = str(r['alk_status'])
        hist = str(r['histology'])
        is_egfr_tki = bool(reg & TARGETED_EGFR) or cls == 'EGFR-TKI'
        is_alk_inh = bool(reg & TARGETED_ALK) or cls == 'ALK-inhibitor'
        is_io = bool(reg & IMMUNO) or cls in ('Immunotherapy', 'Chemo-immunotherapy')
        has_pemetrexed = 'Pemetrexed' in reg
        nonsquamous = ('Adeno' in hist) or ('Large' in hist) or ('NOS' in hist)

        f = {
            'decision_point_id': r['decision_point_id'],
            # marker x targeted-therapy compatibility (efficacy-relevant)
            'rule_egfr_pos_x_egfr_tki': int(egfr == 'positive' and is_egfr_tki),
            'rule_egfr_neg_x_egfr_tki': int(egfr == 'negative' and is_egfr_tki),
            'rule_alk_pos_x_alk_inh': int(alk == 'positive' and is_alk_inh),
            'rule_alk_neg_x_alk_inh': int(alk == 'negative' and is_alk_inh),
            # histology x agent (pemetrexed favoured in non-squamous)
            'rule_nonsquamous_x_pemetrexed': int(nonsquamous and has_pemetrexed),
            'rule_squamous_x_pemetrexed': int((not nonsquamous) and has_pemetrexed),
            # prior-progression / reuse (efficacy-relevant resistance signal)
            'rule_prior_egfr_tki_progressed_x_egfr_tki':
                int(int(r.get('prior_egfr_tki_progressed', 0)) == 1 and is_egfr_tki),
            'rule_prior_alk_inh_progressed_x_alk_inh':
                int(int(r.get('prior_alk_inhibitor_progressed', 0)) == 1 and is_alk_inh),
            'rule_reuse_class_after_prior_progression':
                int(int(r.get('cand_class_seen_before', 0)) == 1 and int(r.get('prior_any_progression', 0)) == 1),
            'rule_io_any': int(is_io),
        }
        rows.append(f)

    feats = pd.DataFrame(rows)
    feats.to_csv(f'{OUTDIR}/phase6b_efficacy_rule_features.csv', index=False)

    desc = {
        'rule_egfr_pos_x_egfr_tki': 'EGFR+ patient given an EGFR-TKI (expected effective)',
        'rule_egfr_neg_x_egfr_tki': 'EGFR-negative given an EGFR-TKI (expected ineffective/discordant)',
        'rule_alk_pos_x_alk_inh': 'ALK+ patient given an ALK inhibitor (expected effective)',
        'rule_alk_neg_x_alk_inh': 'ALK-negative given an ALK inhibitor (discordant)',
        'rule_nonsquamous_x_pemetrexed': 'non-squamous histology given Pemetrexed (favoured)',
        'rule_squamous_x_pemetrexed': 'squamous given Pemetrexed (not favoured)',
        'rule_prior_egfr_tki_progressed_x_egfr_tki': 'reusing EGFR-TKI after prior TKI progression (resistance)',
        'rule_prior_alk_inh_progressed_x_alk_inh': 'reusing ALK inhibitor after prior progression (resistance)',
        'rule_reuse_class_after_prior_progression': 'reusing a regimen class after any prior progression',
        'rule_io_any': 'regimen is/contains immunotherapy',
    }
    pd.DataFrame([{'feature': k, 'family': '6B clinical efficacy rule', 'description': v}
                  for k, v in desc.items()]).to_csv(f'{OUTDIR}/phase6b_dictionary.csv', index=False)

    print('PHASE 6B - clinical efficacy-rule feature fire-rates (637 points):')
    for c in [c for c in feats.columns if c.startswith('rule_')]:
        print(f'  {c:<48} {feats[c].mean():.3f}')
    const = [c for c in feats.columns if c.startswith('rule_') and feats[c].nunique() == 1]
    print(f'\nconstant features: {const if const else "none"}')
    print(f'Written: {OUTDIR}/phase6b_efficacy_rule_features.csv')


if __name__ == '__main__':
    main()

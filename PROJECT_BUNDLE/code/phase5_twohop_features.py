#!/usr/bin/env python3
"""
Phase 5D - Two-hop KG path-support features (EXPLORATORY)
=========================================================
Tests the original KG idea SAFELY: if Drug X - Drug Y - Drug Z are connected in the
53-drug DrugBank interaction graph, that is TWO-HOP CONNECTIVITY / SYMBOLIC PATH
SUPPORT between X and Z. It is NOT an inferred direct interaction between X and Z.
We never materialize X->Z as a DDI (that transitive inference is pharmacologically
unsafe and is exactly the error avoided throughout this project).

Computed per supervised decision point, for the OBSERVED regimen + exact prior-drug
history, from decision_points_nsclc.csv + drugbank_53_interactions.csv. Does NOT
modify locked Phases 0-4 or the existing Phase 5 one-hop/Horn features.

A two-hop path X-Y-Z requires X, Y, Z all distinct, X-Y and Y-Z both real edges,
and X-Z NOT itself a direct edge (otherwise it is just a one-hop interaction we
already counted). Endpoints:
  within-regimen   : X and Z both in the observed regimen
  candidate-history: X in observed regimen, Z in prior-line history
Path typing uses the PAIR of edge types on the two hops; we summarise as PK-chain
vs adverse-effect(safety)-chain, and a few specific chains.

OUTPUT
  phase5_out/phase5_twohop_features.csv
  phase5_out/phase5_twohop_dictionary.csv

USAGE
  python3 phase5_twohop_features.py
"""
import os
import pandas as pd
from collections import defaultdict
from itertools import combinations, product

OUTDIR = 'phase5_out'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'
DDI = 'drugbank_53_interactions.csv'
PK_TYPES = {'metabolism', 'serum_concentration', 'excretion', 'absorption'}


def build_graph(path):
    ix = pd.read_csv(path)
    adj = defaultdict(set)
    etype = {}            # frozenset({a,b}) -> interaction_type
    for _, r in ix.iterrows():
        a, b = r['drugA'], r['drugB']
        adj[a].add(b); adj[b].add(a)
        etype[frozenset([a, b])] = r['interaction_type']
    return adj, etype


def drugset(s):
    return set(x for x in str(s).split('+') if x and x != 'NONE')


def priorset(s):
    return set(x for x in str(s).split('|') if x)


def two_hop_paths(X_nodes, Z_nodes, adj, etype, same_set):
    """Yield (x, y, z, type_x_y, type_y_z) for distinct X-Y-Z with X in X_nodes,
    Z in Z_nodes, edges X-Y and Y-Z present, and X-Z NOT a direct edge.
    If same_set, avoid double-counting by requiring x < z lexicographically."""
    paths = []
    pairs = combinations(sorted(X_nodes), 2) if same_set else product(sorted(X_nodes), sorted(Z_nodes))
    for x, z in pairs:
        if x == z:
            continue
        if frozenset([x, z]) in etype:      # direct edge -> not a 2-hop-only path
            continue
        intermediates = adj[x] & adj[z]      # common neighbours Y
        for y in intermediates:
            if y == x or y == z:
                continue
            t1 = etype[frozenset([x, y])]
            t2 = etype[frozenset([y, z])]
            paths.append((x, y, z, t1, t2))
    return paths


def chain_flags(paths):
    """Summarise a list of 2-hop paths into typed chain indicators/counts."""
    n = len(paths)
    n_pk = sum(1 for (_, _, _, t1, t2) in paths if t1 in PK_TYPES and t2 in PK_TYPES)
    n_safety = sum(1 for (_, _, _, t1, t2) in paths
                   if t1 == 'other/unknown' or t2 == 'other/unknown')
    has_serum = int(any('serum_concentration' in (t1, t2) for (_, _, _, t1, t2) in paths))
    has_metab = int(any('metabolism' in (t1, t2) for (_, _, _, t1, t2) in paths))
    has_excr = int(any('excretion' in (t1, t2) for (_, _, _, t1, t2) in paths))
    has_adv = int(any('other/unknown' in (t1, t2) for (_, _, _, t1, t2) in paths))
    return n, n_pk, n_safety, has_serum, has_metab, has_excr, has_adv


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))
    adj, etype = build_graph(DDI)

    rows = []
    for _, r in dp.iterrows():
        reg = drugset(r['candidate_exact_regimen']) & set(adj)   # restrict to graph nodes
        prior = priorset(r.get('prior_drug_set', '')) & set(adj)

        within = two_hop_paths(reg, reg, adj, etype, same_set=True) if len(reg) >= 2 else []
        ch = two_hop_paths(reg, prior, adj, etype, same_set=False) if (reg and prior) else []

        wn, wpk, wsf, wser, wmet, wexc, wadv = chain_flags(within)
        cn, cpk, csf, cser, cmet, cexc, cadv = chain_flags(ch)

        rows.append({
            'decision_point_id': r['decision_point_id'],
            'n_twohop_paths_within_regimen': wn,
            'n_twohop_paths_candidate_to_history': cn,
            'n_twohop_pk_paths': wpk + cpk,
            'n_twohop_safety_paths': wsf + csf,
            'has_twohop_path': int((wn + cn) > 0),
            'has_twohop_candidate_history_path': int(cn > 0),
            'has_twohop_serum_concentration_chain': int(wser or cser),
            'has_twohop_metabolism_chain': int(wmet or cmet),
            'has_twohop_excretion_chain': int(wexc or cexc),
            'has_twohop_adverse_effect_chain': int(wadv or cadv),
        })

    feats = pd.DataFrame(rows)
    feats.to_csv(f'{OUTDIR}/phase5_twohop_features.csv', index=False)

    desc = {
        'n_twohop_paths_within_regimen': 'count of 2-hop KG paths between two drugs in the observed regimen',
        'n_twohop_paths_candidate_to_history': 'count of 2-hop KG paths from a regimen drug to a prior-line drug',
        'n_twohop_pk_paths': 'count of 2-hop paths where both hops are pharmacokinetic-typed',
        'n_twohop_safety_paths': 'count of 2-hop paths involving an adverse-effect-risk hop',
        'has_twohop_path': 'any 2-hop KG path present (0/1)',
        'has_twohop_candidate_history_path': 'any 2-hop path from regimen to history (0/1)',
        'has_twohop_serum_concentration_chain': 'a 2-hop path involving a serum-concentration hop',
        'has_twohop_metabolism_chain': 'a 2-hop path involving a metabolism hop',
        'has_twohop_excretion_chain': 'a 2-hop path involving an excretion hop',
        'has_twohop_adverse_effect_chain': 'a 2-hop path involving an adverse-effect-risk hop',
    }
    pd.DataFrame([{'feature': k, 'family': '5D two-hop KG path-support', 'description': v}
                  for k, v in desc.items()]).to_csv(f'{OUTDIR}/phase5_twohop_dictionary.csv', index=False)

    # sparsity / SATURATION report (key: dense graph may make these near-constant)
    print('=' * 64)
    print('PHASE 5D - two-hop KG path-support features (637 decision points)')
    print('=' * 64)
    cnt = [c for c in feats.columns if c.startswith('n_')]
    flg = [c for c in feats.columns if c.startswith('has_')]
    print('\ncount features [mean / nonzero-rate]:')
    for c in cnt:
        print(f'  {c:<42} {feats[c].mean():7.2f}   {(feats[c] > 0).mean():.2f}')
    print('\nflag features [fire-rate]:')
    for c in flg:
        print(f'  {c:<44} {feats[c].mean():.3f}')
    const = [c for c in cnt + flg if feats[c].nunique() == 1]
    print(f'\nconstant (zero-variance) features: {const if const else "none"}')
    # saturation warning
    sat = [c for c in flg if feats[c].mean() > 0.95 or feats[c].mean() < 0.05]
    if sat:
        print(f'\nWARNING: near-saturated flags (fire-rate >0.95 or <0.05): {sat}')
        print('  In a dense graph these carry little information; interpret 5D cautiously.')
    print(f'\nWritten: {OUTDIR}/phase5_twohop_features.csv ({feats.shape[1]-1} features)')


if __name__ == '__main__':
    main()

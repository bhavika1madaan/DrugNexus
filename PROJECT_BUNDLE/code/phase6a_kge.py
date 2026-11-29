#!/usr/bin/env python3
"""
Phase 6A - Rivas-style fold-safe KG link-prediction auxiliary model
===================================================================
The CLOSEST experiment to Rivas et al.: build a treatment-response knowledge graph
per fold, train a KG embedding (DistMult, implemented in NumPy -- no torch needed),
and score each held-out decision point's treatment node on
    has_objective_response -> response_yes  vs  response_no.
Then test whether that KG score improves locked Model 5.

*** LEAKAGE IS THE CENTRAL RISK. CONTROLS (enforced in code): ***
  1. Same patient-grouped CV folds as Phase 1 (StratifiedGroupKFold, same seed).
  2. Response edges (T -has_objective_response-> response_*) are added ONLY for
     TRAINING decision points. Test treatments NEVER have a response edge.
  3. Feature triples (drug, histology, marker, line, prior-*) are added for ALL
     treatments (train+test). This is "label-safe transductive KG inference":
     test nodes get embeddings via their FEATURES, never via their labels.
  4. The KG score for a test treatment is computed purely from its learned
     embedding against the two response nodes -- the label was never in the graph.

This is exploratory. Expected outcome given Phase 5: likely null, because DDI/feature
structure does not carry strong efficacy signal. We report honestly either way.

OUTPUTS (phase6_out/)
  phase6a_kg_scores.csv         decision_point_id, fold, kg_response_score, y_true
  phase6a_results.csv           KG-only, Model5, Model7 (=M5+KG) AUROC/AUPRC/Brier
  (joined into the combined Phase 6 report by phase6_experiment.py)
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from phase1_baseline_ladder import PRIMARY_SEED, N_SPLITS, DRUG_PREFIX

OUTDIR = 'phase6_out'
DPOINTS = 'phase0_out/decision_points_nsclc.csv'
DDI = 'drugbank_53_interactions.csv'
TARGET = 'label_objective_response'

DIM = 32
EPOCHS = 60
LR = 0.05
REG = 1e-3
NEG_PER_POS = 4
RNG = np.random.default_rng(0)


def drugset(s): return [x for x in str(s).split('+') if x and x != 'NONE']
def priorset(s): return [x for x in str(s).split('|') if x]


def build_triples(df_all, train_ids, dp_target):
    """Return (triples list as (h,r,t) entity/relation ids, entity_index, relation_index).
    Response edges added ONLY for train_ids. Feature triples for ALL rows."""
    ent, rel = {}, {}
    def eid(x): return ent.setdefault(x, len(ent))
    def rid(x): return rel.setdefault(x, len(rel))
    triples = []

    # response value nodes
    RY, RN = 'response_yes', 'response_no'
    ddi = pd.read_csv(DDI)

    for _, r in df_all.iterrows():
        T = f"T::{r['decision_point_id']}"
        t_e = eid(T)
        # feature triples (ALL treatments, train+test) -- label-safe
        for d in drugset(r['candidate_exact_regimen']):
            triples.append((t_e, rid('has_drug'), eid(f'drug::{d}')))
        triples.append((t_e, rid('has_class'), eid(f"class::{r['candidate_regimen_class']}")))
        triples.append((t_e, rid('has_histology'), eid(f"hist::{r['histology']}")))
        triples.append((t_e, rid('has_line'), eid(f"line::{r['decision_line']}")))
        triples.append((t_e, rid('has_egfr'), eid(f"egfr::{r['egfr_status']}")))
        triples.append((t_e, rid('has_alk'), eid(f"alk::{r['alk_status']}")))
        for pdg in priorset(r.get('prior_drug_set', '')):
            triples.append((t_e, rid('has_prior_drug'), eid(f'drug::{pdg}')))
        triples.append((t_e, rid('has_prior_progression'),
                        eid(f"priorprog::{int(r.get('prior_any_progression',0))}")))
        triples.append((t_e, rid('has_prior_best_response'),
                        eid(f"priorresp::{int(r.get('prior_best_was_response',0))}")))
        # response edge ONLY for training rows
        if r['decision_point_id'] in train_ids:
            yv = dp_target[r['decision_point_id']]
            triples.append((t_e, rid('has_objective_response'), eid(RY if yv == 1 else RN)))

    # DrugBank DDI edges among drug nodes (typed) -- only for drugs that appear
    for _, e in ddi.iterrows():
        da, db = f"drug::{e['drugA']}", f"drug::{e['drugB']}"
        if da in ent and db in ent:
            triples.append((ent[da], rid(f"ddi_{e['interaction_type']}"), ent[db]))

    return np.array(triples, dtype=np.int64), ent, rel, eid(RY), eid(RN), rid('has_objective_response')


def train_distmult(triples, n_ent, n_rel, dim=DIM, epochs=EPOCHS, lr=LR):
    """Minimal DistMult with SGD + negative sampling (NumPy)."""
    E = RNG.normal(0, 0.1, (n_ent, dim))
    R = RNG.normal(0, 0.1, (n_rel, dim))
    h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
    n = len(triples)
    for ep in range(epochs):
        idx = RNG.permutation(n)
        for start in range(0, n, 512):
            bi = idx[start:start+512]
            hb, rb, tb = h[bi], r[bi], t[bi]
            # negatives: corrupt tail
            tn = RNG.integers(0, n_ent, size=(len(bi), NEG_PER_POS))
            eh, er, et = E[hb], R[rb], E[tb]
            pos = np.sum(eh * er * et, axis=1)
            # positive grad (logistic loss, label +1)
            sig_pos = 1 / (1 + np.exp(pos))           # d/dscore of -log sigmoid(pos)
            gp = -sig_pos[:, None]
            E[hb] -= lr * (gp * (er * et) + REG * eh)
            R[rb] -= lr * (gp * (eh * et) + REG * er)
            E[tb] -= lr * (gp * (eh * er) + REG * et)
            # negatives (label 0)
            for j in range(NEG_PER_POS):
                etn = E[tn[:, j]]
                negs = np.sum(eh * er * etn, axis=1)
                sig_neg = 1 / (1 + np.exp(-negs))      # d/dscore of -log(1-sigmoid(neg))
                gn = sig_neg[:, None]
                E[hb] -= lr * gn * (er * etn)
                R[rb] -= lr * gn * (eh * etn)
                E[tn[:, j]] -= lr * gn * (eh * er)
    return E, R


def distmult_score(E, R, h, r, t):
    return np.sum(E[h] * R[r] * E[t], axis=-1)


def train_rotate(triples, n_ent, n_rel, dim=DIM, epochs=EPOCHS, lr=LR):
    """Minimal RoTatE (NumPy). Entities are complex vectors (re, im); each relation
    is a rotation (unit-modulus phase). Score = -||rotate(h) - t||. Trained with a
    margin/logistic objective via finite local SGD on a self-adversarial-free setup.
    dim here is the complex dimension (so real params = 2*dim per entity)."""
    Ere = RNG.normal(0, 0.1, (n_ent, dim)); Eim = RNG.normal(0, 0.1, (n_ent, dim))
    Rphase = RNG.uniform(-np.pi, np.pi, (n_rel, dim))
    h, r, t = triples[:, 0], triples[:, 1], triples[:, 2]
    n = len(triples)

    def score(hh, rr, tt):
        pr, pi = np.cos(Rphase[rr]), np.sin(Rphase[rr])
        hr, hi = Ere[hh], Eim[hh]
        # complex multiply h * r
        re = hr * pr - hi * pi
        im = hr * pi + hi * pr
        dre = re - Ere[tt]; dim_ = im - Eim[tt]
        return -np.sqrt(dre**2 + dim_**2 + 1e-9).sum(axis=1)

    for ep in range(epochs):
        idx = RNG.permutation(n)
        for start in range(0, n, 512):
            bi = idx[start:start+512]
            hb, rb, tb = h[bi], r[bi], t[bi]
            tn = RNG.integers(0, n_ent, size=len(bi))
            sp = score(hb, rb, tb); sn = score(hb, rb, tn)
            # logistic loss: want sp high, sn low. gradient via numerical-friendly
            # surrogate: pull tail toward rotated head for positives, push for negs.
            pr, pi = np.cos(Rphase[rb]), np.sin(Rphase[rb])
            hr, hi = Ere[hb], Eim[hb]
            re = hr * pr - hi * pi; im = hr * pi + hi * pr
            dre = re - Ere[tb]; dii = im - Eim[tb]
            dist = np.sqrt(dre**2 + dii**2 + 1e-9)
            w = (1 / (1 + np.exp(sp)))[:, None]    # stronger pull when score low
            # positive: move tail toward (re,im), move head's re/im toward tail
            Ere[tb] += lr * w * (dre / dist)
            Eim[tb] += lr * w * (dii / dist)
            Ere[hb] -= lr * w * (dre / dist) * pr + lr * REG * Ere[hb]
            Eim[hb] -= lr * w * (dii / dist) * pr + lr * REG * Eim[hb]
            # negative: push corrupted tail away from rotated head
            ren = hr * pr - hi * pi; imn = hr * pi + hi * pr
            drn = ren - Ere[tn]; din = imn - Eim[tn]
            dn = np.sqrt(drn**2 + din**2 + 1e-9)
            wn = (1 / (1 + np.exp(-sn)))[:, None]
            Ere[tn] -= lr * wn * (drn / dn)
            Eim[tn] -= lr * wn * (din / dn)
    return (Ere, Eim, Rphase)


def rotate_score(model, h, r, t):
    Ere, Eim, Rphase = model
    pr, pi = np.cos(Rphase[r]), np.sin(Rphase[r])
    hr, hi = Ere[h], Eim[h]
    re = hr * pr - hi * pi; im = hr * pi + hi * pr
    dre = re - Ere[t]; dii = im - Eim[t]
    return -np.sqrt(dre**2 + dii**2 + 1e-9).sum(axis=-1)


def main(model_name='distmult'):
    os.makedirs(OUTDIR, exist_ok=True)
    dp = pd.read_csv(DPOINTS).reset_index(drop=True)
    dp['decision_point_id'] = (dp['patient_id'].astype(str) + '_L'
                               + dp['decision_line'].astype(str) + '_r' + dp.index.astype(str))
    d = dp[dp[TARGET].notna()].copy()
    d[TARGET] = d[TARGET].astype(int)
    dp_target = d.set_index('decision_point_id')[TARGET].to_dict()
    groups = d['patient_id'].values; y = d[TARGET].values

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=PRIMARY_SEED)
    score_rows = []
    for fold, (tr_i, te_i) in enumerate(sgkf.split(d, y, groups)):
        tr_ids = set(d.iloc[tr_i]['decision_point_id'])
        triples, ent, rel, ry, rn, r_resp = build_triples(d, tr_ids, dp_target)
        if model_name == 'rotate':
            model = train_rotate(triples, len(ent), len(rel))
            sc_fn = lambda h, r, t: rotate_score(model, h, r, t)
        else:
            E, R = train_distmult(triples, len(ent), len(rel))
            sc_fn = lambda h, r, t: distmult_score(E, R, h, r, t)
        for _, row in d.iloc[te_i].iterrows():
            T = f"T::{row['decision_point_id']}"
            te_id = ent[T]
            s_yes = float(sc_fn(np.array([te_id]), np.array([r_resp]), np.array([ry]))[0])
            s_no = float(sc_fn(np.array([te_id]), np.array([r_resp]), np.array([rn]))[0])
            score_rows.append({'decision_point_id': row['decision_point_id'], 'fold': fold,
                               'kg_response_score': s_yes - s_no, 'y_true': int(row[TARGET])})
    sc = pd.DataFrame(score_rows)
    suffix = '' if model_name == 'distmult' else f'_{model_name}'
    sc.to_csv(f'{OUTDIR}/phase6a_kg_scores{suffix}.csv', index=False)

    auc = roc_auc_score(sc['y_true'], sc['kg_response_score'])
    ap = average_precision_score(sc['y_true'], sc['kg_response_score'])
    print(f'PHASE 6A - KG-only ({model_name}) link-prediction score')
    print(f'  KG-only AUROC={auc:.3f}  AUPRC={ap:.3f}  (n={len(sc)})')
    print(f'  (chance AUROC=0.5; objective-response prevalence={sc.y_true.mean():.3f})')
    print(f'  scores -> {OUTDIR}/phase6a_kg_scores{suffix}.csv')
    pd.DataFrame([{'metric': f'KG_only_AUROC_{model_name}', 'value': round(auc, 3)},
                  {'metric': f'KG_only_AUPRC_{model_name}', 'value': round(ap, 3)},
                  {'metric': 'n', 'value': len(sc)}]).to_csv(f'{OUTDIR}/phase6a_results{suffix}.csv', index=False)


if __name__ == '__main__':
    import sys
    mn = sys.argv[1] if len(sys.argv) > 1 else 'distmult'
    main(mn)


if __name__ == '__main__':
    main()

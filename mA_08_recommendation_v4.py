#!/usr/bin/env python3
"""FedNS-DDI next-line recommendation layer -- v4 (ranking fixes).

Why v4 exists
-------------
Step 9 explainability (mA_09_explain.py) showed that v3's Stage-2 ranking was not
working, for three separable reasons:

  1. RARE-REGIMEN DOMINANCE. ~63% of each candidate set were regimens seen < 5
     times. Their drug weights are fitted on almost no data, and the SAME 4 rare
     regimens took rank #1 for all 1,995 decision points (top-1 recall = 0).
  2. NO PATIENT x REGIMEN SIGNAL. In an additive logistic model, patient features
     shift every candidate equally, so the ranking was (almost) the same for every
     patient. Only a few interaction terms could reorder candidates.
  3. UNDER-TRAINING. 5 FedAvg rounds x 2 local full-batch epochs = 10 gradient
     steps; weights barely left zero (max mean |SHAP| 0.04 log-odds).

v4 fixes each one behind a flag, so the effect of each fix can be shown
separately (see --ablation):

  --min-support N       candidate library = regimens given >= N times in the
                        TRAINING fold (default 5; v3 behaviour = 1). Mirrors the
                        app.py / rec_01 library rule.
  --interactions        add patient x regimen-class interaction features:
                        class x treatment line, class x prior immunotherapy,
                        class x PD-L1 band, class x EGFR status (default on).
  --rounds/--local-epochs/--lr/--l2
                        proper federated training (FedAvg of L2-regularised
                        logistic regression). --l2 auto picks the penalty by
                        INNER patient-grouped CV on the training fold only (no
                        test-fold information is used).

Everything else -- hard eligibility filter, patient-disjoint clients,
StratifiedGroupKFold outer folds, train-only preprocessing, Stage-3 RotatE
safety re-ranking -- is imported unchanged from mA_08_recommendation_v3.py.

Evaluation (honest version)
---------------------------
Outcomes are only observed for the regimen actually given, so ranking is judged
on WHERE THE GIVEN REGIMEN LANDS, split by whether it worked:
  * top-k recall for responders (given regimen worked) vs non-responders;
    a useful efficacy ranker should place worked regimens higher;
  * intent-to-rank top-k: decision points whose given regimen is not in the
    candidate set count as misses (so the support filter cannot flatter results);
  * random reference on the SAME candidate sets, patient-cluster bootstrap CIs;
  * patient-specificity: how many distinct regimens ever reach rank #1.
No causal claim is made; positivity is violated.
"""
from __future__ import annotations

import argparse
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import mA_08_recommendation_v3 as v3

PRIMARY, SECONDARY = v3.PRIMARY, v3.SECONDARY
L2_GRID = [1e-3, 1e-2, 1e-1, 1.0]

# Run configuration (set from CLI in main(); module-level so mA_09_explain can reuse it).
CFG = dict(min_support=5, interactions=True, rounds=60, local_epochs=5, lr=0.1, l2="auto")
V3_CFG = dict(min_support=1, interactions=False, rounds=5, local_epochs=2, lr=0.03, l2=0.0)


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
NEW_INTERACTIONS = ["int_class_x_line", "int_class_x_prior_io", "int_class_x_pdl1", "int_class_x_egfr"]


def _pdl1_band(v) -> str:
    x = pd.to_numeric(v, errors="coerce")
    return np.select([x.isna(), x < 1, x < 50], ["missing", "<1", "1-49"], default=">=50")


def add_interaction_features(df: pd.DataFrame, interactions: bool) -> pd.DataFrame:
    out = v3.add_interaction_features(df)
    if not interactions:
        return out
    cls = out["candidate_regimen_class"].fillna("unknown").astype(str)
    line = pd.to_numeric(out["decision_line"], errors="coerce").fillna(1).clip(upper=3).astype(int)
    line_s = line.astype(str).replace({"3": "3+"})
    io = v3_exposure(out["prior_io_exposed"])
    out["int_class_x_line"] = cls + "__line" + line_s
    out["int_class_x_prior_io"] = cls + "__priorIO" + io.astype(str)
    out["int_class_x_pdl1"] = cls + "__pdl1" + pd.Series(_pdl1_band(out["pdl1_value"]), index=out.index)
    out["int_class_x_egfr"] = cls + "__egfr_" + out["egfr_status"].fillna("unknown").astype(str).str.lower()
    return out


def v3_exposure(values: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce").fillna(0).gt(0)
    textual = values.astype(str).str.strip().str.lower().isin({"yes", "true", "positive", "exposed", "1", "1.0"})
    return (numeric | textual).astype(int)


def fit_preprocessor(train: pd.DataFrame, interactions: bool):
    cat_cols, num_cols = v3.make_base_features(train)
    cat_cols = cat_cols + ["candidate_exact_regimen"]
    if interactions:
        cat_cols += [c for c in NEW_INTERACTIONS if c in train.columns]
    num_cols = [c for c in num_cols if c not in cat_cols]
    pre = ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
    ])
    pre.fit(train[cat_cols + num_cols])
    return pre, cat_cols + num_cols


# ----------------------------------------------------------------------------
# Federated training: FedAvg of L2-regularised weighted logistic regression
# ----------------------------------------------------------------------------
def federated_fit(X, y, client_ids, seed: int, rounds: int, local_epochs: int, lr: float,
                  l2: float) -> Tuple[np.ndarray, float]:
    """Same protocol as v3.federated_fit (weighted FedAvg, patient-disjoint clients,
    pos_weight for imbalance, full-batch local SGD) plus an L2 penalty on w.
    With l2=0 and v3's rounds/epochs/lr it is numerically identical to v3."""
    v3.seed_all(seed)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32)
    client_ids = np.asarray(client_ids)
    w = torch.zeros(X.shape[1]); b = torch.tensor(0.0)
    pos = max(1.0, float((y == 1).sum())); neg = max(1.0, float((y == 0).sum()))
    pos_weight = torch.tensor(neg / pos)
    clients = [(torch.tensor(X[ix]), torch.tensor(y[ix]), len(ix))
               for c in sorted(pd.unique(client_ids).tolist())
               for ix in [np.where(client_ids == c)[0]] if len(ix)]
    den = float(sum(n for _, _, n in clients))
    for _ in range(rounds):
        states = []
        for Xc, yc, n in clients:
            lw = torch.nn.Parameter(w.clone()); lb = torch.nn.Parameter(b.clone())
            opt = torch.optim.SGD([lw, lb], lr=lr)
            for _ep in range(local_epochs):
                loss = F.binary_cross_entropy_with_logits(Xc @ lw + lb, yc, pos_weight=pos_weight)
                if l2:
                    loss = loss + 0.5 * l2 * (lw * lw).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            states.append((lw.detach(), lb.detach(), n))
        w = sum(s[0] * (s[2] / den) for s in states)
        b = sum(s[1] * (s[2] / den) for s in states)
    return w.numpy(), float(b.item())


def choose_l2(train2: pd.DataFrame, clients: np.ndarray, seed: int, cfg: dict) -> float:
    """Inner patient-grouped 3-fold CV on the TRAINING fold only."""
    y = train2[PRIMARY].astype(int).to_numpy()
    groups = train2["patient_id"].astype(str).to_numpy()
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 1000)
    scores = {l2: [] for l2 in L2_GRID}
    for itr, iva in inner.split(train2, y, groups):
        a, b_ = train2.iloc[itr], train2.iloc[iva]
        pre, cols = fit_preprocessor(a, cfg["interactions"])
        Xa = _dense(pre.transform(a[cols])); Xb = _dense(pre.transform(b_[cols]))
        for l2 in L2_GRID:
            w, b0 = federated_fit(Xa, y[itr], clients[itr], seed, cfg["rounds"], cfg["local_epochs"], cfg["lr"], l2)
            if len(np.unique(y[iva])) == 2:
                scores[l2].append(roc_auc_score(y[iva], Xb @ w + b0))
    return max(L2_GRID, key=lambda l2: (np.mean(scores[l2]) if scores[l2] else -1, l2))


def _dense(X):
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


# ----------------------------------------------------------------------------
# Stage 1 + 2 for one (seed, fold)
# ----------------------------------------------------------------------------
def fit_fold(df: pd.DataFrame, seed: int, fold: int, root: str, n_folds: int, cfg: dict):
    """Returns everything needed to rank AND explain one outer fold."""
    y = df[PRIMARY].fillna(-1).astype(int)
    d = df.loc[y.isin([0, 1])].copy().reset_index(drop=True)
    y = d[PRIMARY].astype(int)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    tr_idx, te_idx = list(splitter.split(d, y, d["patient_id"].astype(str)))[fold]
    train = d.iloc[tr_idx].copy(); test = d.iloc[te_idx].copy()
    train2, _, keep = v3.collapse_rare_train(train, test, min_count=5)
    train2 = add_interaction_features(train2, cfg["interactions"])
    pre, feature_cols = fit_preprocessor(train2, cfg["interactions"])
    cmap = v3.make_client_map(root, v3.CLIENT_K_GLOBAL)
    clients = train2["patient_id"].astype(str).map(cmap)
    if clients.isna().any():
        raise ValueError(f"{int(clients.isna().sum())} training rows have no client assignment")
    clients = clients.to_numpy()
    l2 = choose_l2(train2, clients, seed + fold, cfg) if cfg["l2"] == "auto" else float(cfg["l2"])
    Xtr = _dense(pre.transform(train2[feature_cols]))
    w, b = federated_fit(Xtr, train2[PRIMARY].to_numpy(), clients, seed + fold,
                         cfg["rounds"], cfg["local_epochs"], cfg["lr"], l2)

    # Candidate library: regimens with enough TRAINING support (fix 1).
    support = train["candidate_exact_regimen"].value_counts()
    catalog = {k: r for k, r in v3.build_regimen_catalog(train).items()
               if support.get(k, 0) >= cfg["min_support"]}
    return dict(test=test, keep=keep, pre=pre, feature_cols=feature_cols, w=w, b=b, l2=l2,
                Xtr=Xtr, catalog=catalog)


def fit_full(df: pd.DataFrame, root: str, cfg: dict, seed: int = 17) -> dict:
    """DEPLOYMENT model: the fit_fold recipe applied to ALL labelled decision
    points (no held-out fold). Used by app.py. Its performance is estimated by the
    cross-fitted run (mA_08_v4_out), never by this model itself."""
    y = df[PRIMARY].fillna(-1).astype(int)
    train = df.loc[y.isin([0, 1])].copy().reset_index(drop=True)
    train2, _, keep = v3.collapse_rare_train(train, train.iloc[:0], min_count=5)
    train2 = add_interaction_features(train2, cfg["interactions"])
    pre, feature_cols = fit_preprocessor(train2, cfg["interactions"])
    cmap = v3.make_client_map(root, v3.CLIENT_K_GLOBAL)
    clients = train2["patient_id"].astype(str).map(cmap)
    if clients.isna().any():
        raise ValueError(f"{int(clients.isna().sum())} rows have no client assignment")
    clients = clients.to_numpy()
    l2 = choose_l2(train2, clients, seed, cfg) if cfg["l2"] == "auto" else float(cfg["l2"])
    Xtr = _dense(pre.transform(train2[feature_cols]))
    w, b = federated_fit(Xtr, train2[PRIMARY].to_numpy(), clients, seed,
                         cfg["rounds"], cfg["local_epochs"], cfg["lr"], l2)
    support = train["candidate_exact_regimen"].value_counts()
    catalog = {k: r for k, r in v3.build_regimen_catalog(train).items()
               if support.get(k, 0) >= cfg["min_support"]}
    return dict(keep=keep, pre=pre, feature_cols=feature_cols, w=w, b=b, l2=l2, Xtr=Xtr,
                catalog=catalog, support=support, n_train=len(train2))


def candidate_frame(patient: pd.Series, regimens, keep: set, interactions: bool) -> pd.DataFrame:
    """Model-ready rows for one patient x candidate regimens (same path as build_candidates)."""
    recs = []
    for r in regimens:
        rec = v3.prepare_candidate_row(patient, r)
        rec["candidate_exact_regimen"] = r.exact if r.exact in keep else "__OTHER__"
        recs.append(rec)
    return add_interaction_features(pd.DataFrame(recs), interactions)


def build_candidates(m: dict, seed: int, fold: int, cfg: dict) -> Tuple[pd.DataFrame, List[dict]]:
    recs, decisions = [], []
    for _, patient in m["test"].iterrows():
        eligible = [r for r in m["catalog"].values() if v3.hard_eligible(patient, r)]
        actual = str(patient["candidate_exact_regimen"])
        decisions.append({"seed": seed, "fold": fold, "patient_id": patient["patient_id"],
                          "decision_line": patient["decision_line"], "given_regimen": actual,
                          "label": int(patient[PRIMARY]), "n_candidates": len(eligible),
                          "given_in_candidates": int(actual in {r.exact for r in eligible})})
        for r in eligible:
            rec = v3.prepare_candidate_row(patient, r)
            rec["candidate_exact_regimen"] = r.exact if r.exact in m["keep"] else "__OTHER__"
            rec.update({"_patient_id": patient["patient_id"], "_decision_line": patient["decision_line"],
                        "_candidate_regimen": r.exact, "_given_regimen": actual,
                        "_label": int(patient[PRIMARY]),
                        "_disease_control_label": patient[SECONDARY],
                        "_egfr_status": patient["egfr_status"],
                        "_prior_egfr_tki_progressed": int(patient["prior_egfr_tki_progressed"])})
            recs.append(rec)
    cand = add_interaction_features(pd.DataFrame(recs), cfg["interactions"]) if recs else pd.DataFrame()
    return cand, decisions


def rank_fold(df, seed, fold, root, n_folds, cfg):
    m = fit_fold(df, seed, fold, root, n_folds, cfg)
    cand, decisions = build_candidates(m, seed, fold, cfg)
    if cand.empty:
        return pd.DataFrame(), decisions, m
    Xc = _dense(m["pre"].transform(cand[m["feature_cols"]]))
    cand["efficacy_prob"] = 1.0 / (1.0 + np.exp(-(Xc @ m["w"] + m["b"])))
    out = pd.DataFrame({
        "seed": seed, "fold": fold, "patient_id": cand["_patient_id"], "decision_line": cand["_decision_line"],
        "candidate_regimen": cand["_candidate_regimen"], "given_regimen": cand["_given_regimen"],
        "label": cand["_label"], "disease_control_label": cand["_disease_control_label"],
        "efficacy_prob": cand["efficacy_prob"], "eligible": 1,
        "is_given": (cand["_candidate_regimen"] == cand["_given_regimen"]).astype(int),
        "observed_eligible": 1, "egfr_status": cand["_egfr_status"],
        "prior_egfr_tki_progressed": cand["_prior_egfr_tki_progressed"], "l2": m["l2"],
    })
    return out, decisions, m


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
def evaluate(rankings: pd.DataFrame, decisions: pd.DataFrame, rank_col: str, B: int) -> pd.DataFrame:
    key = ["seed", "fold", "patient_id", "decision_line"]
    given = rankings[rankings.is_given.eq(1)][key + [rank_col]].rename(columns={rank_col: "rank"})
    d = decisions.merge(given, on=key, how="left")
    d["pct"] = d["rank"] / d["n_candidates"]
    rows = []

    def add(metric, sub, col, ref_col=None, group=""):
        if sub.empty:
            return
        v, lo, hi = v3.patient_cluster_bootstrap(sub, col, B)
        ref = float(sub[ref_col].mean()) if ref_col else np.nan
        rows.append({"metric": metric, "group": group, "value": v, "ci_low": lo, "ci_high": hi,
                     "random_reference": ref, "n_decisions": len(sub)})

    cov = d[d.given_in_candidates.eq(1)].copy()
    for k in (1, 3, 5):
        cov[f"top{k}"] = (cov["rank"] <= k).astype(float)
        cov[f"rnd{k}"] = np.minimum(k, cov.n_candidates) / cov.n_candidates
        d[f"itt_top{k}"] = ((d["rank"] <= k) & d.given_in_candidates.eq(1)).astype(float)
        d[f"itt_rnd{k}"] = np.where(d.given_in_candidates.eq(1),
                                    np.minimum(k, d.n_candidates) / d.n_candidates.clip(lower=1), 0.0)
        for grp, sub in [("all", cov), ("responders", cov[cov.label.eq(1)]),
                         ("non_responders", cov[cov.label.eq(0)])]:
            add(f"top{k}_recall", sub, f"top{k}", f"rnd{k}", grp)
        add(f"itt_top{k}_recall", d, f"itt_top{k}", f"itt_rnd{k}", "all")
    cov["neg_pct"] = 1 - cov["pct"]
    for grp, sub in [("responders", cov[cov.label.eq(1)]), ("non_responders", cov[cov.label.eq(0)])]:
        add("given_rank_percentile_from_top", sub, "pct", None, grp)
    add("given_in_candidate_set", d, "given_in_candidates", None, "all")
    # Responder - non-responder gap in top-3 (patient bootstrap of the difference).
    gap = cov.groupby("label")["top3"].mean()
    rows.append({"metric": "top3_responder_minus_nonresponder", "group": "all",
                 "value": float(gap.get(1, np.nan) - gap.get(0, np.nan)), "ci_low": np.nan,
                 "ci_high": np.nan, "random_reference": 0.0, "n_decisions": len(cov)})
    g = rankings[rankings.is_given.eq(1)]
    if g.label.nunique() == 2:
        rows.append({"metric": "auroc_given_regimens_oof", "group": "all",
                     "value": roc_auc_score(g.label, g.efficacy_prob), "ci_low": np.nan,
                     "ci_high": np.nan, "random_reference": 0.5, "n_decisions": len(g)})
    top1 = rankings[rankings[rank_col].eq(1)]
    rows.append({"metric": "distinct_rank1_regimens", "group": "all",
                 "value": top1.candidate_regimen.nunique(), "ci_low": np.nan, "ci_high": np.nan,
                 "random_reference": np.nan, "n_decisions": len(top1)})
    rows.append({"metric": "share_of_most_common_rank1", "group": "all",
                 "value": float(top1.candidate_regimen.value_counts(normalize=True).iloc[0]) if len(top1) else np.nan,
                 "ci_low": np.nan, "ci_high": np.nan, "random_reference": np.nan, "n_decisions": len(top1)})
    return pd.DataFrame(rows)


def run(df, root, seeds, folds, cfg):
    CFG.update(cfg)
    rk, dec = [], []
    for s in seeds:
        for f in range(folds):
            r, dd, m = rank_fold(df, s, f, root, folds, cfg)
            rk.append(r); dec.extend(dd)
            print(f"  seed={s} fold={f}: l2={m['l2']:g}, library={len(m['catalog'])} regimens, "
                  f"{len(r)} candidate rows")
    rankings = pd.concat(rk, ignore_index=True)
    rankings["stage2_rank"] = rankings.groupby(["seed", "fold", "patient_id", "decision_line"])[
        "efficacy_prob"].rank(method="first", ascending=False).astype(int)
    return rankings, pd.DataFrame(dec)


# ----------------------------------------------------------------------------
# Stage 3: safety re-ranking with a VALIDATED pair scorer
# ----------------------------------------------------------------------------
# v3 scored drug pairs with the federated RotatE checkpoint. Its pair scores have
# no signal (AUROC 0.48 on training pairs, 0.42 on held-out pairs; partly due to
# a relation-aggregation bug in mA_05, fixed there, and partly to under-training),
# and its threshold rule picked the HIGHEST score meeting the precision target, so
# a single top pair "certified" a threshold nothing else could reach: Stage 3
# never flagged a single candidate. v4 instead:
#   * scores pairs with Adamic-Adar on the TRAINING DDI graph (fold-0 pair split,
#     identical to mA_05's), held-out pair AUROC ~0.94;
#   * sets the threshold to the LOWEST score whose precision on HELD-OUT pairs
#     (held-out DDIs vs never-observed pairs) is >= target with >= min_flagged
#     pairs flagged; if impossible, predicted flags are switched off and this is
#     printed, never silently ignored;
#   * always flags DrugBank-OBSERVED pairs (known facts), reported separately.
def load_ddi_pairs(root: str, split_seed: int = 17, n_folds: int = 5, fold: int = 0):
    import mA_01_eval_baselines as EV
    kg = pd.read_csv(os.path.join(root, "kg_triples.csv"))
    ddi = kg[kg.role.eq("target")][["src", "rel", "dst"]].drop_duplicates().reset_index(drop=True)
    folds = EV.make_folds(ddi, n_folds, split_seed)        # same split as mA_05
    edges = pd.read_csv(os.path.join(root, "ddi_edges.csv"))
    id2name = {}
    for r in edges.itertuples(index=False):
        id2name.setdefault(str(r.src), str(r.drugA)); id2name.setdefault(str(r.dst), str(r.drugB))

    def pairs(sub):
        return {tuple(sorted((id2name.get(a, a), id2name.get(b, b)))) for a, b in zip(sub.src, sub.dst)}

    train, test = pairs(ddi[folds != fold]), pairs(ddi[folds == fold])
    observed = v3.observed_ddi_pairs(root)
    names = sorted({n for p in observed for n in p})
    return train, test - train, observed, names


def adamic_adar_scores(train_pairs: set, names: List[str]) -> Dict[Tuple[str, str], float]:
    ix = {n: i for i, n in enumerate(names)}
    A = np.zeros((len(names), len(names)))
    for a, b in train_pairs:
        if a in ix and b in ix and a != b:
            A[ix[a], ix[b]] = A[ix[b], ix[a]] = 1.0
    deg = A.sum(1)
    wz = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 2.0)), 0.0)
    AA = (A * wz) @ A.T
    return {(a, b): float(AA[ix[a], ix[b]]) for i, a in enumerate(names) for b in names[i + 1:]}


def calibrate_threshold(scores, heldout_pos: set, observed: set, target: float, min_flagged: int):
    neg = [p for p in scores if p not in observed]
    pos = [p for p in heldout_pos if p in scores]
    x = np.array([scores[p] for p in pos] + [scores[p] for p in neg])
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    auc = float(roc_auc_score(y, x)) if len(pos) and len(neg) else float("nan")
    best = None
    for t in np.unique(x):                                # ascending: lowest passing wins
        flag = x >= t
        n, prec = int(flag.sum()), float(y[flag].mean()) if flag.any() else 0.0
        if n >= min_flagged and prec >= target:
            best = dict(threshold=float(t), heldout_precision=prec, heldout_recall=float(y[flag].sum() / y.sum()),
                        n_flagged=n)
            break
    info = dict(scorer="adamic_adar_train_graph", heldout_auroc=auc, n_heldout_pos=len(pos), n_neg=len(neg),
                precision_target=target, min_flagged=min_flagged, target_met=best is not None,
                **(best or dict(threshold=np.nan, heldout_precision=np.nan, heldout_recall=np.nan, n_flagged=0)))
    return info


def build_stage3(root: str, target: float = 0.90, min_flagged: int = 20) -> dict:
    """Fit the Stage-3 pair scorer and its calibrated threshold (reused by app.py)."""
    train, heldout, observed, names = load_ddi_pairs(root)
    scores = adamic_adar_scores(train, names)
    info = calibrate_threshold(scores, heldout, observed, target, min_flagged)
    thr = info["threshold"] if info["target_met"] else np.inf
    return dict(scores=scores, observed=observed, info=info, threshold=thr)


def ddi_flags(regimen_drugs, other_drugs, s3: dict) -> List[dict]:
    """Flagged (regimen drug, other drug) pairs: DrugBank-observed, or predicted at
    the calibrated threshold. Deterministic order."""
    out = []
    for d in sorted(set(regimen_drugs)):
        for q in sorted(set(other_drugs)):
            if d == q:
                continue
            pair = tuple(sorted((d, q)))
            if pair in s3["observed"]:
                out.append(dict(drug=d, other=q, kind="DrugBank observed", score=np.nan))
            elif s3["scores"].get(pair, -np.inf) >= s3["threshold"]:
                out.append(dict(drug=d, other=q, kind="predicted", score=s3["scores"][pair]))
    return out


def flags_text(flags: List[dict]) -> str:
    return "; ".join(f"{f['drug']} x {f['other']} (" +
                     ("DrugBank observed" if f["kind"] != "predicted" else f"predicted, AA={f['score']:.2f}") + ")"
                     for f in flags)


def rerank(rankings: pd.DataFrame, df: pd.DataFrame, root: str, safety_weight: float,
           target: float = 0.90, min_flagged: int = 20) -> Tuple[pd.DataFrame, dict]:
    s3 = build_stage3(root, target, min_flagged)
    info = s3["info"]
    print(f"Stage-3 DDI scorer: Adamic-Adar | held-out pair AUROC={info['heldout_auroc']:.3f} | "
          f"threshold={info['threshold']:.4f} | held-out precision={info['heldout_precision']:.3f} "
          f"recall={info['heldout_recall']:.3f} (n_flagged={info['n_flagged']}) | target_met={info['target_met']}")
    if not info["target_met"]:
        print("WARNING: precision target not reachable on held-out pairs -> PREDICTED flags disabled; "
              "only DrugBank-observed interactions are flagged.")

    lookup = df.set_index(["patient_id", "decision_line"])["prior_drug_set"]
    catalog = v3.build_regimen_catalog(df)
    cache: Dict[Tuple[str, str], Tuple[int, int, str]] = {}
    obs_n, pred_n, detail = [], [], []
    for r in rankings[["patient_id", "decision_line", "candidate_regimen"]].itertuples(index=False):
        prior = lookup.loc[(r.patient_id, r.decision_line)]
        prior = prior.iloc[0] if isinstance(prior, pd.Series) else prior
        key = (r.candidate_regimen, str(prior))
        if key not in cache:
            fl = ddi_flags(catalog[r.candidate_regimen].drugs, v3.patient_prior_drugs(prior), s3)
            o = sum(f["kind"] != "predicted" for f in fl)
            cache[key] = (o, len(fl) - o, flags_text(fl))
        o, p, h = cache[key]
        obs_n.append(o); pred_n.append(p); detail.append(h)
    out = rankings.copy()
    out["observed_ddi_count"] = obs_n
    out["predicted_ddi_count"] = pred_n
    out["ddi_evidence"] = detail
    # Binary, transparent penalty: any flagged pair (observed, or predicted at
    # >= target held-out precision). Stage-2 probabilities are never modified.
    out["ddi_risk"] = ((out.observed_ddi_count + out.predicted_ddi_count) > 0).astype(float)
    out["rerank_score"] = out["efficacy_prob"] - safety_weight * out["ddi_risk"]
    g = ["seed", "fold", "patient_id", "decision_line"]
    out["stage3_rank"] = out.groupby(g)["rerank_score"].rank(method="first", ascending=False).astype(int)
    out["ddi_threshold"] = info["threshold"]
    return out, info


ABLATION = [
    ("v3_config", V3_CFG),
    ("+support_filter", {**V3_CFG, "min_support": 5}),
    ("+training", {**V3_CFG, "min_support": 5, "rounds": 60, "local_epochs": 5, "lr": 0.1, "l2": "auto"}),
    ("+interactions (v4)", {**V3_CFG, "min_support": 5, "rounds": 60, "local_epochs": 5, "lr": 0.1,
                            "l2": "auto", "interactions": True}),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--no-safety", action="store_true", help="skip Stage-3 safety re-ranking")
    ap.add_argument("--stage2-from", default=None,
                    help="reuse Stage-2 rankings from a finished v4 run folder (same config)")
    ap.add_argument("--ddi-precision", type=float, default=0.90,
                    help="held-out precision required for PREDICTED DDI flags")
    ap.add_argument("--ddi-min-flagged", type=int, default=20,
                    help="minimum held-out pairs flagged at the threshold (stops one lucky pair certifying it)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--seeds", default="17,29,41")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--client-k", type=int, default=5)
    ap.add_argument("--safety-weight", type=float, default=0.15)
    ap.add_argument("--bootstrap-reps", type=int, default=500)
    ap.add_argument("--min-support", type=int, default=CFG["min_support"])
    ap.add_argument("--no-interactions", action="store_true")
    ap.add_argument("--rounds", type=int, default=CFG["rounds"])
    ap.add_argument("--local-epochs", type=int, default=CFG["local_epochs"])
    ap.add_argument("--lr", type=float, default=CFG["lr"])
    ap.add_argument("--l2", default=CFG["l2"], help="'auto' (inner CV on training fold) or a number")
    ap.add_argument("--ablation", action="store_true",
                    help="Stage-2 only: run v3 config, then add each fix in turn")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    outdir = os.path.abspath(args.outdir or os.path.join(root, "mA_08_v4_out"))
    os.makedirs(outdir, exist_ok=True)
    v3.CLIENT_K_GLOBAL = args.client_k
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    df = pd.read_csv(os.path.join(root, "decision_points_nsclc.csv"))
    df[PRIMARY] = pd.to_numeric(df[PRIMARY], errors="coerce")
    df[SECONDARY] = pd.to_numeric(df[SECONDARY], errors="coerce")

    print("=== FedNS-DDI NEXT-LINE RECOMMENDATION v4 ===")
    print("DECISION-SUPPORT ONLY: no causal claim; positivity is violated.")

    if args.ablation:
        allm = []
        for name, cfg in ABLATION:
            print(f"--- ablation: {name} {cfg}")
            rankings, dec = run(df, root, seeds, args.folds, cfg)
            met = evaluate(rankings, dec, "stage2_rank", args.bootstrap_reps)
            met.insert(0, "config", name); allm.append(met)
        abl = pd.concat(allm, ignore_index=True)
        abl.to_csv(os.path.join(outdir, "ablation_metrics.csv"), index=False)
        show = abl[abl.metric.isin(["top1_recall", "top3_recall", "itt_top3_recall", "auroc_given_regimens_oof",
                                    "distinct_rank1_regimens", "top3_responder_minus_nonresponder"])]
        print(show.pivot_table(index=["metric", "group"], columns="config", values="value", sort=False)
              [[n for n, _ in ABLATION]].round(3).to_string())
        print(os.path.join(outdir, "ablation_metrics.csv"))
        return

    cfg = dict(min_support=args.min_support, interactions=not args.no_interactions, rounds=args.rounds,
               local_epochs=args.local_epochs, lr=args.lr,
               l2=args.l2 if args.l2 == "auto" else float(args.l2))
    print(f"config: {cfg}")
    if args.stage2_from:
        # Stage 2 is deterministic given the config; reuse a finished run's rankings.
        src = os.path.abspath(args.stage2_from)
        prev = pd.read_csv(os.path.join(src, "run_config.csv")).iloc[0]
        for k, v in cfg.items():
            if str(prev[k]) != str(v):
                raise SystemExit(f"--stage2-from config mismatch on {k}: {prev[k]} vs {v}")
        stage2_cols = ["seed", "fold", "patient_id", "decision_line", "candidate_regimen", "given_regimen",
                       "label", "disease_control_label", "efficacy_prob", "eligible", "is_given",
                       "observed_eligible", "egfr_status", "prior_egfr_tki_progressed", "l2", "stage2_rank"]
        rankings = pd.read_csv(os.path.join(src, "recommendation_rankings.csv"), usecols=stage2_cols)
        rankings = rankings[rankings.seed.isin(seeds)].reset_index(drop=True)
        dec = pd.read_csv(os.path.join(src, "candidate_coverage.csv"))
        dec = dec[dec.seed.isin(seeds)].reset_index(drop=True)
        print(f"Stage 2 reused from {src}: {len(rankings)} candidate rows")
    else:
        rankings, dec = run(df, root, seeds, args.folds, cfg)
    rank_cols = ["stage2_rank"]
    ddi_info = {}
    if not args.no_safety:
        rankings, ddi_info = rerank(rankings, df, root, args.safety_weight,
                                    args.ddi_precision, args.ddi_min_flagged)
        rank_cols.append("stage3_rank")
    allm = []
    for rc in rank_cols:
        m = evaluate(rankings, dec, rc, args.bootstrap_reps)
        m.insert(0, "stage", rc.replace("_rank", "")); allm.append(m)
    met = pd.concat(allm, ignore_index=True)

    rankings.to_csv(os.path.join(outdir, "recommendation_rankings.csv"), index=False)
    dec.to_csv(os.path.join(outdir, "candidate_coverage.csv"), index=False)
    met.to_csv(os.path.join(outdir, "recommendation_metrics.csv"), index=False)
    pd.DataFrame([{**cfg, "seeds": args.seeds, "folds": args.folds, "client_k": args.client_k,
                   "safety_weight": args.safety_weight, **{f"ddi_{k}": v for k, v in ddi_info.items()},
                   "causal_claim": "NO",
                   "symbolic_features_in_stage2": "NO", "hard_eligibility_filter": "YES"}]) \
        .to_csv(os.path.join(outdir, "run_config.csv"), index=False)
    pd.set_option("display.width", 200)
    print(met.round(3).to_string(index=False))
    print("No causal claim is made; counterfactual outcomes are unobserved.")
    print("OUTPUTS:", outdir)


if __name__ == "__main__":
    main()

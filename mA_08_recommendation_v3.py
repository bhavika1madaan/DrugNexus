"""FedNS-DDI next-line recommendation layer.

Decision-support extension with three stages:
  1) SYMBOLIC candidate generation via hard eligibility rules;
  2) FEDERATED-style efficacy scoring using patient/regimen features only;
  3) NEUROSYMBOLIC safety re-ranking using predicted DDI risk against prior-line drugs.

IMPORTANT LIMITATIONS
---------------------
* This is weak decision support, not a solved clinical prediction task. The prior
  best achievable separation is AUROC ~0.577 (95% CI 0.509-0.644).
* DDI features are deliberately excluded from the Stage-2 efficacy model. Symbolic
  knowledge is used for hard filtering and Stage-3 safety annotation only.
* No causal claim is made; positivity is violated and counterfactual outcomes are
  unobserved. The only valid ranking test is whether the given-and-successful
  regimen outranks the given-and-failed regimen within the generated candidate set.
* Clinical eligibility is a HARD symbolic filter. It is never learned as a preference.
* All preprocessing is fitted inside each StratifiedGroupKFold training fold,
  grouped by patient_id. Rare-regimen collapsing is fit inside the training fold.

Outputs
-------
recommendation_rankings.csv : cross-fitted candidate rankings per decision point.
recommendation_metrics.csv   : AUROC, top-k recall, random-ranking reference, etc.
face_validity_check.csv      : EGFR-positive vs EGFR-negative TKI ranking check.
recommendation_summary.csv   : deployment-oriented summary of Stage-1/2/3 ranks.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import bootstrap
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEEDS = [17, 29, 41]
CLIENT_K_GLOBAL = 5
N_FOLDS = 5
PRIMARY = "label_objective_response"
SECONDARY = "label_disease_control"
MDE_AUROC = 0.018
PRIOR_AUC = 0.577
PRIOR_AUC_LO = 0.509
PRIOR_AUC_HI = 0.644

EGFR_TKIS = {"Afatinib", "Erlotinib", "Gefitinib", "Osimertinib"}
ALK_INHIBITORS = {"Alectinib", "Brigatinib", "Ceritinib", "Crizotinib", "Lorlatinib"}


@dataclass(frozen=True)
class Regimen:
    exact: str
    drugs: Tuple[str, ...]
    regimen_class: str
    vector: Dict[str, int]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_regimen(s: str) -> Tuple[str, ...]:
    if pd.isna(s):
        return tuple()
    parts = [x.strip() for x in re.split(r"[+|;/]", str(s)) if x.strip()]
    # Drug names in this dataset are usually exact; preserve parentheses.
    return tuple(dict.fromkeys(parts))


def build_regimen_catalog(df: pd.DataFrame) -> Dict[str, Regimen]:
    cand_cols = [c for c in df.columns if c.startswith("cand_drug__")]
    by_name = {c[len("cand_drug__"):]: c for c in cand_cols}
    out: Dict[str, Regimen] = {}
    for exact, g in df.groupby("candidate_exact_regimen", dropna=True):
        row = g.iloc[0]
        drugs = split_regimen(exact)
        # Fall back to the binary drug columns if a regimen string contains formatting.
        if not drugs:
            drugs = tuple(sorted([n for n, c in by_name.items() if int(row[c]) == 1]))
        vec = {c: int(row[c]) for c in cand_cols}
        out[str(exact)] = Regimen(
            exact=str(exact),
            drugs=tuple(drugs),
            regimen_class=str(row["candidate_regimen_class"]),
            vector=vec,
        )
    return out


def is_egfr_tki(r: Regimen) -> bool:
    return bool(set(r.drugs) & EGFR_TKIS)


def is_alk_inhibitor(r: Regimen) -> bool:
    return bool(set(r.drugs) & ALK_INHIBITORS)


def hard_eligible(patient: pd.Series, r: Regimen) -> bool:
    """Stage-1 symbolic eligibility. No learned signal enters this decision."""
    egfr = str(patient.get("egfr_status", "untested")).strip().lower()
    alk = str(patient.get("alk_status", "untested")).strip().lower()
    egfr_tki_prog = int(patient.get("prior_egfr_tki_progressed", 0) or 0) == 1
    alk_prog = int(patient.get("prior_alk_inhibitor_progressed", 0) or 0) == 1

    if is_egfr_tki(r):
        # Hard clinical gate: EGFR-positive only, and do not reuse after TKI progression.
        if egfr != "positive" or egfr_tki_prog:
            return False
    if is_alk_inhibitor(r):
        if alk != "positive" or alk_prog:
            return False
    return True


def make_base_features(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    cand_cols = [c for c in df.columns if c.startswith("cand_drug__")]
    cat_cols = [
        "gender", "age_group", "smoking", "stage_initial", "histology",
        "comorbidity_any", "egfr_status", "alk_status", "candidate_regimen_class",
        "prior_last_code", "prior_egfr_tki_exposed", "prior_alk_inhibitor_exposed",
        "prior_platinum_exposed", "prior_io_exposed",
    ]
    num_cols = [
        "decision_line", "n_prior_lines", "n_prior_distinct_drugs",
        "prior_any_progression", "prior_best_was_response", "pdl1_value",
        "age_group",  # duplicated only if categorical; removed below
    ]
    num_cols = [c for c in num_cols if c != "age_group" and c in df.columns]
    cat_cols = [c for c in cat_cols if c in df.columns]

    # Patient-regimen interactions are Stage-2 features; no DDI scores are included.
    interaction_cat = ["int_histology_regimen"]
    interaction_num = [
        "int_egfr_tki_match",
        "int_alk_inhibitor_match",
        "int_prior_platinum",
        "int_prior_io",
    ]
    cat_cols += [c for c in interaction_cat if c in df.columns]
    num_cols += [c for c in interaction_num if c in df.columns]

    return cat_cols, num_cols + cand_cols


def prepare_candidate_row(base: pd.Series, regimen: Regimen) -> Dict[str, object]:
    row = base.copy()
    for c, v in regimen.vector.items():
        row[c] = v
    row["candidate_exact_regimen"] = regimen.exact
    row["candidate_regimen_class"] = regimen.regimen_class
    row["cand_reuses_prior_drug"] = int(any(d in set(split_regimen(str(base.get("prior_drug_set", "")))) for d in regimen.drugs))
    return row.to_dict()


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add patient-regimen interactions without using outcomes or DDI scores."""
    out = df.copy()

    egfr_cols = [
        c for c in out.columns
        if c.startswith("cand_drug__")
        and c.split("cand_drug__", 1)[1] in EGFR_TKIS
    ]
    alk_cols = [
        c for c in out.columns
        if c.startswith("cand_drug__")
        and c.split("cand_drug__", 1)[1] in ALK_INHIBITORS
    ]

    has_egfr_tki = (
        out[egfr_cols].max(axis=1) if egfr_cols
        else pd.Series(0, index=out.index)
    )
    has_alk_inhibitor = (
        out[alk_cols].max(axis=1) if alk_cols
        else pd.Series(0, index=out.index)
    )

    egfr_positive = out["egfr_status"].astype(str).str.strip().str.lower().eq("positive").astype(int)
    alk_positive = out["alk_status"].astype(str).str.strip().str.lower().eq("positive").astype(int)

    out["int_egfr_tki_match"] = egfr_positive * has_egfr_tki.astype(int)
    out["int_alk_inhibitor_match"] = alk_positive * has_alk_inhibitor.astype(int)

    out["int_histology_regimen"] = (
        out["histology"].fillna("unknown").astype(str)
        + "__"
        + out["candidate_regimen_class"].fillna("unknown").astype(str)
    )

    def exposure_flag(column: str) -> pd.Series:
        values = out[column]
        numeric = pd.to_numeric(values, errors="coerce").fillna(0).gt(0)
        textual = values.astype(str).str.strip().str.lower().isin(
            {"yes", "true", "positive", "exposed", "1", "1.0"}
        )
        return (numeric | textual).astype(int)

    prior_platinum = exposure_flag("prior_platinum_exposed")
    prior_io = exposure_flag("prior_io_exposed")

    out["int_prior_platinum"] = (
        prior_platinum
        * out["candidate_regimen_class"].astype(str).eq("Platinum-doublet").astype(int)
    )

    io_classes = {"Immunotherapy", "Chemo-immunotherapy"}
    out["int_prior_io"] = (
        prior_io
        * out["candidate_regimen_class"].astype(str).isin(io_classes).astype(int)
    )

    return out


def collapse_rare_train(train: pd.DataFrame, test: pd.DataFrame, min_count: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame, set]:
    """Collapse rare regimen labels using TRAIN ONLY."""
    tr = train.copy(); te = test.copy()
    counts = tr["candidate_exact_regimen"].value_counts()
    keep = set(counts[counts >= min_count].index)
    tr.loc[~tr["candidate_exact_regimen"].isin(keep), "candidate_exact_regimen"] = "__OTHER__"
    te.loc[~te["candidate_exact_regimen"].isin(keep), "candidate_exact_regimen"] = "__OTHER__"
    return tr, te, keep


def fit_preprocessor(train: pd.DataFrame):
    cat_cols, num_cols = make_base_features(train)
    cat_cols = cat_cols + ["candidate_exact_regimen"]
    num_cols = [c for c in num_cols if c not in cat_cols]
    pre = ColumnTransformer([
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols),
    ])
    pre.fit(train[cat_cols + num_cols])
    return pre, cat_cols + num_cols


def federated_fit(X: np.ndarray, y: np.ndarray, client_ids: np.ndarray, seed: int, rounds: int = 5, local_epochs: int = 3, lr: float = 0.03) -> Tuple[np.ndarray, float]:
    """Small client-local logistic model with weighted FedAvg over patient-disjoint clients."""
    seed_all(seed)
    X = np.asarray(X, dtype=np.float32); y = np.asarray(y, dtype=np.float32); client_ids = np.asarray(client_ids)
    d = X.shape[1]
    w = torch.zeros(d); b = torch.tensor(0.0)
    pos = max(1.0, float((y == 1).sum())); neg = max(1.0, float((y == 0).sum()))
    pos_weight = torch.tensor(neg / pos)
    unique_clients = sorted(pd.unique(client_ids).tolist())
    for _ in range(rounds):
        states = []
        weights = []
        for c in unique_clients:
            ix = np.where(client_ids == c)[0]
            if len(ix) == 0:
                continue
            Xc = torch.tensor(X[ix], dtype=torch.float32); yc = torch.tensor(y[ix], dtype=torch.float32)
            lw = torch.nn.Parameter(w.clone()); lb = torch.nn.Parameter(b.clone())
            opt = torch.optim.SGD([lw, lb], lr=lr)
            for _ep in range(local_epochs):
                logits = Xc @ lw + lb
                loss = F.binary_cross_entropy_with_logits(logits, yc, pos_weight=pos_weight)
                opt.zero_grad(); loss.backward(); opt.step()
            states.append((lw.detach(), lb.detach())); weights.append(len(ix))
        den = float(sum(weights))
        w = sum(st[0] * (n / den) for st, n in zip(states, weights))
        b = sum(st[1] * (n / den) for st, n in zip(states, weights))
    return w.numpy(), float(b.item())


def make_client_map(root: str, k: int) -> Dict[str, str]:
    p = os.path.join(root, "kg_frozen", "patient_client_map.csv")
    if not os.path.exists(p):
        raise FileNotFoundError("patient_client_map.csv is required for federated Stage 2")
    pm = pd.read_csv(p)
    # Use the requested K partition if present; otherwise select the highest available K that equals request.
    if "K" in pm.columns:
        sub = pm[pm.K == k].copy()
        if sub.empty:
            raise ValueError(f"No patient_client_map partition for K={k}")
        pm = sub
    return {str(int(r.patient_id)): str(r.client) for r in pm.itertuples(index=False)}


def random_topk_reference(candidate_sizes: np.ndarray, k: int) -> float:
    return float(np.mean(np.minimum(k, candidate_sizes) / np.maximum(candidate_sizes, 1)))


def random_topk_reference(candidate_sizes: np.ndarray, k: int) -> float:
    return float(np.mean(np.minimum(k, candidate_sizes) / np.maximum(candidate_sizes, 1)))


def rank_candidates(df: pd.DataFrame, seed: int, fold: int, model_root: str, n_folds: int) -> Tuple[pd.DataFrame, List[float], List[float]]:
    y = df[PRIMARY].fillna(-1).astype(int)
    mask = y.isin([0, 1])
    d = df.loc[mask].copy().reset_index(drop=True)
    y = d[PRIMARY].astype(int)
    groups = d["patient_id"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)

    rows = []
    observed_probs = []
    observed_y = []
    for f, (tr_idx, te_idx) in enumerate(splitter.split(d, y, groups)):
        if f != fold:
            continue
        train = d.iloc[tr_idx].copy(); test = d.iloc[te_idx].copy()
        train2, test2, keep_regimens = collapse_rare_train(train, test, min_count=5)
        train2 = add_interaction_features(train2)
        # Preprocessing is fitted INSIDE the training fold. The transformed efficacy model
        # is trained federated across patient-disjoint clients with weighted FedAvg.
        pre, feature_cols = fit_preprocessor(train2)
        client_map = make_client_map(model_root, CLIENT_K_GLOBAL)
        mapped_clients = train2["patient_id"].astype(str).map(client_map)
        if mapped_clients.isna().any():
            missing_n = int(mapped_clients.isna().sum())
            raise ValueError(
                f"{missing_n} training rows have no K={CLIENT_K_GLOBAL} client assignment. "
                "Check kg_frozen\\patient_client_map.csv."
            )
        train_clients = mapped_clients.to_numpy()
        if train2[PRIMARY].nunique() < 2:
            fed_w = None
            fed_b = 0.0
            constant = float(train2[PRIMARY].mean())
        else:
            Xtr = pre.transform(train2[feature_cols])
            Xtr = Xtr.toarray() if hasattr(Xtr, "toarray") else np.asarray(Xtr)
            fed_w, fed_b = federated_fit(Xtr, train2[PRIMARY].to_numpy(), train_clients, seed + f, rounds=5, local_epochs=2, lr=0.03)
            constant = float("nan")

        catalog = build_regimen_catalog(train)
        candidate_records = []
        for idx, patient in test.iterrows():
            eligible = [r for r in catalog.values() if hard_eligible(patient, r)]
            actual = str(patient["candidate_exact_regimen"])
            observed_eligible = int(actual in {r.exact for r in eligible})
            if not eligible:
                continue
            for r in eligible:
                rec = prepare_candidate_row(patient, r)
                rec["candidate_exact_regimen"] = (
                   r.exact if r.exact in keep_regimens else "__OTHER__"
                )
                rec.update({"_seed": seed, "_fold": f, "_patient_id": patient["patient_id"],
                            "_decision_line": patient["decision_line"], "_given_regimen": actual,
                            "_label": int(patient[PRIMARY]),
                            "_disease_control_label": int(patient[SECONDARY]) if pd.notna(patient[SECONDARY]) else np.nan,
                            "_candidate_regimen": r.exact, "_observed_eligible": observed_eligible,
                            "_egfr_status": patient["egfr_status"], "_prior_egfr_tki_progressed": int(patient["prior_egfr_tki_progressed"])})
                candidate_records.append(rec)
        if not candidate_records:
            continue
        cand_df = pd.DataFrame(candidate_records)
        cand_df = add_interaction_features(cand_df)
        Xcand = pre.transform(cand_df[feature_cols])
        Xcand = Xcand.toarray() if hasattr(Xcand, "toarray") else np.asarray(Xcand)
        if train2[PRIMARY].nunique() < 2:
            probs = np.repeat(constant, len(cand_df))
        else:
            probs = 1.0 / (1.0 + np.exp(-(Xcand @ fed_w + fed_b)))
        cand_df["efficacy_prob"] = probs
        for rec in cand_df.to_dict("records"):
            rows.append({
                "seed": rec["_seed"], "fold": rec["_fold"], "patient_id": rec["_patient_id"],
                "decision_line": rec["_decision_line"], "candidate_regimen": rec["_candidate_regimen"],
                "given_regimen": rec["_given_regimen"], "label": rec["_label"],
                "disease_control_label": rec["_disease_control_label"], "efficacy_prob": float(rec["efficacy_prob"]),
                "eligible": 1, "is_given": int(rec["_candidate_regimen"] == rec["_given_regimen"]),
                "observed_eligible": int(rec["_observed_eligible"]), "egfr_status": rec["_egfr_status"],
                "prior_egfr_tki_progressed": int(rec["_prior_egfr_tki_progressed"]),
            })
        # Cross-fitted probability for the observed regimen only when it passed the hard filter.
        obs = cand_df[(cand_df["_candidate_regimen"] == cand_df["_given_regimen"]) & (cand_df["_observed_eligible"] == 1)]
        observed_probs.extend(obs["efficacy_prob"].astype(float).tolist())
        observed_y.extend(obs["_label"].astype(int).tolist())

    return pd.DataFrame(rows), observed_probs, observed_y


def load_rotatE_checkpoint(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state", ckpt.get("state_dict", {}))
    names = ckpt.get("entity_names", [])
    rels = ckpt.get("relation_names", [])
    if not state or not names:
        raise RuntimeError("Global federated checkpoint lacks model_state/entity_names")
    ent = state["ent"].detach().cpu()
    rel_phase = state["rel_phase"].detach().cpu()
    ent_idx = {str(x): i for i, x in enumerate(names)}
    rel_idx = {str(x): i for i, x in enumerate(rels)}
    return ent, rel_phase, ent_idx, rel_idx


def load_drug_name_to_entity(root: str) -> Dict[str, str]:
    # Prefer ddi_edges, which has both DrugBank IDs and canonical drug names.
    ddi = pd.read_csv(os.path.join(root, "ddi_edges.csv"))
    m = {}
    for r in ddi.itertuples(index=False):
        m.setdefault(str(r.drugA), str(r.src)); m.setdefault(str(r.drugB), str(r.dst))
    return m


def rotate_score_pair(ent: torch.Tensor, rel_phase: torch.Tensor, hi: int, ri: int, ti: int, gamma: float = 6.0) -> float:
    h = ent[hi]; t = ent[ti]; ph = rel_phase[ri]
    dim = ph.shape[0]
    hr, hi2 = h[:dim], h[dim:]
    tr, ti2 = t[:dim], t[dim:]
    rc, rs = torch.cos(ph), torch.sin(ph)
    rr = hr * rc - hi2 * rs
    ri2 = hr * rs + hi2 * rc
    return float(gamma - torch.sqrt((rr-tr).pow(2)+(ri2-ti2).pow(2)+1e-9).sum())


def observed_ddi_pairs(root: str) -> set:
    ddi = pd.read_csv(os.path.join(root, "ddi_edges.csv"))
    return {tuple(sorted((str(r.drugA), str(r.drugB)))) for r in ddi.itertuples(index=False)}


def build_ddi_relation_scores(root: str, global_model: str) -> Tuple[Dict[Tuple[str, str], float], set]:
    ent, phase, ent_idx, rel_idx = load_rotatE_checkpoint(global_model)
    name_to_id = load_drug_name_to_entity(root)
    observed = observed_ddi_pairs(root)
    ddi_rels = [r for r in rel_idx if str(r).startswith("ddi_")]
    scores: Dict[Tuple[str, str], float] = {}
    names = sorted(name_to_id)
    for i, a in enumerate(names):
        ea = name_to_id[a]
        if ea not in ent_idx:
            continue
        for b in names[i+1:]:
            eb = name_to_id[b]
            if eb not in ent_idx:
                continue
            mx = -1e9
            for rel in ddi_rels:
                # relation orientation can differ; use max of both directions because risk is pair-level.
                ri = rel_idx[rel]
                mx = max(mx, rotate_score_pair(ent, phase, ent_idx[ea], ri, ent_idx[eb]), rotate_score_pair(ent, phase, ent_idx[eb], ri, ent_idx[ea]))
            scores[(a, b)] = mx
    return scores, observed


def load_or_calibrate_threshold(root: str, pair_scores: Dict[Tuple[str, str], float], observed: set, precision_target: float = 0.90) -> float:
    """Calibrate an M08-specific heuristic threshold; do not reuse the M07 threshold."""
    if not pair_scores:
        raise ValueError("No DDI pair scores were generated; cannot calibrate a safety threshold.")

    # Heuristic calibration against observed DDI pairs and randomly sampled
    # unobserved pairs. This is NOT independent clinical validation.
    pos = [v for p, v in pair_scores.items() if p in observed]
    neg = [v for p, v in pair_scores.items() if p not in observed]
    if not pos or not neg:
        threshold = float(np.quantile(list(pair_scores.values()), 0.95))
        print(
            "M08 DDI threshold fallback: insufficient positive/negative pairs; "
            f"using 95th percentile={threshold:.6f}. Target precision was not verified."
        )
        return threshold

    rng = np.random.default_rng(17)
    neg = list(rng.choice(np.asarray(neg), size=min(len(neg), 5 * len(pos)), replace=False))
    all_scores = np.asarray(pos + neg, dtype=float)
    all_y = np.asarray([1] * len(pos) + [0] * len(neg))
    best = float(np.max(all_scores))
    achieved_ppv = 0.0
    predicted_count = 0
    target_met = False

    for threshold_candidate in np.unique(all_scores)[::-1]:
        pred = all_scores >= threshold_candidate
        ppv = float(all_y[pred].mean()) if pred.any() else 0.0
        if ppv >= precision_target and pred.any():
            best = float(threshold_candidate)
            achieved_ppv = ppv
            predicted_count = int(pred.sum())
            target_met = True
            break

    if not target_met:
        pred = all_scores >= best
        achieved_ppv = float(all_y[pred].mean()) if pred.any() else 0.0
        predicted_count = int(pred.sum())

    print(
        f"M08 DDI heuristic threshold={best:.6f}; "
        f"target_precision={precision_target:.2f}; "
        f"sampled_calibration_precision={achieved_ppv:.3f}; "
        f"predicted_pairs_in_sample={predicted_count}; "
        f"target_met={target_met}"
    )
    print("NOTE: sampled calibration precision is not clinical predictive precision.")
    return best


def safety_risk(candidate: Regimen, prior_drugs: Iterable[str], pair_scores: Dict[Tuple[str, str], float], threshold: float) -> Dict[str, object]:
    prior = set(split_regimen("|".join(prior_drugs))) if not isinstance(prior_drugs, set) else prior_drugs
    # Also tolerate raw prior_drug_set string from the registry.
    if len(prior) == 1 and next(iter(prior)) == "":
        prior = set()
    obs = 0; pred = 0; risks = []
    for d in candidate.drugs:
        for p in prior:
            key = tuple(sorted((d, p)))
            if key in pair_scores:
                score = pair_scores[key]
                if score >= threshold:
                    pred += 1
                    risks.append((d, p, score))
    # The DDI risk used in reranking is a max calibrated predicted score against prior drugs.
    max_score = max([x[2] for x in risks], default=-1e9)
    return {"predicted_ddi_count": pred, "predicted_ddi_max_score": float(max_score), "predicted_ddi_hits_json": json.dumps(risks)}


def patient_prior_drugs(v: object) -> set:
    if pd.isna(v):
        return set()
    return {x.strip() for x in re.split(r"[|;+/,]", str(v)) if x.strip()}


def rerank(rankings: pd.DataFrame, df: pd.DataFrame, root: str, global_model: str, safety_weight: float) -> pd.DataFrame:
    pair_scores, observed = build_ddi_relation_scores(root, global_model)
    threshold = load_or_calibrate_threshold(root, pair_scores, observed)
    # Build a patient lookup from decision data.
    lookup = df.set_index(["patient_id", "decision_line"])
    out = rankings.copy()
    catalog = build_regimen_catalog(df)
    risk_cols = {"predicted_ddi_count": [], "predicted_ddi_max_score": [], "predicted_ddi_hits_json": []}
    for r in out.itertuples(index=False):
        row = lookup.loc[(r.patient_id, r.decision_line)]
        reg = catalog[r.candidate_regimen]
        risk = safety_risk(reg, patient_prior_drugs(row["prior_drug_set"]), pair_scores, threshold)
        for c in risk_cols:
            risk_cols[c].append(risk[c])
    for c, vals in risk_cols.items():
        out[c] = vals
    # Convert the model score to a monotone [0,1] risk for readability.
    finite = out["predicted_ddi_max_score"].replace(-1e9, np.nan)
    if finite.notna().any():
        lo, hi = float(finite.min()), float(finite.max())
        out["ddi_risk"] = 0.0 if hi == lo else ((finite - lo) / (hi - lo)).fillna(0.0)
    else:
        out["ddi_risk"] = 0.0
    # Stage 3 modifies only the ranking score; Stage-2 efficacy probabilities remain untouched.
    out["rerank_score"] = out["efficacy_prob"] - safety_weight * out["ddi_risk"]
    out["stage2_rank"] = out.groupby(["seed", "fold", "patient_id", "decision_line"])["efficacy_prob"].rank(method="first", ascending=False).astype(int)
    out["stage3_rank"] = out.groupby(["seed", "fold", "patient_id", "decision_line"])["rerank_score"].rank(method="first", ascending=False).astype(int)
    out["ddi_threshold"] = threshold
    return out


def patient_cluster_bootstrap(values: pd.DataFrame, value_col: str, B: int, seed: int = 17) -> Tuple[float, float, float]:
    g = values.groupby("patient_id")[value_col].mean().to_numpy(dtype=float)
    if len(g) < 2:
        return float(np.mean(g)), float(np.mean(g)), float(np.mean(g))
    rng = np.random.default_rng(seed)
    boots = np.array([rng.choice(g, size=len(g), replace=True).mean() for _ in range(B)])
    return float(g.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--global-model", required=True)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--seeds", default="17,29,41")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--safety-weight", type=float, default=0.15)
    ap.add_argument("--client-k", type=int, default=5)
    ap.add_argument("--bootstrap-reps", type=int, default=500)
    args = ap.parse_args()
    root = os.path.abspath(args.root)
    outdir = os.path.abspath(args.outdir or root)
    os.makedirs(outdir, exist_ok=True)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    global CLIENT_K_GLOBAL
    CLIENT_K_GLOBAL = args.client_k

    df = pd.read_csv(os.path.join(root, "decision_points_nsclc.csv"))
    df[PRIMARY] = pd.to_numeric(df[PRIMARY], errors="coerce")
    df[SECONDARY] = pd.to_numeric(df[SECONDARY], errors="coerce")

    print("=== FedNS-DDI NEXT-LINE RECOMMENDATION ===")
    print("DECISION-SUPPORT ONLY: no causal claim; positivity is violated.")
    print(f"Prior best achievable separation constraint: AUROC ~{PRIOR_AUC:.3f} (95% CI {PRIOR_AUC_LO:.3f}-{PRIOR_AUC_HI:.3f}).")
    print(f"Symbolic/DDI features are EXCLUDED from Stage 2 efficacy; MDE={MDE_AUROC:.3f} AUROC.")
    print("Clinical eligibility is a HARD SYMBOLIC FILTER and is not learned.")

    all_rankings = []
    for seed in seeds:
        for fold in range(args.folds):
            r, _, _ = rank_candidates(df, seed, fold, root, args.folds)
            if not r.empty:
                all_rankings.append(r)
    if not all_rankings:
        raise RuntimeError(
            "No candidate rankings were generated. Check response labels, candidate catalog, "
            "hard eligibility filters, and fold settings."
        )
    rankings = pd.concat(all_rankings, ignore_index=True)
    # The first pass above uses only the requested fold for each seed. With 5 folds, all rows are covered once per seed.
    rankings = rerank(rankings, df, root, args.global_model, args.safety_weight)

    # Per-decision ranks / top-k recall against same candidate sets.
    grp = rankings.groupby(["seed", "fold", "patient_id", "decision_line"], sort=False)
    summary_rows = []
    coverage_rows = []

    for key, g in grp:
        actual = g[g.is_given.eq(1) & g.observed_eligible.eq(1)]

        coverage_rows.append({
            "seed": key[0],
            "fold": key[1],
            "patient_id": key[2],
            "decision_line": key[3],
            "n_candidates": len(g),
            "given_regimen_present": int(not actual.empty),
        })

        if actual.empty:
            continue

        a = actual.iloc[0]
        n = len(g)
        summary_rows.append({
            "seed": key[0], "fold": key[1], "patient_id": key[2], "decision_line": key[3],
            "n_candidates": n, "given_label": int(a.label),
            "stage2_rank": int(a.stage2_rank), "stage3_rank": int(a.stage3_rank),
            "stage2_top1": int(a.stage2_rank <= 1), "stage2_top3": int(a.stage2_rank <= 3),
            "stage3_top1": int(a.stage3_rank <= 1), "stage3_top3": int(a.stage3_rank <= 3),
            "random_top3": min(3, n) / n,
            "random_top1": 1.0 / n,
            "egfr_status": a.egfr_status,
            "prior_egfr_tki_progressed": int(a.prior_egfr_tki_progressed),
        })
    point = pd.DataFrame(summary_rows)
    coverage = pd.DataFrame(coverage_rows)
    candidate_coverage = (
        float(coverage["given_regimen_present"].mean()) if not coverage.empty else float("nan")
    )

    given_rows = rankings.loc[rankings["is_given"].eq(1)]

    auc = (
        float(roc_auc_score(given_rows["label"], given_rows["efficacy_prob"]))
        if given_rows["label"].nunique() == 2
        else float("nan")
    )
    metrics = []
    for k in [1, 3, 5]:
        if point.empty:
            obs = rnd = float("nan")
        else:
            obs = float(point[f"stage2_top{k}"] .mean()) if f"stage2_top{k}" in point else float((point.stage2_rank <= k).mean())
            rnd = random_topk_reference(point.n_candidates.to_numpy(), k)
        metrics.append({"metric": f"top{k}_recall_stage2", "value": obs, "random_reference": rnd})
        if k in (1, 3):
            metrics.append({"metric": f"top{k}_recall_stage3", "value": float((point.stage3_rank <= k).mean()), "random_reference": rnd})
    metrics.append({"metric": "auroc_given_regimens_oof", "value": auc, "random_reference": 0.5})
    metrics.append({"metric": "prior_auc_constraint", "value": PRIOR_AUC, "random_reference": np.nan})
    metrics.append({"metric": "minimum_detectable_effect_80pct", "value": MDE_AUROC, "random_reference": np.nan})
    metrics.append({"metric": "given_regimen_candidate_coverage", "value": candidate_coverage, "random_reference": np.nan})
    met = pd.DataFrame(metrics)

    # Mandatory face-validity check: the symbolic filter must never admit EGFR-TKIs
    # for EGFR-negative patients, and must exclude them after prior TKI progression.
    catalog = build_regimen_catalog(df)
    fv_rows = []
    egfr_tki_regimens = [r for r in catalog.values() if is_egfr_tki(r)]
    for status in ["positive", "negative", "untested"]:
        sub = df[df.egfr_status.astype(str).str.lower().eq(status)]
        eligible_n = 0
        total_n = int(len(sub))
        for _, p in sub.iterrows():
            eligible_n += sum(hard_eligible(p, r) for r in egfr_tki_regimens)
        denom = max(1, total_n * max(1, len(egfr_tki_regimens)))
        fv_rows.append({
            "check": "hard_EGFR_TKI_filter", "group": f"EGFR_{status}",
            "n_decision_points": total_n, "n_eligible_TKI_candidates": int(eligible_n),
            "eligible_fraction": float(eligible_n / denom),
        })
    neg_ok = all(r["n_eligible_TKI_candidates"] == 0 for r in fv_rows if r["group"] == "EGFR_negative")
    pos_row = next((r for r in fv_rows if r["group"] == "EGFR_positive"), None)
    pos_ok = bool(pos_row and pos_row["n_eligible_TKI_candidates"] > 0)
    prog_bad = 0; prog_total = 0
    for _, p in df[df.prior_egfr_tki_progressed.eq(1)].iterrows():
        prog_total += 1
        prog_bad += sum(hard_eligible(p, r) for r in egfr_tki_regimens)
    fv_rows.append({
        "check": "hard_EGFR_TKI_post_progression_filter", "group": "prior_TKI_progressed",
        "n_decision_points": prog_total, "n_eligible_TKI_candidates": int(prog_bad),
        "eligible_fraction": float(prog_bad / max(1, prog_total * max(1, len(egfr_tki_regimens)))),
    })
    pass_all = neg_ok and pos_ok and prog_bad == 0
    fv_rows.append({
        "check": "FACE_VALIDITY_RESULT", "group": "PASS" if pass_all else "FAIL",
        "n_decision_points": 0, "n_eligible_TKI_candidates": 0, "eligible_fraction": np.nan,
    })
    face = pd.DataFrame(fv_rows)

    # Secondary-label descriptive check only; not used to change the model/ranker.
    summary = pd.DataFrame([{
        "n_decision_points": int(point[["patient_id","decision_line"]].drop_duplicates().shape[0]),
        "n_patients": int(df.patient_id.nunique()),
        "mean_candidates": float(point.n_candidates.mean()),
        "median_candidates": float(point.n_candidates.median()),
        "share_decisions_with_3_candidates": float((point.n_candidates == 3).mean()),
        "candidate_coverage_among_nonempty_candidate_sets": candidate_coverage,
        "n_decision_groups_with_candidates": int(len(coverage)),
        "n_decision_groups_with_given_regimen_present": int(coverage["given_regimen_present"].sum()) if not coverage.empty else 0,
        "stage2_auroc": auc,
        "stage2_top3": float((point.stage2_rank <= 3).mean()),
        "random_top3_same_sets": random_topk_reference(point.n_candidates.to_numpy(), 3),
        "stage3_top3": float((point.stage3_rank <= 3).mean()),
        "random_top1_same_sets": random_topk_reference(point.n_candidates.to_numpy(), 1),
        "prior_best_auc": PRIOR_AUC,
        "prior_auc_ci_low": PRIOR_AUC_LO,
        "prior_auc_ci_high": PRIOR_AUC_HI,
        "mde_80pct_auc": MDE_AUROC,
        "safety_weight": args.safety_weight,
        "causal_claim": "NO",
        "symbolic_features_in_stage2": "NO",
        "hard_eligibility_filter": "YES",
    }])

    rankings.to_csv(os.path.join(outdir, "recommendation_rankings.csv"), index=False)
    coverage.to_csv(os.path.join(outdir, "candidate_coverage.csv"), index=False)
    met.to_csv(os.path.join(outdir, "recommendation_metrics.csv"), index=False)
    face.to_csv(os.path.join(outdir, "face_validity_check.csv"), index=False)
    summary.to_csv(os.path.join(outdir, "recommendation_summary.csv"), index=False)

    print(f"AUC (OOF given-regimen efficacy): {auc:.3f} | prior constraint ~{PRIOR_AUC:.3f} (95% CI {PRIOR_AUC_LO:.3f}-{PRIOR_AUC_HI:.3f})")
    if np.isfinite(auc) and auc > PRIOR_AUC_HI:
        print("CONSTRAINT AUDIT: observed AUROC is above the prior-run 95% CI; this is NOT evidence of improvement.")
        print("CONSTRAINT AUDIT: treat this as a protocol/candidate-construction mismatch until the prior candidate sets are reproduced exactly.")
    print(f"GIVEN-REGIMEN CANDIDATE COVERAGE (among nonempty candidate sets): {candidate_coverage:.3f}")
    print(f"TOP-3 RECALL: {float((point.stage2_rank <= 3).mean()):.3f} | RANDOM SAME-SETS: {random_topk_reference(point.n_candidates.to_numpy(),3):.3f}")
    share3 = float((point.n_candidates == 3).mean()) if not point.empty else float('nan')
    print(f"24% prior-run triviality check: current share with exactly 3 candidates = {share3:.3f}")
    if np.isfinite(share3) and abs(share3 - 0.24) > 0.05:
        print("CONSTRAINT AUDIT: candidate-set cardinalities do not reproduce the prior ~24% exactly-3 condition; do not compare top-k numbers as if protocols were identical.")
    print("FACE-VALIDITY CHECK (MANDATORY):")
    if not face.empty:
        print(face.to_string(index=False))
    else:
        print("FAIL: no EGFR-TKI candidate rows were generated, so the check is not supported by this candidate catalog.")
    print("No causal claim is made; counterfactual outcomes are unobserved.")
    print("OUTPUTS:")
    for f in ["recommendation_rankings.csv", "candidate_coverage.csv", "recommendation_metrics.csv", "face_validity_check.csv", "recommendation_summary.csv"]:
        print(os.path.join(outdir, f))


if __name__ == "__main__":
    main()


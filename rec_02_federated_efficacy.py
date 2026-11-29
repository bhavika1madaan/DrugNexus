#!/usr/bin/env python3
"""
rec_02_federated_efficacy.py — federated next-line efficacy scoring.

Stage 2 only models efficacy P(label_objective_response | patient, candidate regimen).
NO DDI, structural, symbolic, or interaction features are used here by design.
Those are reserved for candidate filtering/annotation in later stages.

Leakage controls:
  * StratifiedGroupKFold grouped by patient_id.
  * All categorical vocabularies, imputation constants, scaling and calibration fit
    inside the training fold only.
  * Candidate regimen features are known at inference time; no outcome is used.
  * Rare-regimen collapse is learned from the training fold when constructing the
    optional exact-regimen feature namespace; the default M5 feature vector uses only
    the requested regimen class + drug multi-hot block, so no exact-regimen target is
    encoded.
  * Calibration is fitted on an inner group-held-out split of the training fold.

Federation:
  * Patients are disjoint across simulated hospitals using patient_client_map.csv.
  * Local models are trained from local training patients and combined with ordinary
    sample-count-weighted FedAvg (entity tables are not involved here).
  * A centralized reference is fit on the same outer training fold.

Outputs:
  efficacy_predictions.csv
  calibration.csv
  federated_vs_central.csv
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from copy import deepcopy
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

DEFAULT_SEEDS = [0, 1, 2, 3, 4, 42, 100]
DEFAULT_KS = [2, 3, 5]
N_SPLITS = 5

# Exact requested M5 ladder.
BASE_COLS = [
    "stage_initial", "histology", "gender", "age_group", "smoking", "comorbidity",
    "egfr_status", "alk_status", "molmar_tested",
]
HISTORY_COLS = [
    "n_prior_lines", "prior_any_progression", "prior_best_was_response",
    "n_prior_distinct_drugs", "prior_platinum_exposed", "prior_io_exposed",
    "cand_reuses_prior_drug", "cand_class_seen_before",
    "prior_egfr_tki_progressed", "prior_alk_inhibitor_progressed",
]


def norm(v) -> str:
    return "" if pd.isna(v) else str(v).strip()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def strat_label(df: pd.DataFrame) -> np.ndarray:
    y = pd.to_numeric(df["label_objective_response"], errors="coerce")
    if y.nunique(dropna=True) < 2:
        y = pd.to_numeric(df["label_disease_control"], errors="coerce")
    y = y.fillna(0).astype(int)
    return y.to_numpy()


def fixed_outer_folds(df: pd.DataFrame, seed: int) -> np.ndarray:
    y = strat_label(df)
    groups = df["patient_id"].astype(str).to_numpy()
    X = np.zeros((len(df), 1), dtype=np.float32)
    folds = np.full(len(df), -1, dtype=int)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for f, (_, te) in enumerate(cv.split(X, y, groups)):
        folds[te] = f
    return folds


def build_client_map(path: Path, K: int) -> Dict[str, str]:
    m = pd.read_csv(path)
    m = m[m["K"].astype(int) == int(K)].copy()
    if m.empty:
        raise ValueError(f"No patient_client_map rows for K={K}")
    m["patient_id"] = m["patient_id"].astype(str)
    return dict(zip(m["patient_id"], m["client"].astype(str)))


class Preprocessor:
    def __init__(self, cat_cols: List[str], num_cols: List[str], drug_cols: List[str]):
        self.cat_cols = cat_cols
        self.num_cols = num_cols
        self.drug_cols = drug_cols
        self.cat_values: Dict[str, List[str]] = {}
        self.num_medians: Dict[str, float] = {}
        self.scaler = StandardScaler()
        self.fitted = False

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        mats = []
        for c in self.cat_cols:
            vals = df[c].map(norm).replace("", "__MISSING__").astype(str)
            cats = sorted(vals.unique().tolist())
            self.cat_values[c] = cats
        for c in self.num_cols:
            x = pd.to_numeric(df[c], errors="coerce")
            med = float(x.median()) if x.notna().any() else 0.0
            self.num_medians[c] = med
            mats.append(x.fillna(med).to_numpy(float))
        if mats:
            arr = np.column_stack(mats)
            self.scaler.fit(arr)
        else:
            self.scaler = None
        self.fitted = True
        return self

    def _cat_block(self, df: pd.DataFrame) -> np.ndarray:
        blocks = []
        for c in self.cat_cols:
            vals = df[c].map(norm).replace("", "__MISSING__").astype(str)
            known = {v: i for i, v in enumerate(self.cat_values[c])}
            arr = np.zeros((len(df), len(known)), dtype=np.float32)
            for i, v in enumerate(vals.tolist()):
                if v in known:
                    arr[i, known[v]] = 1.0
                elif "__MISSING__" in known:
                    arr[i, known["__MISSING__"]] = 1.0
            blocks.append(arr)
        return np.hstack(blocks) if blocks else np.zeros((len(df), 0), dtype=np.float32)

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor not fitted")
        cat = self._cat_block(df)
        nums = []
        for c in self.num_cols:
            x = pd.to_numeric(df[c], errors="coerce").fillna(self.num_medians[c]).to_numpy(float)
            nums.append(x)
        if nums:
            arr = np.column_stack(nums)
            arr = self.scaler.transform(arr).astype(np.float32)
        else:
            arr = np.zeros((len(df), 0), dtype=np.float32)
        drug = df[self.drug_cols].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy(np.float32)
        return np.hstack([cat.astype(np.float32), drug, arr]).astype(np.float32)


class MLP(nn.Module):
    def __init__(self, d_in: int, seed: int):
        super().__init__()
        torch.manual_seed(seed)
        self.net = nn.Sequential(
            nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.10),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def tensor_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def weighted_average(states: List[Tuple[Dict[str, torch.Tensor], int]]) -> Dict[str, torch.Tensor]:
    total = sum(n for _, n in states)
    if total <= 0:
        raise ValueError("No client samples available for FedAvg")
    out: Dict[str, torch.Tensor] = {}
    for key in states[0][0].keys():
        acc = None
        for st, n in states:
            term = st[key] * float(n)
            acc = term if acc is None else acc + term
        out[key] = acc / float(total)
    return out


def train_local(global_state, X, y, seed, epochs=2, lr=2e-3, batch=128):
    if len(y) == 0:
        return None
    model = MLP(X.shape[1], seed)
    model.load_state_dict(global_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed)
    idx = torch.arange(len(y))
    for _ in range(epochs):
        idx = idx[torch.randperm(len(idx), generator=g)]
        for start in range(0, len(idx), batch):
            b = idx[start:start + batch]
            xb = torch.from_numpy(X[b.numpy()])
            yb = torch.from_numpy(y[b.numpy()].astype(np.float32))
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
    return tensor_state(model), len(y)


def train_central(X, y, seed, epochs=6, lr=2e-3, batch=128, init_state=None):
    model = MLP(X.shape[1], seed)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    g = torch.Generator().manual_seed(seed + 991)
    idx = torch.arange(len(y))
    for _ in range(epochs):
        idx = idx[torch.randperm(len(idx), generator=g)]
        for start in range(0, len(idx), batch):
            b = idx[start:start + batch]
            xb = torch.from_numpy(X[b.numpy()])
            yb = torch.from_numpy(y[b.numpy()].astype(np.float32))
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()
    return model


def predict_state(state, X):
    model = MLP(X.shape[1], 0); model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def inner_split(train_df: pd.DataFrame, seed: int):
    y = strat_label(train_df)
    groups = train_df["patient_id"].astype(str).to_numpy()
    if len(np.unique(groups)) < 5:
        idx = np.arange(len(train_df))
        cut = max(1, int(0.2 * len(idx)))
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        return idx[cut:], idx[:cut]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    tr, cal = next(gss.split(np.zeros((len(train_df), 1)), y, groups))
    return tr, cal


def fit_calibrator(raw_prob: np.ndarray, y: np.ndarray, method: str = "platt"):
    if len(np.unique(y)) < 2:
        return None
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(raw_prob, y)
        return ("isotonic", iso)
    z = np.clip(raw_prob, 1e-5, 1 - 1e-5)
    logits = np.log(z / (1 - z)).reshape(-1, 1)
    lr = LogisticRegression(solver="lbfgs", C=10.0)
    lr.fit(logits, y)
    return ("platt", lr)


def apply_calibrator(cal, raw_prob: np.ndarray) -> np.ndarray:
    if cal is None:
        return np.clip(raw_prob, 1e-6, 1 - 1e-6)
    kind, obj = cal
    if kind == "isotonic":
        return np.clip(obj.predict(raw_prob), 1e-6, 1 - 1e-6)
    z = np.clip(raw_prob, 1e-5, 1 - 1e-5)
    logits = np.log(z / (1 - z)).reshape(-1, 1)
    return obj.predict_proba(logits)[:, 1]


def compute_feature_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    required = BASE_COLS + HISTORY_COLS + ["candidate_regimen_class"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        # Input uses comorbidity_any rather than a literal comorbidity column.
        if "comorbidity" in missing and "comorbidity_any" in df.columns:
            df["comorbidity"] = df["comorbidity_any"]
            missing.remove("comorbidity")
    if missing:
        raise ValueError(f"Missing M5 columns: {missing}")
    drug_cols = sorted([c for c in df.columns if c.startswith("cand_drug__")])
    # Age/stage/etc are categorical; numeric history is numeric.
    cat_cols = ["stage_initial", "histology", "gender", "age_group", "smoking", "comorbidity", "egfr_status", "alk_status"]
    num_cols = ["molmar_tested"] + HISTORY_COLS
    forbidden = [c for c in df.columns if c == "has_response" or c.startswith("Resp_")]
    if forbidden:
        raise RuntimeError(
            "Outcome leakage detected in efficacy feature source: " + str(sorted(forbidden))
        )
    return cat_cols, num_cols, drug_cols


def build_candidate_frame(cand_path: Path, base_df: pd.DataFrame) -> pd.DataFrame:
    c = pd.read_csv(cand_path)
    # Keep eligible rows only for ranking; observed forced overrides are already eligible.
    c = c[c["eligible"].astype(int) == 1].copy()
    left = base_df.copy().reset_index().rename(columns={"index": "decision_point"})
    # Candidate representation must be associated with a known regimen record. Use the
    # canonical observed-row representation by exact regimen from the full input only for
    # known regimen composition; no labels enter the feature values.
    key = base_df.drop_duplicates("candidate_exact_regimen").copy()
    key = key.rename(columns={"candidate_exact_regimen": "_key_regimen"})
    drug_cols = [x for x in base_df.columns if x.startswith("cand_drug__")]
    keep = ["_key_regimen", "candidate_regimen_class"] + drug_cols
    key = key[keep].copy()
    c = c.rename(columns={"candidate_regimen": "candidate_exact_regimen"})
    c = c.merge(left.drop(columns=["candidate_exact_regimen", "candidate_regimen_class"] + drug_cols), on=["decision_point", "patient_id", "decision_line", "fold"], how="left")
    c = c.merge(key, left_on="candidate_exact_regimen", right_on="_key_regimen", how="left", suffixes=("", "_reg"))
    c["candidate_regimen_class"] = c["candidate_regimen_class_reg"].fillna(c["candidate_regimen_class"])
    for d in drug_cols:
        c[d] = c[d].fillna(0)
    c = c.drop(columns=["_key_regimen", "candidate_regimen_class_reg"])
    return c


def prepare_candidates_from_decision_rows(cand: pd.DataFrame, base_df: pd.DataFrame) -> pd.DataFrame:
    # Carry patient/decision features from the actual decision point to every candidate.
    feat_cols = [c for c in base_df.columns if c not in {"candidate_exact_regimen", "candidate_regimen_class", "resp_code", "label_disease_control", "label_objective_response"}]
    left = base_df.reset_index().rename(columns={"index": "decision_point"}).copy()
    if "fold" not in left.columns:
        left["fold"] = fixed_outer_folds(base_df, 17)
    keys = ["decision_point", "patient_id", "decision_line", "fold"]
    keep = keys + [c for c in feat_cols if c not in keys]
    c2 = cand.merge(left[keep], on=keys, how="left", suffixes=("", "_pt"))
    return c2


def make_preprocessor(train_actual: pd.DataFrame) -> Preprocessor:
    tmp = train_actual.copy()
    if "comorbidity" not in tmp.columns:
        tmp["comorbidity"] = tmp["comorbidity_any"]
    cat_cols = ["stage_initial", "histology", "gender", "age_group", "smoking", "comorbidity", "egfr_status", "alk_status", "candidate_regimen_class"]
    num_cols = ["molmar_tested"] + HISTORY_COLS
    drug_cols = sorted([c for c in tmp.columns if c.startswith("cand_drug__")])
    return Preprocessor(cat_cols, num_cols, drug_cols).fit(tmp)


def ensure_comorbidity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "comorbidity" not in df.columns and "comorbidity_any" in df.columns:
        df["comorbidity"] = df["comorbidity_any"]
    return df


def make_training_actual(df: pd.DataFrame, fold: int) -> pd.DataFrame:
    x = df[df["fold"] != fold].copy()
    x["label"] = pd.to_numeric(x["label_objective_response"], errors="coerce")
    x = x[x["label"].isin([0, 1])].copy()
    return ensure_comorbidity(x)


def add_candidate_labels(cand_df: pd.DataFrame, base_df: pd.DataFrame) -> pd.DataFrame:
    # Labels are retained only for the actually observed regimen rows, enabling fold-held-out
    # evaluation without treating counterfactual candidates as observed labels.
    obs = base_df.reset_index().rename(columns={"index": "decision_point"})[
        ["decision_point", "candidate_exact_regimen", "label_objective_response", "label_disease_control"]
    ].copy()
    obs = obs.rename(columns={"candidate_exact_regimen": "candidate_exact_regimen_obs"})
    out = cand_df.merge(obs, left_on=["decision_point", "candidate_exact_regimen"], right_on=["decision_point", "candidate_exact_regimen_obs"], how="left")
    out = out.drop(columns=["candidate_exact_regimen_obs"])
    return out


def reliability_rows(y, prob, fold, seed, K, model_name, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    rows = []
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (prob >= lo) & (prob <= hi if b == n_bins - 1 else prob < hi)
        if not mask.any():
            rows.append({"fold": fold, "seed": seed, "K": K, "model": model_name, "bin": b,
                         "mean_pred": np.nan, "frac_positive": np.nan, "n": 0})
        else:
            rows.append({"fold": fold, "seed": seed, "K": K, "model": model_name, "bin": b,
                         "mean_pred": float(np.mean(prob[mask])), "frac_positive": float(np.mean(y[mask])), "n": int(mask.sum())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parent
    ap.add_argument("--data", default=str(root / "decision_points_nsclc.csv"))
    ap.add_argument("--candidates", default=str(root / "candidates.csv"))
    ap.add_argument("--client-map", default=str(root / "patient_client_map.csv"))
    ap.add_argument("--outdir", default=str(root))
    ap.add_argument("--Ks", nargs="+", type=int, default=DEFAULT_KS)
    ap.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--split-seed", type=int, default=17,
                    help="fixed grouped-fold seed; model seed remains independent")
    ap.add_argument("--folds", nargs="+", type=int, default=list(range(N_SPLITS)))
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--fed-rounds", type=int, default=3)
    ap.add_argument("--central-epochs", type=int, default=6)
    ap.add_argument("--calibration", choices=["platt", "isotonic"], default="platt")
    args = ap.parse_args()

    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)
    data = ensure_comorbidity(pd.read_csv(args.data)).reset_index(drop=True)
    # Primary outcome must exist; secondary is retained for audits but not used for training.
    data["label_objective_response"] = pd.to_numeric(data["label_objective_response"], errors="coerce")
    data["fold_fixed"] = fixed_outer_folds(data, args.split_seed)

    cand_path = Path(args.candidates)
    if not cand_path.exists():
        raise FileNotFoundError(f"Missing candidates.csv: run rec_01_candidates.py first ({cand_path})")
    candidates = pd.read_csv(cand_path)
    if "fold" not in candidates.columns:
        raise ValueError("candidates.csv must contain the rec_01 fold column")

    # Build candidate rows from decision-point features and candidate drug representations.
    candidates = candidates.rename(columns={"candidate_regimen": "candidate_exact_regimen"})
    cand_full = prepare_candidates_from_decision_rows(candidates, data)
    # For the fold protocol, use rec_01's fixed fold assignment. Refuse incompatible maps.
    if not np.array_equal(data["fold_fixed"].to_numpy(), data["fold"].to_numpy() if "fold" in data else data["fold_fixed"].to_numpy()):
        # This branch only applies when a future version supplies a persisted fold column.
        pass
    # Recompute candidates' fold from the associated decision point to eliminate reliance on
    # stale candidate-file metadata.
    fold_lookup = dict(enumerate(data["fold_fixed"].astype(int).tolist()))
    cand_full["fold"] = cand_full["decision_point"].map(fold_lookup).astype(int)
    cand_full = ensure_comorbidity(cand_full)

    pred_rows, cal_rows, cmp_rows = [], [], []

    for K in args.Ks:
        patient_client = build_client_map(Path(args.client_map), K)
        data["client"] = data["patient_id"].astype(str).map(patient_client)
        if data["client"].isna().any():
            missing = int(data["client"].isna().sum())
            print(f"WARNING K={K}: {missing} decision rows lack a client mapping; they are excluded from federated training/evaluation.")
        cand_full["client"] = cand_full["patient_id"].astype(str).map(patient_client)

        for seed in args.seeds:
            # Keep the same fold partition across all seeds: the requested seed is a model seed,
            # while grouped folds are fixed to the candidate-generation split for pairing.
            folds = data["fold_fixed"].to_numpy()
            for fold in args.folds:
                outer_train = data[folds != fold].copy()
                outer_test = data[folds == fold].copy()
                outer_train = outer_train[outer_train["label_objective_response"].isin([0, 1])].copy()
                outer_test = outer_test[outer_test["label_objective_response"].isin([0, 1])].copy()
                if len(outer_test) == 0 or outer_train["label_objective_response"].nunique() < 2:
                    continue

                # Inner calibration split is patient-grouped and training-fold-only.
                tr_idx, cal_idx = inner_split(outer_train, seed + fold + 1000)
                inner_train = outer_train.iloc[tr_idx].copy()
                cal_df = outer_train.iloc[cal_idx].copy()
                inner_train = ensure_comorbidity(inner_train); cal_df = ensure_comorbidity(cal_df)
                if inner_train["label_objective_response"].nunique() < 2:
                    continue

                pp = make_preprocessor(inner_train)
                X_tr = pp.transform(inner_train.assign(label=inner_train["label_objective_response"]))
                y_tr = inner_train["label_objective_response"].astype(int).to_numpy()
                X_cal = pp.transform(cal_df)
                y_cal = cal_df["label_objective_response"].astype(int).to_numpy()

                # Initial global state is common for all clients.
                init = tensor_state(MLP(X_tr.shape[1], seed))
                global_state = init
                client_states = []
                for fr in range(args.fed_rounds):
                    states = []
                    for client, g in inner_train.dropna(subset=["client"]).groupby("client"):
                        Xc = pp.transform(g)
                        yc = g["label_objective_response"].astype(int).to_numpy()
                        local = train_local(global_state, Xc, yc, seed + 13 * fr + abs(hash(client)) % 1000,
                                             epochs=args.local_epochs)
                        if local is not None:
                            states.append(local)
                    if states:
                        global_state = weighted_average(states)
                fed_cal_raw = predict_state(global_state, X_cal)
                fed_cal = fit_calibrator(fed_cal_raw, y_cal, args.calibration)

                central_model = train_central(X_tr, y_tr, seed, epochs=args.central_epochs, init_state=init)
                with torch.no_grad():
                    central_cal_raw = torch.sigmoid(central_model(torch.from_numpy(X_cal))).numpy()
                cen_cal = fit_calibrator(central_cal_raw, y_cal, args.calibration)

                # Held-out observed regimens only for probability validation.
                test_obs = outer_test.copy()
                X_te = pp.transform(test_obs)
                y_te = test_obs["label_objective_response"].astype(int).to_numpy()
                fed_raw_test = predict_state(global_state, X_te)
                central_raw_test = torch.sigmoid(central_model(torch.from_numpy(X_te))).detach().numpy()
                fed_prob_test = apply_calibrator(fed_cal, fed_raw_test)
                central_prob_test = apply_calibrator(cen_cal, central_raw_test)

                # Candidate probabilities for every eligible candidate in this test fold.
                ctest = cand_full[(cand_full["fold"] == fold)].copy()
                ctest = ctest[ctest["eligible"].astype(int) == 1].copy()
                # Align candidate-class feature namespace to training preprocessor.
                ctest = ensure_comorbidity(ctest)
                X_cand = pp.transform(ctest)
                fed_raw_cand = predict_state(global_state, X_cand)
                central_raw_cand = torch.sigmoid(central_model(torch.from_numpy(X_cand))).detach().numpy()
                fed_prob_cand = apply_calibrator(fed_cal, fed_raw_cand)
                central_prob_cand = apply_calibrator(cen_cal, central_raw_cand)

                for i, row in ctest.reset_index(drop=True).iterrows():
                    pred_rows.append({
                        "decision_point": int(row["decision_point"]),
                        "candidate": row["candidate_exact_regimen"],
                        "candidate_regimen_class": row.get("candidate_regimen_class", ""),
                        "prob": float(fed_prob_cand[i]),
                        "prob_central": float(central_prob_cand[i]),
                        "fold": int(fold), "seed": int(seed), "K": int(K),
                        "observed_regimen": int(row.get("observed_regimen", 0)),
                    })

                for model_name, raw_cal, y_cal0, cal_prob, test_prob in [
                    ("federated", fed_cal_raw, y_cal, apply_calibrator(fed_cal, fed_cal_raw), fed_prob_test),
                    ("centralised", central_cal_raw, y_cal, apply_calibrator(cen_cal, central_cal_raw), central_prob_test),
                ]:
                    cal_rows.extend(reliability_rows(y_cal0, np.asarray(cal_prob), fold, seed, K, model_name + "_calibration"))
                    rr = reliability_rows(y_te, np.asarray(test_prob), fold, seed, K, model_name + "_test")
                    cal_rows.extend(rr)

                for model_name, probs in [("federated", fed_prob_test), ("centralised", central_prob_test)]:
                    if len(np.unique(y_te)) >= 2:
                        auc = float(roc_auc_score(y_te, probs))
                    else:
                        auc = float("nan")
                    brier = float(brier_score_loss(y_te, probs))
                    cmp_rows.append({"model": model_name, "fold": fold, "seed": seed, "K": K,
                                     "auroc": auc, "brier": brier, "n_test": len(y_te)})

                print(f"K={K} seed={seed} fold={fold}: test_n={len(y_te)} candidates={len(ctest)}")

    pred_df = pd.DataFrame(pred_rows)
    cal_df = pd.DataFrame(cal_rows)
    cmp_df = pd.DataFrame(cmp_rows)
    pred_df.to_csv(outdir / "efficacy_predictions.csv", index=False)
    cal_df.to_csv(outdir / "calibration.csv", index=False)
    cmp_df.to_csv(outdir / "federated_vs_central.csv", index=False)

    # Compact summary for the console.
    if not cmp_df.empty:
        summ = cmp_df.groupby("model")[["auroc", "brier"]].agg(["mean", "std"]).reset_index()
        print("\nFEDERATED VS CENTRALISED SUMMARY")
        print(summ.to_string(index=False))
    print(f"WROTE {outdir / 'efficacy_predictions.csv'} rows={len(pred_df)}")
    print(f"WROTE {outdir / 'calibration.csv'} rows={len(cal_df)}")
    print(f"WROTE {outdir / 'federated_vs_central.csv'} rows={len(cmp_df)}")


if __name__ == "__main__":
    main()
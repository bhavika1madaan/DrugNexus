#!/usr/bin/env python3
"""FedNS-DDI recommendation layer -- v5 (stronger Stage-2 models + Stage-3 sweep).

Everything that defines the evaluation is imported UNCHANGED from v4/v3:
  * label filter, StratifiedGroupKFold(5, shuffle, random_state=seed) on patient_id,
  * collapse_rare_train, train-only preprocessing (v4.fit_preprocessor, with the
    v4 patient x regimen-class interaction features),
  * patient-disjoint K=5 clients (v3.make_client_map),
  * candidate library (>= 5 training uses), hard eligibility, candidate rows,
  * v4.evaluate (top-k recall vs random reference on the SAME candidate sets,
    patient-cluster bootstrap, OOF AUROC on given regimens, rank-1 diversity),
  * v4.rerank (Stage-3 Adamic-Adar safety re-ranking).

Only the Stage-2 efficacy model changes (--models):
  fedlr      v4 baseline: FedAvg L2 logistic regression, L2 by inner CV.
  fedxgb_bag federated XGBoost, bagging: every hospital fits its own booster on
             local rows only; the global model averages the hospitals' MARGINS
             weighted by client size. Exact TreeSHAP of the global model is the
             same weighted average of each booster's TreeSHAP (linearity).
  fedxgb_cyc federated XGBoost, cyclic: the booster visits hospitals in turn and
             adds a few trees on each hospital's local rows per visit.
  fedmlp     2-layer MLP (PyTorch, GPU if available) trained with FedAvg.
Hyper-parameters of XGB/MLP are chosen by INNER patient-grouped 3-fold CV on the
training fold only (same protocol as v4's L2 search).

Stage 3: --ddi-targets sweeps the held-out precision target used to set the
Adamic-Adar threshold (v4 used 0.90 -> threshold 4.94).
"""
from __future__ import annotations

import argparse, os, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

import mA_08_recommendation_v3 as v3
import mA_08_recommendation_v4 as v4

PRIMARY = v4.PRIMARY
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
V4CFG = dict(min_support=5, interactions=True, rounds=60, local_epochs=5, lr=0.1, l2="auto")

XGB_GRID = [dict(max_depth=2, eta=0.05, n_rounds=300), dict(max_depth=3, eta=0.05, n_rounds=200),
            dict(max_depth=4, eta=0.03, n_rounds=200)]
MLP_GRID = [dict(hidden=64, wd=1e-3, dropout=0.3), dict(hidden=128, wd=1e-2, dropout=0.5)]
# wider search (separate model name so the original fedxgb_bag rows stay as run)
XGB_GRID_WIDE = XGB_GRID + [dict(max_depth=3, eta=0.03, n_rounds=400), dict(max_depth=5, eta=0.02, n_rounds=300),
                            dict(max_depth=6, eta=0.02, n_rounds=300), dict(max_depth=4, eta=0.05, n_rounds=300)]


# ---------------------------------------------------------------- XGBoost
def _xgb_params(p, spw, seed):
    return dict(objective="binary:logistic", eval_metric="auc", max_depth=p["max_depth"], eta=p["eta"],
                subsample=0.8, colsample_bytree=0.8, min_child_weight=2, reg_lambda=1.0,
                scale_pos_weight=spw, seed=seed, tree_method="hist",
                device="cuda" if torch.cuda.is_available() else "cpu", verbosity=0)


def fit_fedxgb(X, y, clients, seed, p, mode):
    import xgboost as xgb
    y = np.asarray(y, float); spw = max(1.0, (y == 0).sum()) / max(1.0, (y == 1).sum())
    cl = sorted(pd.unique(clients).tolist()); idx = {c: np.where(clients == c)[0] for c in cl}
    params = _xgb_params(p, spw, seed)
    if mode == "bag":
        boosters, wts = [], []
        for c in cl:
            if len(np.unique(y[idx[c]])) < 2: continue
            boosters.append(xgb.train(params, xgb.DMatrix(X[idx[c]], label=y[idx[c]]), num_boost_round=p["n_rounds"]))
            wts.append(len(idx[c]))
        w = np.array(wts, float); return dict(kind="bag", boosters=boosters, w=w / w.sum())
    # cyclic: n_rounds trees in total, spread over 10 passes across hospitals
    passes = 10; per = max(1, p["n_rounds"] // (passes * len(cl))); bst = None
    for _ in range(passes):
        for c in cl:
            bst = xgb.train(params, xgb.DMatrix(X[idx[c]], label=y[idx[c]]), num_boost_round=per, xgb_model=bst)
    return dict(kind="cyc", boosters=[bst], w=np.array([1.0]))


def xgb_margin(m, X):
    import xgboost as xgb
    d = xgb.DMatrix(X)
    return sum(wi * b.predict(d, output_margin=True) for wi, b in zip(m["w"], m["boosters"]))


def xgb_shap(m, X):
    """Exact TreeSHAP (log-odds) of the aggregated model; last column = bias."""
    import xgboost as xgb
    d = xgb.DMatrix(X)
    return sum(wi * b.predict(d, pred_contribs=True) for wi, b in zip(m["w"], m["boosters"]))


# ---------------------------------------------------------------- MLP
class MLP(nn.Module):
    def __init__(self, d, h, p):
        super().__init__(); self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(p), nn.Linear(h // 2, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def fit_fedmlp(X, y, clients, seed, p, rounds=60, local_epochs=5, lr=1e-3, batch=128):
    v3.seed_all(seed); torch.manual_seed(seed)
    X = torch.tensor(np.asarray(X, np.float32), device=DEV); y = torch.tensor(np.asarray(y, np.float32), device=DEV)
    posw = torch.tensor(float((y == 0).sum().clamp_min(1) / (y == 1).sum().clamp_min(1)), device=DEV)
    cl = sorted(pd.unique(clients).tolist()); idx = [torch.tensor(np.where(clients == c)[0], device=DEV) for c in cl]
    n = np.array([len(i) for i in idx], float); wts = n / n.sum()
    g = MLP(X.shape[1], p["hidden"], p["dropout"]).to(DEV); gen = torch.Generator().manual_seed(seed)
    for _ in range(rounds):
        states = []
        for ci in idx:
            m = MLP(X.shape[1], p["hidden"], p["dropout"]).to(DEV); m.load_state_dict(g.state_dict()); m.train()
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=p["wd"])
            for _e in range(local_epochs):
                perm = ci[torch.randperm(len(ci), generator=gen).to(DEV)]
                for s in range(0, len(perm), batch):
                    b = perm[s:s + batch]
                    loss = F.binary_cross_entropy_with_logits(m(X[b]), y[b], pos_weight=posw)
                    opt.zero_grad(); loss.backward(); opt.step()
            states.append(m.state_dict())
        g.load_state_dict({k: sum(float(w) * st[k] for w, st in zip(wts, states)) for k in states[0]})
    g.eval(); return g


def mlp_margin(m, X):
    with torch.no_grad():
        return m(torch.tensor(np.asarray(X, np.float32), device=DEV)).cpu().numpy()


# ---------------------------------------------------------------- generic fit / predict
def fit_model(kind, X, y, clients, seed, hp):
    if kind == "fedens":     # probability average of federated XGB (bagging, wide grid) and federated MLP
        return dict(xgb=fit_fedxgb(X, y, clients, seed, hp[0], "bag"), mlp=fit_fedmlp(X, y, clients, seed, hp[1]))
    if kind == "fedxgb_bag_wide": return fit_fedxgb(X, y, clients, seed, hp, "bag")
    if kind == "fedlr": return dict(w=None) | {"lr": v4.federated_fit(X, y, clients, seed, V4CFG["rounds"], V4CFG["local_epochs"], V4CFG["lr"], hp)}
    if kind == "fedxgb_bag": return fit_fedxgb(X, y, clients, seed, hp, "bag")
    if kind == "fedxgb_cyc": return fit_fedxgb(X, y, clients, seed, hp, "cyc")
    if kind == "fedmlp": return fit_fedmlp(X, y, clients, seed, hp)
    raise ValueError(kind)


def margin(kind, m, X):
    if kind == "fedlr": w, b = m["lr"]; return X @ w + b
    if kind.startswith("fedxgb"): return xgb_margin(m, X)
    if kind == "fedens":
        p = 0.5 / (1 + np.exp(-xgb_margin(m["xgb"], X))) + 0.5 / (1 + np.exp(-mlp_margin(m["mlp"], X)))
        p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
    return mlp_margin(m, X)


def grid(kind):
    return {"fedlr": v4.L2_GRID, "fedxgb_bag": XGB_GRID, "fedxgb_cyc": XGB_GRID, "fedmlp": MLP_GRID,
            "fedxgb_bag_wide": XGB_GRID_WIDE}[kind]


def choose_hp(kind, train2, clients, seed):
    """Inner patient-grouped 3-fold CV on the TRAINING fold only (as v4.choose_l2)."""
    if kind == "fedens":     # each component chosen by its own inner CV
        return (choose_hp("fedxgb_bag_wide", train2, clients, seed), choose_hp("fedmlp", train2, clients, seed))
    y = train2[PRIMARY].astype(int).to_numpy(); groups = train2["patient_id"].astype(str).to_numpy()
    inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 1000)
    G = grid(kind); sc = {i: [] for i in range(len(G))}
    for itr, iva in inner.split(train2, y, groups):
        a, b_ = train2.iloc[itr], train2.iloc[iva]
        pre, cols = v4.fit_preprocessor(a, True)
        Xa = v4._dense(pre.transform(a[cols])).astype(np.float32); Xb = v4._dense(pre.transform(b_[cols])).astype(np.float32)
        for i, hp in enumerate(G):
            m = fit_model(kind, Xa, y[itr], clients[itr], seed, hp)
            if len(np.unique(y[iva])) == 2: sc[i].append(roc_auc_score(y[iva], margin(kind, m, Xb)))
    if kind == "fedlr":   # identical tie-break to v4.choose_l2
        return max(G, key=lambda l2: (np.mean(sc[G.index(l2)]) if sc[G.index(l2)] else -1, l2))
    return G[max(range(len(G)), key=lambda i: np.mean(sc[i]) if sc[i] else -1)]


# ---------------------------------------------------------------- deployment model
DEPLOY_KIND = "fedxgb_bag_wide"


def fit_full(df, root, kind=DEPLOY_KIND, seed=17):
    """DEPLOYMENT model for app.py: the rank_fold recipe applied to ALL labelled decision
    points (no held-out fold). Hyper-parameters are chosen by the same inner patient-grouped
    CV. Its performance is estimated by the cross-fitted runs (mA_08_v5b_out), never by itself."""
    y = df[PRIMARY].fillna(-1).astype(int)
    train = df.loc[y.isin([0, 1])].copy().reset_index(drop=True)
    train2, _, keep = v3.collapse_rare_train(train, train.iloc[:0], min_count=5)
    train2 = v4.add_interaction_features(train2, True)
    pre, cols = v4.fit_preprocessor(train2, True)
    cmap = v3.make_client_map(root, v3.CLIENT_K_GLOBAL)
    clients = train2["patient_id"].astype(str).map(cmap)
    if clients.isna().any():
        raise ValueError(f"{int(clients.isna().sum())} rows have no client assignment")
    clients = clients.to_numpy()
    hp = choose_hp(kind, train2, clients, seed)
    Xtr = v4._dense(pre.transform(train2[cols])).astype(np.float32)
    model = fit_model(kind, Xtr, train2[PRIMARY].to_numpy(), clients, seed, hp)
    support = train["candidate_exact_regimen"].value_counts()
    catalog = {k: r for k, r in v3.build_regimen_catalog(train).items() if support.get(k, 0) >= 5}
    return dict(kind=kind, model=model, hp=hp, keep=keep, pre=pre, feature_cols=cols, Xtr=Xtr,
                catalog=catalog, support=support, n_train=len(train2))


# ---------------------------------------------------------------- one fold
def rank_fold(df, seed, fold, root, n_folds, kind, shap_rows):
    y = df[PRIMARY].fillna(-1).astype(int); d = df.loc[y.isin([0, 1])].copy().reset_index(drop=True); y = d[PRIMARY].astype(int)
    tr_idx, te_idx = list(StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(d, y, d["patient_id"].astype(str)))[fold]
    train = d.iloc[tr_idx].copy(); test = d.iloc[te_idx].copy()
    train2, _, keep = v3.collapse_rare_train(train, test, min_count=5)
    train2 = v4.add_interaction_features(train2, True)
    pre, cols = v4.fit_preprocessor(train2, True)
    cmap = v3.make_client_map(root, v3.CLIENT_K_GLOBAL)
    clients = train2["patient_id"].astype(str).map(cmap).to_numpy()
    hp = choose_hp(kind, train2, clients, seed + fold)
    Xtr = v4._dense(pre.transform(train2[cols])).astype(np.float32)
    model = fit_model(kind, Xtr, train2[PRIMARY].to_numpy(), clients, seed + fold, hp)
    support = train["candidate_exact_regimen"].value_counts()
    catalog = {k: r for k, r in v3.build_regimen_catalog(train).items() if support.get(k, 0) >= 5}
    m = dict(test=test, keep=keep, catalog=catalog)
    cand, decisions = v4.build_candidates(m, seed, fold, V4CFG)
    if cand.empty: return pd.DataFrame(), decisions, hp
    Xc = v4._dense(pre.transform(cand[cols])).astype(np.float32)
    prob = 1.0 / (1.0 + np.exp(-margin(kind, model, Xc)))
    if kind.startswith("fedxgb") and shap_rows is not None:          # exact TreeSHAP + additivity check
        S = xgb_shap(model, Xc); err = float(np.abs(S.sum(1) - margin(kind, model, Xc)).max())
        names = pre.get_feature_names_out()
        base = [n.split("__", 1)[1] if "__" in n else n for n in names]
        cols_l = sorted(cols, key=len, reverse=True)
        orig = [next((c for c in cols_l if b == c or b.startswith(c + "_")), b) for b in base]
        imp = pd.Series(np.abs(S[:, :-1]).mean(0), index=orig).groupby(level=0).sum()
        for f, v in imp.items(): shap_rows.append(dict(model=kind, seed=seed, fold=fold, feature=f, mean_abs_shap=float(v), additivity_max_err=err))
    out = pd.DataFrame({
        "seed": seed, "fold": fold, "patient_id": cand["_patient_id"], "decision_line": cand["_decision_line"],
        "candidate_regimen": cand["_candidate_regimen"], "given_regimen": cand["_given_regimen"], "label": cand["_label"],
        "disease_control_label": cand["_disease_control_label"], "efficacy_prob": prob, "eligible": 1,
        "is_given": (cand["_candidate_regimen"] == cand["_given_regimen"]).astype(int), "observed_eligible": 1,
        "egfr_status": cand["_egfr_status"], "prior_egfr_tki_progressed": cand["_prior_egfr_tki_progressed"], "hp": str(hp)})
    return out, decisions, hp


def run_model(df, root, seeds, folds, kind, shap_rows):
    rk, dec = [], []
    for s in seeds:
        for f in range(folds):
            t = time.time(); r, dd, hp = rank_fold(df, s, f, root, folds, kind, shap_rows)
            rk.append(r); dec.extend(dd); print(f"  {kind} seed={s} fold={f} hp={hp} rows={len(r)} ({time.time()-t:.1f}s)", flush=True)
    rankings = pd.concat(rk, ignore_index=True)
    rankings["stage2_rank"] = rankings.groupby(["seed", "fold", "patient_id", "decision_line"])["efficacy_prob"].rank(method="first", ascending=False).astype(int)
    return rankings, pd.DataFrame(dec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--models", default="fedlr,fedxgb_bag,fedxgb_cyc,fedmlp")
    ap.add_argument("--seeds", default="17,29,41"); ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--safety-weight", type=float, default=0.15); ap.add_argument("--bootstrap-reps", type=int, default=500)
    ap.add_argument("--ddi-targets", default="0.90,0.85,0.80"); ap.add_argument("--ddi-min-flagged", type=int, default=20)
    a = ap.parse_args()
    root = os.path.abspath(a.root); outdir = os.path.abspath(a.outdir or os.path.join(root, "mA_08_v5_out")); os.makedirs(outdir, exist_ok=True)
    v3.CLIENT_K_GLOBAL = 5; v4.CFG.update(V4CFG)
    seeds = [int(s) for s in a.seeds.split(",")]; targets = [float(t) for t in a.ddi_targets.split(",")]
    df = pd.read_csv(os.path.join(root, "decision_points_nsclc.csv"))
    df[PRIMARY] = pd.to_numeric(df[PRIMARY], errors="coerce"); df[v4.SECONDARY] = pd.to_numeric(df[v4.SECONDARY], errors="coerce")
    print(f"device={DEV} models={a.models} seeds={seeds} targets={targets}", flush=True)
    allm, s3rows, shap_rows = [], [], []
    for kind in a.models.split(","):
        t0 = time.time(); rankings, dec = run_model(df, root, seeds, a.folds, kind, shap_rows)
        m2 = v4.evaluate(rankings, dec, "stage2_rank", a.bootstrap_reps); m2.insert(0, "stage", "stage2"); m2.insert(0, "model", kind); m2.insert(2, "ddi_target", np.nan); allm.append(m2)
        for tgt in targets:
            rr, info = v4.rerank(rankings, df, root, a.safety_weight, tgt, a.ddi_min_flagged)
            m3 = v4.evaluate(rr, dec, "stage3_rank", a.bootstrap_reps); m3.insert(0, "stage", "stage3"); m3.insert(0, "model", kind); m3.insert(2, "ddi_target", tgt); allm.append(m3)
            s3rows.append(dict(model=kind, **{f"ddi_{k}": v for k, v in info.items()}))
            if abs(tgt - 0.90) < 1e-9: rr.to_csv(os.path.join(outdir, f"rankings_{kind}.csv"), index=False)
        dec.to_csv(os.path.join(outdir, "candidate_coverage.csv"), index=False)
        print(f"== {kind} done in {time.time()-t0:.1f}s", flush=True)
        pd.concat(allm, ignore_index=True).to_csv(os.path.join(outdir, "recommendation_metrics_v5.csv"), index=False)
    met = pd.concat(allm, ignore_index=True)
    pd.DataFrame(s3rows).drop_duplicates().to_csv(os.path.join(outdir, "stage3_threshold_sweep.csv"), index=False)
    if shap_rows: pd.DataFrame(shap_rows).to_csv(os.path.join(outdir, "treeshap_importance_by_fold.csv"), index=False)
    key = met[met.group.eq("all") & met.metric.isin(["auroc_given_regimens_oof", "top1_recall", "top3_recall", "top5_recall", "distinct_rank1_regimens"])]
    pd.set_option("display.width", 220)
    print(key.pivot_table(index=["model", "stage", "ddi_target"], columns="metric", values="value", dropna=False).round(4).to_string())
    print(pd.DataFrame(s3rows).drop_duplicates().round(4).to_string())
    print("OUTPUTS:", outdir)


if __name__ == "__main__":
    main()

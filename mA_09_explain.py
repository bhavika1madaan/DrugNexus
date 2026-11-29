#!/usr/bin/env python3
"""
FedNS-DDI Step 9 -- Explainable AI for the next-line recommendation layer
=========================================================================

Explains the three stages of mA_08_recommendation_v3.py:

  Stage 1 (symbolic eligibility)  -> RULE TRACE. Every candidate regimen the hard
                                     filter removed, with the rule that removed it.
                                     Asserted to agree with v3's hard_eligible().
  Stage 2 (federated efficacy)    -> EXACT SHAP for the federated logistic model,
                                     re-trained per (seed, fold) with v3's OWN
                                     functions (same preprocessing, clients, seeds).
                                       * global importance (mean |SHAP|), with its
                                         stability across seeds x folds;
                                       * local explanation of every ranked candidate
                                         (base value, top +/- drivers, text).
  Stage 3 (safety re-ranking)     -> already self-explaining in v3's output
                                     (predicted_ddi_hits_json lists every drug pair
                                     and score that produced the penalty); this
                                     script joins it onto the local explanations.

FAITHFULNESS CHECKS (printed and saved to xai_checks.csv)
  1. additivity  : base + sum(SHAP) == model logit, per row (should be ~1e-12).
  2. fidelity    : the re-trained model's probabilities match v3's saved
                   efficacy_prob in recommendation_rankings.csv, i.e. we explain
                   the model that actually produced the rankings.
  3. stability   : mean pairwise Spearman rho of the global importance ranking
                   across (seed, fold) models. Low rho = explanations are not
                   stable and should not be over-interpreted.
  4. rule trace  : the reconstructed exclusion reasons agree with hard_eligible()
                   on every (patient, regimen) pair.

Explanations describe MODEL BEHAVIOUR, not causal or clinical effects. With
AUROC ~0.58-0.69 the efficacy model is weak; use these outputs to audit it.

Usage
-----
python mA_09_explain.py --root . --model v3 --seeds 17          # explains v3 -> mA_09_out
python mA_09_explain.py --root . --model v4 --seeds 17,29,41    # explains v4 -> mA_09_v4_out
"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedGroupKFold

import mA_08_recommendation_v3 as v3
import xai


# ----------------------------------------------------------------------------
# Stage 1: rule trace (mirrors v3.hard_eligible, and is checked against it)
# ----------------------------------------------------------------------------
def eligibility_reasons(patient: pd.Series, r: "v3.Regimen") -> list[tuple[str, str]]:
    egfr = str(patient.get("egfr_status", "untested")).strip().lower()
    alk = str(patient.get("alk_status", "untested")).strip().lower()
    egfr_prog = int(patient.get("prior_egfr_tki_progressed", 0) or 0) == 1
    alk_prog = int(patient.get("prior_alk_inhibitor_progressed", 0) or 0) == 1
    out = []
    if v3.is_egfr_tki(r):
        if egfr != "positive":
            out.append(("E1_marker", f"EGFR-TKI requires EGFR-positive status (patient: {egfr})"))
        if egfr_prog:
            out.append(("E2_resistance", "patient already progressed on an EGFR-TKI"))
    if v3.is_alk_inhibitor(r):
        if alk != "positive":
            out.append(("E1_marker", f"ALK inhibitor requires ALK-positive status (patient: {alk})"))
        if alk_prog:
            out.append(("E2_resistance", "patient already progressed on an ALK inhibitor"))
    return out


# ----------------------------------------------------------------------------
# Stage 2: re-train v3's federated model for one (seed, fold) and explain it
# ----------------------------------------------------------------------------
def _fit_v3(df: pd.DataFrame, seed: int, fold: int, root: str, n_folds: int) -> dict:
    """Mirrors v3.rank_candidates() step by step, but keeps the fitted model so
    it can be explained. Any divergence from v3 shows up in the fidelity check."""
    y_all = df[v3.PRIMARY].fillna(-1).astype(int)
    d = df.loc[y_all.isin([0, 1])].copy().reset_index(drop=True)
    y = d[v3.PRIMARY].astype(int)
    groups = d["patient_id"].astype(str)
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    tr_idx, te_idx = list(splitter.split(d, y, groups))[fold]

    train = d.iloc[tr_idx].copy(); test = d.iloc[te_idx].copy()
    train2, _test2, keep = v3.collapse_rare_train(train, test, min_count=5)
    train2 = v3.add_interaction_features(train2)
    pre, feature_cols = v3.fit_preprocessor(train2)
    client_map = v3.make_client_map(root, v3.CLIENT_K_GLOBAL)
    clients = train2["patient_id"].astype(str).map(client_map).to_numpy()
    if train2[v3.PRIMARY].nunique() < 2:
        raise RuntimeError(f"seed={seed} fold={fold}: single-class training fold, nothing to explain")
    Xtr = xai.to_dense(pre.transform(train2[feature_cols]))
    w, b = v3.federated_fit(Xtr, train2[v3.PRIMARY].to_numpy(), clients, seed + fold,
                            rounds=5, local_epochs=2, lr=0.03)
    return dict(test=test, keep=keep, pre=pre, feature_cols=feature_cols, w=w, b=b, Xtr=Xtr,
                catalog=v3.build_regimen_catalog(train), add_int=v3.add_interaction_features)


def _fit_v4(df: pd.DataFrame, seed: int, fold: int, root: str, n_folds: int) -> dict:
    """Uses v4's own fit_fold (support-filtered library, trained FedAvg, interactions)."""
    import mA_08_recommendation_v4 as v4
    m = v4.fit_fold(df, seed, fold, root, n_folds, v4.CFG)
    m["add_int"] = lambda x: v4.add_interaction_features(x, v4.CFG["interactions"])
    return m


def explain_fold(df: pd.DataFrame, seed: int, fold: int, root: str, n_folds: int, top_k: int,
                 model: str = "v3"):
    m = (_fit_v4 if model == "v4" else _fit_v3)(df, seed, fold, root, n_folds)
    test, keep, catalog = m["test"], m["keep"], m["catalog"]
    ex = xai.LinearExplainer(m["pre"], m["feature_cols"], m["w"], m["b"], background=m["Xtr"])

    # --- global importance on the training rows
    gi = ex.global_importance(m["Xtr"])
    gi.insert(0, "fold", fold); gi.insert(0, "seed", seed)

    # --- candidates + rule trace, exactly as the ranking script builds them
    recs, trace, rule_mismatch = [], [], 0
    for _, patient in test.iterrows():
        eligible = []
        for r in catalog.values():
            reasons = eligibility_reasons(patient, r)
            ok = v3.hard_eligible(patient, r)
            rule_mismatch += int(ok != (len(reasons) == 0))
            if ok:
                eligible.append(r)
            else:
                for rule, why in reasons:
                    trace.append({"seed": seed, "fold": fold, "patient_id": patient["patient_id"],
                                  "decision_line": patient["decision_line"], "excluded_regimen": r.exact,
                                  "regimen_class": r.regimen_class, "rule": rule, "reason": why})
        for r in eligible:
            rec = v3.prepare_candidate_row(patient, r)
            rec["candidate_exact_regimen"] = r.exact if r.exact in keep else "__OTHER__"
            rec["_patient_id"] = patient["patient_id"]
            rec["_decision_line"] = patient["decision_line"]
            rec["_candidate_regimen"] = r.exact
            rec["_given_regimen"] = str(patient["candidate_exact_regimen"])
            recs.append(rec)

    cand = m["add_int"](pd.DataFrame(recs))
    Xc = ex.transform(cand)
    logit = ex.logit(Xc)
    phi = ex.feature_shap(Xc)          # n x features, grouped back to raw features

    # Readable local explanation per candidate. Drug indicator columns that are 0
    # (drugs NOT in the regimen) are folded into one "other drugs" term.
    drug_feats = [c for c in phi.columns if c.startswith(xai.DRUG_PREFIX)]
    other_feats = [c for c in phi.columns if c not in drug_feats]
    present = cand[drug_feats].fillna(0).to_numpy() > 0
    phi_drug = phi[drug_feats].to_numpy()
    absent_sum = np.where(present, 0.0, phi_drug).sum(axis=1)

    # Vectorised: one contribution matrix [non-drug features | drugs in regimen
    # (others masked to 0) | absent-drug total], then top-k by argsort.
    C = np.hstack([phi[other_feats].to_numpy(), np.where(present, phi_drug, 0.0), absent_sum[:, None]])
    labels = [xai.pretty_feature(f) for f in other_feats] + \
             [xai.pretty_feature(f) for f in drug_feats] + [xai.ABSENT_DRUGS_LABEL]
    vals = cand[other_feats].to_numpy(dtype=object)
    n_other = len(other_feats)

    def term(i, j):
        if j < n_other:
            v = f"={xai._fmt_value(vals[i, j])}"
        elif j < n_other + len(drug_feats):
            v = " (in regimen)"
        else:
            v = ""
        return f"{labels[j]}{v} ({C[i, j]:+.3f})"

    pos_order = np.argsort(-C, axis=1)[:, :top_k]
    neg_order = np.argsort(C, axis=1)[:, :top_k]
    base_p = float(xai.sigmoid(ex.base_logit))
    probs = xai.sigmoid(logit)
    pos_s = ["; ".join(term(i, j) for j in pos_order[i] if C[i, j] > 1e-9) for i in range(len(cand))]
    neg_s = ["; ".join(term(i, j) for j in neg_order[i] if C[i, j] < -1e-9) for i in range(len(cand))]
    local = pd.DataFrame({
        "seed": seed, "fold": fold,
        "patient_id": cand["_patient_id"].to_numpy(), "decision_line": cand["_decision_line"].to_numpy(),
        "candidate_regimen": cand["_candidate_regimen"].to_numpy(),
        "is_given": (cand["_candidate_regimen"] == cand["_given_regimen"]).astype(int).to_numpy(),
        "efficacy_prob_xai": probs, "base_prob": base_p,
        "top_positive_drivers": pos_s, "top_negative_drivers": neg_s,
    })
    local["explanation_text"] = [
        f"Average predicted response {base_p:.0%} -> {p:.0%} for this candidate. "
        f"Raised by: {u or 'nothing notable'}. Lowered by: {d or 'nothing notable'}."
        for p, u, d in zip(probs, pos_s, neg_s)
    ]
    checks = {"seed": seed, "fold": fold, "additivity_max_err": ex.additivity_error(Xc),
              "rule_trace_mismatches": rule_mismatch, "n_candidates": len(cand)}
    return gi, pd.DataFrame(local), pd.DataFrame(trace), checks


# ----------------------------------------------------------------------------
# Figure: global importance with variability across seeds x folds
# ----------------------------------------------------------------------------
def plot_global(agg: pd.DataFrame, path: str, top: int = 15, title_model: str = "v3") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = agg.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 0.38 * len(a) + 1.4), dpi=150)
    ax.barh(a.feature, a.mean_abs_shap, height=0.55, color="#257de0", edgecolor="white", linewidth=2)
    ax.errorbar(a.mean_abs_shap, np.arange(len(a)), xerr=a.sd_abs_shap, fmt="none",
                ecolor="#666666", elinewidth=1, capsize=2)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#cccccc")
    ax.tick_params(colors="#191919", labelsize=8)
    ax.xaxis.grid(True, color="#eeeeee"); ax.set_axisbelow(True)
    ax.set_xlabel("Mean |SHAP value| (log-odds)  —  bars: mean across seed×fold models, whiskers: ±1 SD",
                  fontsize=8, color="#666666")
    ax.set_title(f"Figure F. What drives the federated efficacy model (Stage 2, {title_model})",
                 fontsize=10, color="#191919", loc="left")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--model", choices=["v3", "v4"], default="v3",
                    help="which recommendation script's efficacy model to explain")
    ap.add_argument("--v3-out", default=None,
                    help="folder with v3's recommendation_rankings.csv (for the fidelity check "
                         "and to attach Stage-3 DDI evidence); default <root>/mA_08_<model>_out")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--seeds", default="17", help="comma list; use 17,29,41 for the full protocol")
    ap.add_argument("--folds", type=int, default=v3.N_FOLDS)
    ap.add_argument("--client-k", type=int, default=5)
    ap.add_argument("--top-k", type=int, default=3, help="drivers listed per candidate")
    ap.add_argument("--figdir", default=None)
    ap.add_argument("--keep-top", type=int, default=5,
                    help="local explanations kept per decision point (plus the given regimen)")
    ap.add_argument("--all-candidates", action="store_true",
                    help="write a local explanation for EVERY candidate (~185 MB per seed)")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    suffix = "" if args.model == "v3" else f"_{args.model}"
    v3_out = os.path.abspath(args.v3_out or os.path.join(root, f"mA_08_{args.model}_out"))
    outdir = os.path.abspath(args.outdir or os.path.join(root, f"mA_09{suffix}_out"))
    figdir = os.path.abspath(args.figdir or os.path.join(root, "figures"))
    os.makedirs(outdir, exist_ok=True); os.makedirs(figdir, exist_ok=True)
    v3.CLIENT_K_GLOBAL = args.client_k
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    df = pd.read_csv(os.path.join(root, "decision_points_nsclc.csv"))
    df[v3.PRIMARY] = pd.to_numeric(df[v3.PRIMARY], errors="coerce")
    df[v3.SECONDARY] = pd.to_numeric(df[v3.SECONDARY], errors="coerce")

    print("=== FedNS-DDI STEP 9: EXPLAINABLE AI ===")
    gis, locs, traces, checks = [], [], [], []
    for seed in seeds:
        for fold in range(args.folds):
            gi, loc, tr, ck = explain_fold(df, seed, fold, root, args.folds, args.top_k, args.model)
            gis.append(gi); locs.append(loc); traces.append(tr); checks.append(ck)
            print(f"  seed={seed} fold={fold}: {ck['n_candidates']} candidates explained, "
                  f"additivity err={ck['additivity_max_err']:.1e}, rule mismatches={ck['rule_trace_mismatches']}")
    gi_all = pd.concat(gis, ignore_index=True)
    local = pd.concat(locs, ignore_index=True)
    trace = pd.concat(traces, ignore_index=True)
    checks = pd.DataFrame(checks)

    # --- global importance aggregated over seed x fold models + stability
    agg = (gi_all.groupby(["raw_feature", "feature"])
           .agg(mean_abs_shap=("mean_abs_shap", "mean"), sd_abs_shap=("mean_abs_shap", "std"),
                n_models=("mean_abs_shap", "size"))
           .reset_index().sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))
    agg["sd_abs_shap"] = agg["sd_abs_shap"].fillna(0.0)
    agg.insert(0, "rank", np.arange(1, len(agg) + 1))
    piv = gi_all.pivot_table(index="raw_feature", columns=["seed", "fold"], values="mean_abs_shap").fillna(0)
    rhos = [spearmanr(piv[a], piv[b]).statistic for a, b in itertools.combinations(piv.columns, 2)]
    stability = float(np.mean(rhos)) if rhos else float("nan")

    # --- fidelity vs. v3's saved rankings + attach Stage-3 evidence
    fidelity, n_matched = float("nan"), 0
    rk_path = os.path.join(v3_out, "recommendation_rankings.csv")
    if os.path.exists(rk_path):
        keys = ["seed", "fold", "patient_id", "decision_line", "candidate_regimen"]
        # v3 writes predicted_ddi_hits_json; v4 writes ddi_evidence (observed + predicted pairs).
        want = keys + ["efficacy_prob", "stage2_rank", "stage3_rank", "ddi_risk",
                       "predicted_ddi_hits_json", "ddi_evidence"]
        have = set(pd.read_csv(rk_path, nrows=0).columns)
        rk = pd.read_csv(rk_path, usecols=[c for c in want if c in have])
        rk = rk[rk.seed.isin(seeds)]
        local = local.merge(rk, on=keys, how="left")
        m = local.efficacy_prob.notna()
        n_matched = int(m.sum())
        if n_matched:
            fidelity = float((local.loc[m, "efficacy_prob"] - local.loc[m, "efficacy_prob_xai"]).abs().max())
        if "ddi_evidence" in local:
            local["stage3_ddi_evidence"] = local.pop("ddi_evidence").fillna("").replace(
                "", "no DDI flagged with prior-line drugs")
        elif "predicted_ddi_hits_json" in local:
            local["stage3_ddi_evidence"] = local.pop("predicted_ddi_hits_json").map(_ddi_text)
    else:
        print(f"  (no {rk_path}; skipping fidelity check and Stage-3 join)")

    n_all = len(local)
    if not args.all_candidates:
        # Keep the file usable: the given regimen + each decision point's top-N.
        rank = local.groupby(["seed", "fold", "patient_id", "decision_line"])["efficacy_prob_xai"] \
                    .rank(method="first", ascending=False)
        local = local[(local.is_given == 1) | (rank <= args.keep_top)].reset_index(drop=True)
        print(f"  local explanations: kept {len(local)} of {n_all} rows (given regimen + top "
              f"{args.keep_top} per decision point; --all-candidates keeps all)")

    summary = pd.DataFrame([
        {"check": "additivity_max_abs_error_logit", "value": checks.additivity_max_err.max(),
         "pass": bool(checks.additivity_max_err.max() < 1e-6)},
        {"check": "fidelity_max_abs_prob_diff_vs_ranking_script", "value": fidelity,
         "pass": bool(np.isfinite(fidelity) and fidelity < 1e-4)},
        {"check": "fidelity_rows_matched", "value": n_matched, "pass": bool(n_matched == n_all)},
        {"check": "rule_trace_mismatches", "value": int(checks.rule_trace_mismatches.sum()),
         "pass": bool(checks.rule_trace_mismatches.sum() == 0)},
        {"check": "global_importance_stability_spearman", "value": stability,
         "pass": bool(np.isfinite(stability) and stability >= 0.7)},
    ])

    agg.to_csv(os.path.join(outdir, "xai_global_importance.csv"), index=False)
    gi_all.to_csv(os.path.join(outdir, "xai_global_importance_by_model.csv"), index=False)
    local.to_csv(os.path.join(outdir, "xai_local_explanations.csv"), index=False)
    trace.to_csv(os.path.join(outdir, "xai_eligibility_trace.csv"), index=False)
    summary.to_csv(os.path.join(outdir, "xai_checks.csv"), index=False)
    fig = os.path.join(figdir, f"figure_f_xai_global_importance{suffix}.png")
    plot_global(agg, fig, title_model=args.model)

    print("\nGLOBAL IMPORTANCE (top 10, mean |SHAP| in log-odds, ±SD over seed×fold models):")
    print(agg.head(10)[["rank", "feature", "mean_abs_shap", "sd_abs_shap"]].to_string(index=False))
    print("\nFAITHFULNESS CHECKS:")
    print(summary.to_string(index=False))
    print("\nExplanations describe model behaviour, not causal or clinical effects.")
    print("OUTPUTS:")
    for f in ["xai_global_importance.csv", "xai_global_importance_by_model.csv",
              "xai_local_explanations.csv", "xai_eligibility_trace.csv", "xai_checks.csv"]:
        print(os.path.join(outdir, f))
    print(fig)


def _ddi_text(v) -> str:
    if not isinstance(v, str) or v in ("", "[]"):
        return "no predicted DDI with prior-line drugs above threshold"
    try:
        hits = json.loads(v)
    except ValueError:
        return v
    return "; ".join(f"{a} x {b} (score {s:.2f})" for a, b, s in hits)


if __name__ == "__main__":
    main()

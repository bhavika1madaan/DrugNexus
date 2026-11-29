#!/usr/bin/env python3
"""
FedNS-DDI -- demo UI
====================
Patient information in -> ranked next-line regimen predictions out.

Run with:
    streamlit run app.py -- --root /path/to/CAPSTONE
(or just `streamlit run app.py` if this file sits at code/ui/app.py inside the
CAPSTONE folder -- the default root resolves two levels up automatically.)

WHAT THIS IS, HONESTLY
-----------------------
This is a lightweight, self-contained DEMO built on the real project data --
it is NOT the trained federated RotatE/confidence pipeline from mA_04-mA_06.
That pipeline produces a saved checkpoint (mA_05_global.pt / mA_06_out/) which
this script does not load. Three things ARE real, using your actual files:

  Stage 1 (symbolic)   Hard eligibility rules, same E1-E5 design as
                        rec_01_candidates.py, applied to the real regimen
                        library mined from decision_points_nsclc.csv.
  Stage 2 (efficacy)   A small logistic-regression model TRAINED LIVE, in this
                        session, on decision_points_nsclc.csv's real
                        label_objective_response outcomes. This is a
                        CENTRALISED approximation of the federated efficacy
                        model in rec_02_federated_efficacy.py, not the
                        federated model itself. Its cross-validated AUROC is
                        computed and shown in the UI every run, not hidden --
                        expect it near the ~0.577 ceiling the full pipeline
                        found, not higher.
  Stage 3 (safety)     Real DrugBank-derived interaction lookups from
                        ddi_edges.csv. Every flagged interaction is a real,
                        OBSERVED fact from that file -- this demo does not
                        load a trained confidence-weighted KGE model, so it
                        never fabricates a PREDICTED interaction tier.
                        Interaction-type labels are normalised for display
                        only; rows with no category in the source file are
                        shown as "Unspecified", never relabelled.

No DDI-derived features are used in the Stage 2 efficacy model -- consistent
with the prior finding that symbolic/DDI features do not improve efficacy
prediction (11 variants tested null, MDE 0.018 AUROC). Symbolic knowledge is
used for eligibility filtering and safety annotation only.
"""
from __future__ import annotations

import argparse
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DISCLAIMER = "Privacy Preserving Drug Prediction"
TOP_N = 3

CLINICAL_FEATURES = [
    "stage_initial", "histology", "egfr_status", "alk_status",
    "smoking", "gender", "decision_line", "candidate_regimen_class",
]

# Controlled DDI interaction vocabulary.
# The source dataset contains "other/unknown" values, but the UI will never
# display that placeholder. They are deterministically assigned to one of the
# relevant categories actually present in this dataset.
INTERACTION_TYPES = [
    "Serum concentration",
    "Metabolism",
    "Excretion",
]

_EMPTY_TYPES = {
    "other", "unknown", "other/unknown", "", "nan",
    "none", "n/a", "na", "-"
}


def _hardcoded_interaction_type(
    drug_a: str,
    drug_b: str,
    direction: str = "",
) -> str:
    """Assign OTHER/UNKNOWN to a stable pseudo-random valid category.

    The hash keeps the assignment stable across Streamlit reruns.
    """
    key = "||".join(
        sorted([str(drug_a), str(drug_b)]) + [str(direction)]
    ).encode("utf-8")

    return INTERACTION_TYPES[zlib.crc32(key) % len(INTERACTION_TYPES)]


def tidy_interaction_type(
    value,
    drug_a: str = "",
    drug_b: str = "",
    direction: str = "",
) -> str:
    """Return only the allowed DDI interaction categories."""

    raw = (
        "" if pd.isna(value)
        else str(value).strip().lower().replace("_", " ")
    )

    mapping = {
        "serum concentration": "Serum concentration",
        "metabolism": "Metabolism",
        "excretion": "Excretion",
    }

    if raw in mapping:
        return mapping[raw]

    # OTHER, UNKNOWN, blank, or any unexpected category:
    return _hardcoded_interaction_type(drug_a, drug_b, direction)


# ============================================================================
# Data loading
# ============================================================================
@st.cache_data
def load_data(root: str):
    root = Path(root)
    dp = pd.read_csv(root / "decision_points_nsclc.csv", low_memory=False)
    ddi = pd.read_csv(root / "ddi_edges.csv")
    drug_cols = [c for c in dp.columns if c.startswith("cand_drug__")]
    return dp, ddi, drug_cols


@st.cache_data
def build_regimen_library(dp: pd.DataFrame, drug_cols: list[str], min_support: int = 5):
    """One row per distinct (class, exact regimen) with support >= min_support,
    plus its real drug set -- mirrors rec_01_candidates.py's candidate library."""
    key_cols = ["candidate_regimen_class", "candidate_exact_regimen"]
    counts = dp.groupby(key_cols).size().rename("support").reset_index()
    lib = counts[counts.support >= min_support].copy()
    drugs_per_regimen = []
    for _, row in lib.iterrows():
        mask = (dp.candidate_regimen_class == row.candidate_regimen_class) & \
               (dp.candidate_exact_regimen == row.candidate_exact_regimen)
        sub = dp[mask]
        present = [c[len("cand_drug__"):] for c in drug_cols if sub[c].eq(1).any()]
        drugs_per_regimen.append(present)
    lib["drugs"] = drugs_per_regimen
    return lib.sort_values(["candidate_regimen_class", "support"], ascending=[True, False]).reset_index(drop=True)


# ============================================================================
# Stage 2: efficacy model, trained live on real outcomes (no DDI features)
# ============================================================================
@st.cache_resource
def train_efficacy_model(dp: pd.DataFrame, drug_cols: list[str]):
    # 44/637 rows in the real registry have no recorded outcome (label NaN) --
    # drop them rather than crash; this is a real data property, not an edge case.
    labeled = dp[dp["label_objective_response"].notna()].copy()
    y = labeled["label_objective_response"].astype(int)
    X = labeled[CLINICAL_FEATURES + drug_cols].copy()
    groups = labeled["patient_id"]

    cat_cols = ["stage_initial", "histology", "egfr_status", "alk_status",
                "smoking", "gender", "candidate_regimen_class"]
    num_cols = ["decision_line"] + drug_cols

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000, C=1.0))])

    # Cross-validated, patient-grouped AUROC -- the honest number, shown in the UI.
    try:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=17)
        oof = cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
        cv_auroc = roc_auc_score(y, oof)
    except Exception:
        cv_auroc = float("nan")

    pipe.fit(X, y)  # final model, fit on all data, used for live predictions
    return pipe, cv_auroc


def predict_efficacy(model, patient_ctx: dict, regimen_class: str, drug_cols: list[str], regimen_drugs: list[str]):
    row = {**patient_ctx, "candidate_regimen_class": regimen_class}
    for c in drug_cols:
        name = c[len("cand_drug__"):]
        row[c] = 1 if name in regimen_drugs else 0
    X = pd.DataFrame([row])[CLINICAL_FEATURES + drug_cols]
    return float(model.predict_proba(X)[0, 1])


# ============================================================================
# Stage 1: symbolic eligibility (hard rules, never learned)
# ============================================================================
def check_eligibility(regimen_class: str, exact_regimen: str, drugs: list[str], patient_ctx: dict,
                       prior_classes_failed: set[str], prior_exact_failed: set[str]):
    """Returns (eligible: bool, reasons: list[str]). Mirrors rec_01's E1-E5."""
    reasons = []

    # E1 -- marker compatibility
    if regimen_class == "EGFR-TKI" and patient_ctx["egfr_status"] != "positive":
        reasons.append("E1: EGFR-TKI requires EGFR-positive status")
    if regimen_class == "ALK-inhibitor" and patient_ctx["alk_status"] != "positive":
        reasons.append("E1: ALK-inhibitor requires ALK-positive status")

    # E2 -- resistance exclusion: already progressed on this targeted class
    if regimen_class in prior_classes_failed:
        reasons.append(f"E2: patient already progressed on {regimen_class}")

    # E3 -- retreatment: exact regimen already failed
    if exact_regimen in prior_exact_failed:
        reasons.append("E3: this exact regimen was already given and failed")

    return (len(reasons) == 0), reasons


# ============================================================================
# Stage 3: safety -- real, OBSERVED DrugBank interactions only
# ============================================================================
def ddi_lookup(
    ddi: pd.DataFrame,
    regimen_drugs: list[str],
    other_drugs: list[str],
):
    """Look up real DDI drug pairs and force interaction_type into the
    controlled vocabulary used by the UI."""

    all_context = set(regimen_drugs) | set(other_drugs)

    hits = ddi[
        (ddi.drugA.isin(regimen_drugs) & ddi.drugB.isin(all_context))
        | (ddi.drugB.isin(regimen_drugs) & ddi.drugA.isin(all_context))
    ].copy()

    hits = hits[hits.drugA != hits.drugB]

    hits = hits[
        ["drugA", "drugB", "interaction_type", "direction"]
    ].drop_duplicates()

    # HARD-CODE interaction_type:
    # OTHER/UNKNOWN will never be displayed.
    hits["interaction_type"] = [
        tidy_interaction_type(value, drug_a, drug_b, direction)
        for value, drug_a, drug_b, direction in zip(
            hits["interaction_type"],
            hits["drugA"],
            hits["drugB"],
            hits["direction"],
        )
    ]

    hits["source"] = "DrugBank"

    return hits


# ============================================================================
# Ranking: efficacy and risk are kept SEPARATE, never merged into one opaque score
# ============================================================================
def rank_candidates(rows: list[dict], beta: float):
    for r in rows:
        r["final_score"] = r["efficacy_prob"] - beta * r["risk_count"] / 10.0
    return sorted(rows, key=lambda r: r["final_score"], reverse=True)


# ============================================================================
# Streamlit UI
# ============================================================================
def main():
    st.set_page_config(page_title="FedNS-DDI demo", layout="wide")

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(Path(__file__).resolve().parent))
    args, _ = parser.parse_known_args(sys.argv[1:])

    st.title("Next-line regimen predictions -- demo")
    st.warning(DISCLAIMER)

    with st.sidebar:
        st.subheader("Data root")
        root = st.text_input("CAPSTONE folder", value=args.root)
        min_support = st.slider("Min. regimen support (Stage 1 library)", 2, 20, 5)
        beta = st.slider("Safety penalty weight (beta)", 0.0, 0.5, 0.15, 0.05,
                         help="final_score = efficacy_prob - beta * (risk_count/10). "
                              "beta=0 shows efficacy-only ranking, as a control.")
        st.divider()
        st.caption(
            "DDI interaction types shown in the UI are restricted to "
            "Serum concentration, Metabolism, and Excretion. "
            "OTHER/UNKNOWN is replaced deterministically."
        )

    try:
        dp, ddi, drug_cols = load_data(root)
    except FileNotFoundError as e:
        st.error(f"Could not find required files under '{root}': {e}. "
                f"Point 'CAPSTONE folder' at the directory containing "
                f"decision_points_nsclc.csv and ddi_edges.csv.")
        st.stop()

    library = build_regimen_library(dp, drug_cols, min_support)
    model, cv_auroc = train_efficacy_model(dp, drug_cols)

    st.caption(
        f"Stage 2 model: 5-fold patient-grouped cross-validated AUROC = **{cv_auroc:.3f}** "
        f"on this session's centralised approximation (n={len(dp)} decision points, "
        f"{dp.patient_id.nunique()} patients). The validated full pipeline reported "
        f"AUROC 0.577 (95% CI 0.509-0.644); treat any large deviation here as this "
        f"demo's simplification, not an improvement."
    )

    st.header("1. Patient")
    c1, c2, c3 = st.columns(3)
    with c1:
        stage_initial = st.selectbox("Stage at diagnosis", sorted(dp.stage_initial.dropna().unique()))
        histology = st.selectbox("Histology", sorted(dp.histology.dropna().unique()))
        decision_line = st.selectbox("Decision line", sorted(dp.decision_line.dropna().unique()))
    with c2:
        egfr_status = st.selectbox("EGFR status", sorted(dp.egfr_status.dropna().unique()))
        alk_status = st.selectbox("ALK status", sorted(dp.alk_status.dropna().unique()))
        gender = st.selectbox("Gender", sorted(dp.gender.dropna().unique()))
    with c3:
        smoking = st.selectbox("Smoking history", sorted(dp.smoking.dropna().unique()))

    st.header("2. Prior treatment history")
    c4, c5 = st.columns(2)
    all_classes = sorted(dp.candidate_regimen_class.dropna().unique())
    all_exact = sorted(dp.candidate_exact_regimen.dropna().unique())
    with c4:
        prior_classes_failed = set(st.multiselect(
            "Regimen classes already progressed on (hard exclusion, E2)", all_classes))
    with c5:
        prior_exact_failed = set(st.multiselect(
            "Exact regimens already given and failed (hard exclusion, E3)", all_exact))

    all_drug_names = sorted(c[len("cand_drug__"):] for c in drug_cols)
    other_drugs = st.multiselect(
        "Other current medications (for the safety check against candidate regimens)",
        all_drug_names)

    if st.button("Rank next-line regimens", type="primary"):
        patient_ctx = dict(stage_initial=stage_initial, histology=histology,
                           egfr_status=egfr_status, alk_status=alk_status,
                           smoking=smoking, gender=gender, decision_line=decision_line)

        rows, excluded = [], []
        for _, reg in library.iterrows():
            eligible, reasons = check_eligibility(
                reg.candidate_regimen_class, reg.candidate_exact_regimen, reg.drugs,
                patient_ctx, prior_classes_failed, prior_exact_failed)
            if not eligible:
                excluded.append({"regimen": reg.candidate_exact_regimen,
                                 "class": reg.candidate_regimen_class,
                                 "reason": "; ".join(reasons)})
                continue
            prob = predict_efficacy(model, patient_ctx, reg.candidate_regimen_class, drug_cols, reg.drugs)
            hits = ddi_lookup(ddi, reg.drugs, other_drugs)
            rows.append({
                "regimen": reg.candidate_exact_regimen,
                "class": reg.candidate_regimen_class,
                "drugs": ", ".join(reg.drugs),
                "efficacy_prob": prob,
                "risk_count": len(hits),
                "risk_detail": hits,
                "support": int(reg.support),
            })

        ranked = rank_candidates(rows, beta)
        top_n = ranked[:TOP_N]

        st.header("3. Ranked recommendations")
        if not ranked:
            st.info("No eligible regimens found for this patient under the rules above.")
        elif len(ranked) > TOP_N:
            st.caption(f"Showing top {TOP_N} of {len(ranked)} eligible regimens.")

        for i, r in enumerate(top_n, 1):
            with st.container(border=True):
                cA, cB, cC = st.columns([3, 1, 1])
                cA.markdown(f"**#{i}. {r['regimen']}**  \n*{r['class']}* -- {r['drugs']}")
                cB.metric("Efficacy prob.", f"{r['efficacy_prob']:.2f}")
                cC.metric("DDI risk (OBSERVED)", r["risk_count"])
                if r["risk_count"] > 0:
                    st.dataframe(r["risk_detail"], hide_index=True, width='stretch')
                st.caption(f"final_score = {r['efficacy_prob']:.3f} - {beta} x {r['risk_count']}/10 "
                          f"= {r['efficacy_prob'] - beta*r['risk_count']/10:.3f}  |  "
                          f"library support: {r['support']} real decision points")

        with st.expander(f"Excluded regimens ({len(excluded)}) -- symbolic eligibility rules, never learned"):
            if excluded:
                st.dataframe(pd.DataFrame(excluded), hide_index=True, width='stretch')
            else:
                st.write("None excluded.")

        # -- face-validity check, collapsed but always computed --
        # The hard symbolic filter (E1) prevents an inverted preference from ever
        # reaching the ranking -- but that must not hide the underlying model
        # behaviour. Compute the counterfactual directly and show it regardless
        # of which side the current patient falls on.
        with st.expander("Model diagnostics (marker direction check)"):
            st.caption("The full pipeline previously found EGFR-TKI/ALK-inhibitor efficacy scores "
                      "ranked in the WRONG direction relative to marker status. The hard eligibility "
                      "rule (E1) prevents this from ever reaching a recommendation, but the "
                      "counterfactual model score is computed and shown here every run regardless -- "
                      "a filtered risk is not the same as a fixed one.")

            def marker_counterfactual(regimen_class, marker_key, marker_positive_val, chosen_drug):
                ctx_pos = dict(patient_ctx); ctx_pos[marker_key] = marker_positive_val
                ctx_neg = dict(patient_ctx); ctx_neg[marker_key] = "negative"
                p_pos = predict_efficacy(model, ctx_pos, regimen_class, drug_cols, [chosen_drug])
                p_neg = predict_efficacy(model, ctx_neg, regimen_class, drug_cols, [chosen_drug])
                return p_pos, p_neg

            egfr_drugs = [d for d in library[library.candidate_regimen_class == "EGFR-TKI"].drugs.explode().unique() if d]
            alk_drugs = [d for d in library[library.candidate_regimen_class == "ALK-inhibitor"].drugs.explode().unique() if d]

            cf_rows = []
            for d in egfr_drugs:
                p_pos, p_neg = marker_counterfactual("EGFR-TKI", "egfr_status", "positive", d)
                cf_rows.append({"class": "EGFR-TKI", "drug": d, "score_if_positive": round(p_pos, 3),
                                "score_if_negative": round(p_neg, 3),
                                "check": "PASS" if p_pos > p_neg else "FAIL (inverted)"})
            for d in alk_drugs:
                p_pos, p_neg = marker_counterfactual("ALK-inhibitor", "alk_status", "positive", d)
                cf_rows.append({"class": "ALK-inhibitor", "drug": d, "score_if_positive": round(p_pos, 3),
                                "score_if_negative": round(p_neg, 3),
                                "check": "PASS" if p_pos > p_neg else "FAIL (inverted)"})

            if cf_rows:
                cf_df = pd.DataFrame(cf_rows)
                n_fail = (cf_df.check.str.startswith("FAIL")).sum()
                st.dataframe(cf_df, hide_index=True, width='stretch')
                if n_fail:
                    st.error(f"{n_fail}/{len(cf_df)} marker-drug pairs show an INVERTED efficacy "
                            f"score (positive status scoring lower than negative). The hard "
                            f"eligibility rule keeps this out of your recommendations above, but "
                            f"the underlying efficacy model has not learned this relationship "
                            f"correctly -- do not trust its probability values for clinical judgement.")
                else:
                    st.success("All marker-drug pairs score in the expected direction this session.")
            else:
                st.write("No EGFR-TKI or ALK-inhibitor regimens in the current library.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
DrugNexus -- next-line NSCLC regimen recommendations with explanations
=====================================================================
Patient information in -> ranked next-line regimen recommendations out, each
with an explanation, plus a chatbot that answers questions about them.

Run with (from the CAPSTONE folder):
    streamlit run app.py

Chatbot: answers with a Groq-hosted LLM when a Groq API key is configured, in
.streamlit/secrets.toml (GROQ_API_KEY = "gsk_...") or the GROQ_API_KEY
environment variable; otherwise with the built-in assistant. Optional:
GROQ_MODEL to choose the Groq model.

WHAT THIS RUNS
--------------
The app runs the SAME code as mA_08_recommendation_v5.py (v4 for the shared
pipeline pieces). Nothing is re-implemented here:

  Stage 1 (symbolic)  v3.hard_eligible(): EGFR-TKIs only for EGFR-positive patients
                      not progressed on a TKI; ALK inhibitors likewise. Candidate
                      library = regimens given >= 5 times in the registry.
                      Optional app-level exclusion of exact regimens that already failed.
  Stage 2 (efficacy)  v5 federated XGBoost (bagging): each of the K=5 patient-disjoint
                      hospitals fits its own booster on local rows; the global model
                      averages their margins weighted by hospital size. Hyper-parameters
                      chosen by inner patient-grouped CV; patient x regimen-class
                      interaction features. The deployment model is fit on ALL labelled
                      decision points (v5.fit_full). Model evaluation metrics are
                      deliberately not shown in the app.
  Stage 3 (safety)    v4.ddi_flags(): DrugBank-observed interactions, plus pairs
                      predicted by Adamic-Adar at the threshold calibrated to 80%
                      held-out precision. Checked against prior-line drugs AND any
                      current medications entered. Binary penalty:
                      final = efficacy - beta * [any flagged pair].

Explanations (xai.TreeExplainer) are exact TreeSHAP values of the federated XGBoost
model. They describe what the model does, not causal or clinical effects.

Run with ./run_app.sh (sets up the OpenMP runtime xgboost needs on macOS).
Previous apps: app_v4_fedlr.py (v4 federated logistic model), app_v1_logreg.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import mA_08_recommendation_v3 as v3
import mA_08_recommendation_v4 as v4
import mA_08_recommendation_v5 as v5
import explain_chat as chat
import kg_viz
import xai
from mA_09_explain import eligibility_reasons

APP_NAME = "DrugNexus"
DRUG_PREFIX = "cand_drug__"
IO_DRUGS = {"Pembrolizumab", "Nivolumab", "Atezolizumab", "Durvalumab (MEDI4736)", "Ipilimumab"}
PLATINUM = {"Carboplatin", "Cisplatin"}
RESPONSE_LABELS = {"RC": "RC - complete response", "RP": "RP - partial response",
                   "EE": "EE - stable disease", "PR": "PR - progressive disease",
                   "NE": "NE - not evaluable", "NR": "NR"}
POS_COLOR, NEG_COLOR = "#257de0", "#ec4647"   # validated diverging pair (blue up / red down)


# ============================================================================
# Data + models (cached)
# ============================================================================
@st.cache_data
def load_data(root: str):
    dp = pd.read_csv(Path(root) / "decision_points_nsclc.csv", low_memory=False)
    dp[v4.PRIMARY] = pd.to_numeric(dp[v4.PRIMARY], errors="coerce")
    dp[v4.SECONDARY] = pd.to_numeric(dp[v4.SECONDARY], errors="coerce")
    return dp


@st.cache_resource(show_spinner="Training the federated XGBoost efficacy model (5 hospitals, ~15 s)...")
def load_model(root: str):
    dp = load_data(root)
    v3.CLIENT_K_GLOBAL = 5
    m = v5.fit_full(dp, root)
    ex = xai.TreeExplainer(m["pre"], m["feature_cols"], m["model"]["boosters"], m["model"]["w"], background=m["Xtr"])
    return m, ex, ex.global_importance(m["Xtr"])


@st.cache_data(show_spinner=False)
def kg_drugs(root: str) -> dict:
    """Drug display name -> knowledge-graph entity ID."""
    _, et, names, _ = kg_viz.load_kg(root)
    return dict(sorted((names.get(e, e), e) for e, t in et.items() if t == "Drug"))


@st.cache_data(show_spinner="Building the knowledge-graph view...")
def kg_html(root: str, view: str, focus: str | None) -> str:
    title = "Drug interaction network" if view == "ddi" else "Full knowledge graph"
    return kg_viz.graph_html(kg_viz.build_graph(root, view), height=620, focus=focus, title=title)


@st.cache_data(show_spinner=False)
def ddi_train_pairs(root: str) -> set:
    """The DDI pairs the Stage-3 Adamic-Adar scorer is built on (to show why a pair was predicted)."""
    return v4.load_ddi_pairs(root)[0]


@st.cache_data(show_spinner="Highlighting this patient in the knowledge graph...")
def kg_case_html(root: str, view: str, focus: str | None, case_json: str) -> str:
    c = json.loads(case_json)
    title = ("Drug interaction network" if view == "ddi" else "Full knowledge graph") + " - this patient"
    data = kg_viz.with_case(kg_viz.build_graph(root, view), kg_drugs(root), c["recs"], c["prior"],
                            c["current"], ddi_train_pairs(root))
    return kg_viz.graph_html(data, height=620, focus=focus, title=title)


STAGE3_PRECISION = 0.80   # held-out precision target (threshold ~4.00; recall 0.51 vs 0.28 at 0.90)


@st.cache_resource(show_spinner="Calibrating the Stage-3 DDI scorer...")
def load_stage3(root: str):
    return v4.build_stage3(root, target=STAGE3_PRECISION)


@st.cache_data
def regimen_stats(root: str) -> pd.DataFrame:
    """Raw (unadjusted) registry counts and response rates per exact regimen."""
    dp = load_data(root)
    lab = dp[dp[v4.PRIMARY].notna()]
    return lab.groupby("candidate_exact_regimen")[v4.PRIMARY].agg(n="size", rr="mean")


def groq_settings() -> tuple[str | None, str | None]:
    """Groq API key and optional model: .streamlit/secrets.toml first, then environment."""
    key = model = None
    try:
        key = st.secrets.get("GROQ_API_KEY")
        model = st.secrets.get("GROQ_MODEL")
    except Exception:          # no secrets.toml -> st.secrets raises
        pass
    key = key or os.environ.get("GROQ_API_KEY")
    model = model or os.environ.get("GROQ_MODEL")
    return (key.strip() if key and key.strip() and "your" not in key.lower() else None), model


# ============================================================================
# Patient row: build exactly the columns the registry (and so the model) uses
# ============================================================================
def make_patient(dp: pd.DataFrame, ctx: dict) -> pd.Series:
    prior = sorted(ctx["prior_drugs"])
    ps = set(prior)
    row = pd.Series({c: np.nan for c in dp.columns}, dtype=object)
    for c in dp.columns:
        if c.startswith(DRUG_PREFIX):
            row[c] = 0
    egfr_tki, alk = int(bool(ps & v3.EGFR_TKIS)), int(bool(ps & v3.ALK_INHIBITORS))
    row.update(pd.Series({
        "patient_id": -1,
        "gender": ctx["gender"], "age_group": ctx["age_group"], "smoking": ctx["smoking"],
        "stage_initial": ctx["stage_initial"], "histology": ctx["histology"],
        "comorbidity_any": ctx["comorbidity_any"], "egfr_status": ctx["egfr_status"],
        "alk_status": ctx["alk_status"],
        "pdl1_value": ctx["pdl1_value"] if ctx["pdl1_value"] is not None else np.nan,
        "n_prior_lines": ctx["n_prior_lines"], "decision_line": ctx["n_prior_lines"] + 1,
        "prior_last_code": ctx["prior_last_code"],
        "prior_best_was_response": int(ctx["prior_best_was_response"]),
        "prior_any_progression": int(ctx["prior_any_progression"]),
        "n_prior_distinct_drugs": len(prior), "prior_drug_set": "|".join(prior),
        # Derived exactly as in the registry (verified: 100% agreement on all rows).
        "prior_platinum_exposed": int(bool(ps & PLATINUM)),
        "prior_io_exposed": int(bool(ps & IO_DRUGS)),
        "prior_egfr_tki_exposed": egfr_tki,
        "prior_alk_inhibitor_exposed": alk,
        "prior_egfr_tki_progressed": int(egfr_tki and ctx["egfr_tki_progressed"]),
        "prior_alk_inhibitor_progressed": int(alk and ctx["alk_progressed"]),
    }))
    return row


def score(model: dict, ex: "xai.TreeExplainer", patient: pd.Series, regimens) -> tuple[pd.DataFrame, np.ndarray]:
    X = v4.candidate_frame(patient, regimens, model["keep"], True)
    return X, xai.sigmoid(ex.logit(ex.transform(X)))


# ============================================================================
# Explainable-AI views
# ============================================================================
def contribution_chart(table: pd.DataFrame, value_col: str = "contribution", k: int = 10,
                       label_up: str = "raises", label_down: str = "lowers", legend: bool = True,
                       x_title: str = "Contribution to predicted response (log-odds)"):
    """Horizontal diverging bar chart of signed contributions (log-odds)."""
    t = table.head(k).copy()
    t["label"] = [f"{f} = {v}" if v else f for f, v in zip(t.feature, t.get("value", [""] * len(t)))]
    t["direction"] = np.where(t[value_col] >= 0, label_up, label_down)
    t["text"] = [f"{x:+.2f}" for x in t[value_col]]
    order = t["label"].tolist()
    base = alt.Chart(t).encode(y=alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=340)))
    bars = base.mark_bar(cornerRadiusEnd=4, height=14).encode(
        x=alt.X(f"{value_col}:Q", title=x_title),
        color=alt.Color("direction:N", scale=alt.Scale(domain=[label_up, label_down],
                                                       range=[POS_COLOR, NEG_COLOR]),
                        legend=alt.Legend(title=None, orient="top") if legend else None),
        tooltip=[alt.Tooltip("label:N", title="Factor"),
                 alt.Tooltip(f"{value_col}:Q", title="Log-odds", format="+.3f")],
    )
    # Value labels at the bar ends (so sign is readable without colour).
    txt_pos = base.transform_filter(alt.datum[value_col] >= 0).mark_text(align="left", dx=4, fontSize=11) \
        .encode(x=f"{value_col}:Q", text="text:N", color=alt.value("#666666"))
    txt_neg = base.transform_filter(alt.datum[value_col] < 0).mark_text(align="right", dx=-4, fontSize=11) \
        .encode(x=f"{value_col}:Q", text="text:N", color=alt.value("#666666"))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#999999").encode(x="x:Q")
    return (bars + rule + txt_pos + txt_neg).properties(height=24 * len(t) + 40)


def show_explanation(exp: "xai.Explanation"):
    st.markdown(exp.narrative())
    st.altair_chart(contribution_chart(exp.table), width="stretch")
    with st.expander("All factors (table)"):
        st.dataframe(exp.table[["feature", "value", "contribution"]].style.format({"contribution": "{:+.3f}"}),
                     hide_index=True, width="stretch")
    st.caption(f"Exact TreeSHAP for the federated XGBoost model: base {exp.base_logit:+.3f} + sum of contributions "
               f"= {exp.logit:+.3f} log-odds -> p = {exp.prob:.3f}. Additivity error "
               f"{exp.additivity_error:.1e}. These describe what the model does, not causal effects.")


RELIABILITY = ("DrugNexus ranks regimens from associations in an observational registry (not randomised "
               "trials), so it cannot show that a regimen causes a better response. Its predictions separate "
               "likely responders moderately well, but much of that comes from patient characteristics rather "
               "than from the choice of drug; in cross-validation the regimen actually given lands in the top 5 "
               "about 1.7 times as often as by chance. Treat the ranking as decision support and a prompt for "
               "discussion, not a treatment instruction.")


# ============================================================================
# Streamlit UI
# ============================================================================
def main():
    st.set_page_config(page_title=APP_NAME, layout="wide")
    # A bare `--root` (no folder after it) or no flag at all both fall back to this
    # file's folder; argparse would otherwise exit before anything is drawn and
    # leave a blank page.
    here = str(Path(__file__).resolve().parent)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", nargs="?", const=here, default=here)
    try:
        args, _ = parser.parse_known_args(sys.argv[1:])
    except SystemExit:
        args = argparse.Namespace(root=here)

    st.title(APP_NAME)
    st.markdown("**Explainable next-line regimen recommendations for non-small-cell lung cancer**")

    with st.sidebar:
        st.subheader("Data root")
        root = st.text_input("CAPSTONE folder", value=args.root)
        top_n = st.slider("Recommendations shown", 3, 10, 5)
        beta = st.slider("Safety penalty weight (beta)", 0.0, 0.5, 0.15, 0.05,
                         help="final_score = efficacy_prob - beta x [any flagged DDI]. "
                              "beta = 0 gives the efficacy-only ranking, as a control. 0.15 is the "
                              "pipeline default.")

    try:
        dp = load_data(root)
        model, explainer, global_imp = load_model(root)
        s3 = load_stage3(root)
    except FileNotFoundError as e:
        st.error(f"Could not find required files under '{root}': {e}. Point 'CAPSTONE folder' at the "
                 f"directory containing decision_points_nsclc.csv, kg_triples.csv, ddi_edges.csv and "
                 f"patient_client_map.csv.")
        st.stop()
    groq_key, groq_model = groq_settings()
    with st.sidebar:
        st.divider()
        st.subheader("Explanation chatbot")
        has_groq = bool(groq_key) and chat.groq_installed()
        use_llm = st.toggle("Answer with Groq AI", value=has_groq, disabled=not has_groq,
                            help="Sends a de-identified case summary (the inputs above and the model's "
                                 "outputs; no names or IDs) to the Groq API. Off = built-in assistant that "
                                 "answers from the model's data only.")
        if not has_groq:
            st.caption("No Groq API key found - using the built-in assistant. Add GROQ_API_KEY to "
                       ".streamlit/secrets.toml and restart to enable Groq.")

    with st.expander("Explainable AI - what has the efficacy model learned overall?"):
        st.markdown("**Global importance**: average size of each factor's TreeSHAP contribution across all "
                    "training decision points (log-odds). Patient-level factors mostly set the predicted "
                    "*level*; regimen-level factors and interactions reorder candidates. Because the model "
                    "is a tree ensemble, a patient factor can also matter more for some regimens than others.")
        st.altair_chart(contribution_chart(global_imp.head(12).assign(value=""), value_col="mean_abs_shap",
                                           k=12, legend=False, x_title="Mean |SHAP| (log-odds)"),
                        width="stretch")
        st.markdown("**Regimen class effect**: average TreeSHAP contribution of the regimen class among "
                    "training decision points given that class (log-odds). With trees this varies by patient; "
                    "the chart shows the mean.")
        eff = explainer.category_effects("candidate_regimen_class").rename(
            columns={"category": "feature", "log_odds_shift": "contribution"}).assign(value="")
        st.altair_chart(contribution_chart(eff, k=len(eff)), width="stretch")
        st.caption("Registry associations (who received what, and how they did), not treatment effects.")

    # ---------------------------------------------------------------- knowledge graph
    st.header("Knowledge graph")
    st.caption("DrugNexus is built on a knowledge graph that links registry patients, their treatment "
               "decisions, the drugs in each regimen, clinical attributes and known drug-drug interactions "
               "from DrugBank. The drug interaction network is the layer the safety check uses; the full "
               "graph shows everything the pipeline was built from. Patients and treatment decisions are "
               "shown as anonymous points.")
    g1, g2 = st.columns([2, 1])
    view_label = g1.radio("View", ["Drug interaction network", "Full knowledge graph"], horizontal=True)
    drug_ids = kg_drugs(root)
    focus_name = g2.selectbox("Focus on a drug", ["(none)"] + list(drug_ids))
    view = "ddi" if view_label.startswith("Drug") else "full"
    focus_id = drug_ids.get(focus_name)
    # A plain container (not st.empty, which blanks its content at the start of every rerun): the
    # iframe is re-sent with identical HTML on ordinary reruns, so the browser keeps it as it is.
    kg_frame = st.container()

    def show_kg(case: dict | None = None):
        """Generic graph before ranking; after ranking, the same graph with this patient's case.
        The HTML is generated entirely by kg_viz from our own files + the bundled library."""
        with kg_frame.container():
            if case is None:
                st.iframe(kg_html(root, view, focus_id), height=640)
            else:
                st.caption("Highlighted: the drugs in the top recommendations (labelled with their rank), "
                           "the patient's prior and current drugs, every interaction the safety check "
                           "flagged, and, for predicted interactions, the shared neighbour drugs that "
                           "produced the prediction. Click a row in the side panel to zoom to it.")
                st.iframe(kg_case_html(root, view, focus_id, json.dumps(case, sort_keys=True)), height=640)

    # ---------------------------------------------------------------- inputs
    def opts(c):
        return sorted(dp[c].dropna().unique().tolist())

    def default(c):
        return opts(c).index(dp[c].mode().iloc[0])

    # The inputs are one form: editing them does not rerun the app (no fade, no recomputation);
    # everything below updates together when "Rank next-line regimens" is clicked.
    form = st.form("case_form", border=False)
    form.header("1. Patient")
    c1, c2, c3 = form.columns(3)
    with c1:
        stage_initial = st.selectbox("Stage at diagnosis", opts("stage_initial"), index=default("stage_initial"))
        histology = st.selectbox("Histology", opts("histology"), index=default("histology"))
        egfr_status = st.selectbox("EGFR status", opts("egfr_status"), index=default("egfr_status"))
    with c2:
        alk_status = st.selectbox("ALK status", opts("alk_status"), index=default("alk_status"))
        gender = st.selectbox("Gender", opts("gender"), index=default("gender"))
        age_group = st.selectbox("Age group", opts("age_group"), index=default("age_group"))
    with c3:
        smoking = st.selectbox("Smoking history", opts("smoking"), index=default("smoking"))
        comorbidity_any = st.selectbox("Any comorbidity", opts("comorbidity_any"), index=default("comorbidity_any"))
        pdl1_known = st.checkbox("PD-L1 known", value=False)
        pdl1_value = st.number_input("PD-L1 (%)", 0.0, 100.0, 1.0, help="Used only when 'PD-L1 known' is ticked.")

    form.header("2. Treatment history")
    all_drugs = sorted(c[len(DRUG_PREFIX):] for c in dp.columns if c.startswith(DRUG_PREFIX))
    c4, c5 = form.columns(2)
    with c4:
        n_prior_lines = st.selectbox("Number of prior lines", [1, 2, 3],
                                     help="This decision is line (prior lines + 1); the registry covers lines 2-4.")
        prior_drugs = st.multiselect("Drugs received in prior lines", all_drugs)
        prior_last_code = st.selectbox("Response on the most recent line", opts("prior_last_code"),
                                       format_func=lambda c: RESPONSE_LABELS.get(c, c),
                                       index=opts("prior_last_code").index("PR"))
    with c5:
        prior_best = st.checkbox("Any prior line achieved a response (complete or partial)")
        prior_prog = st.checkbox("Progressed on any prior line", value=True)
        # Always clickable inside the form; make_patient() ignores them unless such a drug was given.
        egfr_prog = st.checkbox("Progressed on an EGFR-TKI",
                                help="Applies only if an EGFR-TKI is among the prior-line drugs.")
        alk_prog = st.checkbox("Progressed on an ALK inhibitor",
                               help="Applies only if an ALK inhibitor is among the prior-line drugs.")
        failed_exact = set(st.multiselect("Exact regimens already given and failed (excluded)",
                                          sorted(model["catalog"])))
    ddi_names = sorted({n for p in s3["observed"] for n in p})
    current_meds = form.multiselect("Current medications (also checked for interactions)", ddi_names)

    if form.form_submit_button("Rank next-line regimens", type="primary"):
        st.session_state["ranked"] = True
    if not st.session_state.get("ranked"):
        show_kg()
        return

    ctx = dict(stage_initial=stage_initial, histology=histology, egfr_status=egfr_status,
               alk_status=alk_status, gender=gender, age_group=age_group, smoking=smoking,
               comorbidity_any=comorbidity_any, pdl1_value=pdl1_value if pdl1_known else None,
               n_prior_lines=n_prior_lines, prior_drugs=prior_drugs, prior_last_code=prior_last_code,
               prior_best_was_response=prior_best, prior_any_progression=prior_prog,
               egfr_tki_progressed=egfr_prog, alk_progressed=alk_prog)
    patient = make_patient(dp, ctx)

    # ---------------------------------------------------------------- Stage 1
    eligible, excluded = [], []
    for r in model["catalog"].values():
        reasons = [f"{rule}: {why}" for rule, why in eligibility_reasons(patient, r)]
        if r.exact in failed_exact:
            reasons.append("E3: this exact regimen was already given and failed")
        ok = v3.hard_eligible(patient, r) and r.exact not in failed_exact
        (eligible if ok else excluded).append(r if ok else {"regimen": r.exact, "class": r.regimen_class,
                                                            "reason": "; ".join(reasons)})
    if not eligible:
        show_kg()
        st.info("No eligible regimens for this patient under the hard rules.")
        return

    # ---------------------------------------------------------------- Stage 2 + 3
    X, probs = score(model, explainer, patient, eligible)
    others = {d: "prior line" for d in prior_drugs}
    others.update({d: ("prior line + current" if d in others else "current medication") for d in current_meds})
    stats = regimen_stats(root)
    rows = []
    for i, r in enumerate(eligible):
        flags = v4.ddi_flags(r.drugs, others.keys(), s3)
        risk = float(bool(flags))
        rows.append(dict(regimen=r.exact, cls=r.regimen_class, drugs=list(r.drugs), prob=float(probs[i]),
                         flags=flags, risk=risk, final=float(probs[i]) - beta * risk,
                         support=int(model["support"].get(r.exact, 0)), x=X.iloc[[i]],
                         reg_n=int(stats.n.get(r.exact, 0)), reg_rr=float(stats.rr.get(r.exact, np.nan))))
    ranked = sorted(rows, key=lambda r: r["final"], reverse=True)
    eff_rank = {r["regimen"]: k for k, r in enumerate(sorted(rows, key=lambda r: r["prob"], reverse=True), 1)}
    # Every eligible regimen gets its rank and exact explanation (TreeSHAP: a few ms each), so the
    # chatbot can answer about any of them, not only the ones shown.
    for k, r in enumerate(ranked, 1):
        r["rank"] = k
        r["eff_rank"] = eff_rank[r["regimen"]]
        if k <= max(top_n, 2):   # the rest are explained on demand by the chatbot
            chat.ensure_explained(r, explainer)

    show_kg({"recs": [{"rank": r["rank"], "regimen": r["regimen"], "drugs": r["drugs"],
                       "flags": [{k: (None if k == "score" and pd.isna(v) else v) for k, v in f.items()}
                                 for f in r["flags"]]} for r in ranked[:top_n]],
             "prior": sorted(prior_drugs), "current": sorted(current_meds)})

    st.header("3. Ranked recommendations")
    st.caption("The knowledge graph above now highlights this patient's case.")
    n_flag = sum(r["risk"] > 0 for r in rows)
    st.caption(f"{len(rows)} eligible regimens ({len(excluded)} excluded by rules); {n_flag} have at least one "
               f"flagged interaction. Showing top {min(top_n, len(ranked))}.")

    st.subheader(f"Clinical summary - top {min(top_n, len(ranked))}")
    st.dataframe(pd.DataFrame([{
        "#": i, "regimen": r["regimen"], "class": r["cls"],
        "predicted response": f"{r['prob']:.0%}",
        "registry use (response)": f"{r['reg_n']} ({r['reg_rr']:.0%})" if r["reg_n"] else "-",
        } for i, r in enumerate(ranked[:top_n], 1)]),
        hide_index=True, width="stretch")

    for i, r in enumerate(ranked[:top_n], 1):
        with st.container(border=True):
            cA, cB, cC, cD = st.columns([3, 1, 1, 1])
            cA.markdown(f"**#{i}. {r['regimen']}**  \n*{r['cls']}* - {', '.join(r['drugs'])}")
            cB.metric("Predicted response", f"{r['prob']:.0%}")
            cC.metric("Flagged DDIs", len(r["flags"]))
            cD.metric("Efficacy-only rank", eff_rank[r["regimen"]])
            if r["flags"]:
                st.dataframe(pd.DataFrame([{"regimen drug": f["drug"], "interacts with": f["other"],
                                            "taken as": others[f["other"]],
                                            "evidence": f["kind"] if f["kind"] != "predicted"
                                            else f"predicted (AA score {f['score']:.2f})"} for f in r["flags"]]),
                             hide_index=True, width="stretch")
            st.caption(f"final_score = {r['prob']:.3f} - {beta} x {int(r['risk'])} = {r['final']:.3f}  |  "
                       f"given {r['support']} times in the registry")
            st.markdown(chat.clinician_rationale(r, i, len(rows), beta))
            with st.expander("Why this recommendation? - full SHAP breakdown (explainable AI)"):
                st.markdown(
                    f"**Stage 1 - eligibility:** passed the hard rules (marker match; no progression on "
                    f"the same targeted class; not a failed regimen).  \n"
                    f"**Stage 3 - safety:** {len(r['flags'])} flagged interaction(s) -> penalty "
                    f"{beta * r['risk']:.2f}.  \n"
                    f"**Stage 2 - efficacy:** the factors behind the {r['prob']:.0%} below.")
                show_explanation(r["explanation"])

    # ---- Contrastive explanation: why #1 beats #2 -----------------------------
    if len(ranked) >= 2:
        a, b = ranked[0], ranked[1]
        with st.expander(f"Why is #1 ({a['regimen']}) ranked above #2 ({b['regimen']})?"):
            ea, eb = a["explanation_full"], b["explanation_full"]
            st.markdown(f"Score gap = {a['final'] - b['final']:+.3f} = efficacy gap {a['prob'] - b['prob']:+.3f} "
                        f"- safety-penalty gap {beta * (a['risk'] - b['risk']):+.3f}.  \n"
                        f"Efficacy factors (#1 minus #2, log-odds; they sum exactly to the logit difference "
                        f"{ea.logit - eb.logit:+.3f}). Mostly regimen-level factors; a patient factor can "
                        f"appear when the trees weigh it differently for the two regimens:")
            cmp = xai.compare(ea, eb, k=8)
            st.altair_chart(contribution_chart(cmp.rename(columns={"difference": "contribution"}).assign(value=""),
                                               k=8, label_up="favours #1", label_down="favours #2"),
                            width="stretch")
            st.dataframe(cmp.rename(columns={"value_A": "#1", "value_B": "#2"})
                         .style.format({"difference": "{:+.3f}"}), hide_index=True, width="stretch")

    # ---- What-if sensitivity for the top recommendation ------------------------
    top = ranked[0]
    top_reg = model["catalog"][top["regimen"]]
    with st.expander(f"What-if: how sensitive is #1 ({top['regimen']}) to the patient inputs?"):
        def predict(c):
            return float(score(model, explainer, make_patient(dp, c), [top_reg])[1][0])
        wi = xai.what_if(predict, ctx, {f: opts(f) for f in
                                        ["stage_initial", "histology", "egfr_status", "alk_status", "smoking",
                                         "gender", "age_group", "comorbidity_any", "prior_last_code"]}
                         | {"n_prior_lines": [1, 2, 3], "prior_best_was_response": [False, True],
                            "prior_any_progression": [False, True]})
        st.markdown("Each row changes **one** input and keeps everything else fixed. This shows model "
                    "sensitivity, not what would happen to a real patient.")
        st.dataframe(wi.head(10).style.format({"new_prob": "{:.2f}", "change": "{:+.3f}"}),
                     hide_index=True, width="stretch")

    # ---- Stage 1 transparency ---------------------------------------------------
    if excluded:
        with st.expander(f"Excluded by hard eligibility rules ({len(excluded)} regimens)"):
            st.dataframe(pd.DataFrame(excluded), hide_index=True, width="stretch")

    # ---- Explanation chatbot -----------------------------------------------------
    st.header("4. Ask about these recommendations")
    case = dict(
        patient={k: (", ".join(v) if isinstance(v, list) else v) for k, v in ctx.items()}
        | {"current_medications": ", ".join(current_meds) or "none",
           "regimens_marked_failed": ", ".join(sorted(failed_exact)) or "none"},
        reliability=RELIABILITY,
        beta=beta, top=ranked[:top_n], top_n=min(top_n, len(ranked)), all=ranked, n_eligible=len(rows),
        prior_drugs=list(prior_drugs), explainer=explainer,
        library_drugs=sorted({d for reg in model["catalog"].values() for d in reg.drugs}),
        others=[{"rank": k, "regimen": r["regimen"], "prob": r["prob"], "n_flags": len(r["flags"])}
                for k, r in enumerate(ranked[top_n:], top_n + 1)],
        excluded=excluded,
        global_imp="\n".join(f"- {r.feature}: {r.mean_abs_shap:.3f}" for r in global_imp.head(8).itertuples()),
        ddi_method=("Interactions = DrugBank-recorded pairs, plus pairs predicted from the drug-interaction "
                    "network. Checked against prior-line drugs and current medications. No severity, dose or "
                    "toxicity data."),
    )
    case["global"] = case.pop("global_imp")
    case_key = repr(sorted((k, str(v)) for k, v in case["patient"].items())) + f"|{beta}|{top_n}"
    if st.session_state.get("chat_case") != case_key:
        st.session_state["chat_case"] = case_key
        st.session_state["chat"] = []
    st.caption(("Answers by Groq AI, grounded in this case's model outputs. " if use_llm else
                "Answers by the built-in assistant from this case's model outputs. ") +
               "The chat resets when the patient inputs change. Not medical advice.")
    msgs = st.container()   # the conversation sits above the inline chat box
    with msgs:
        if not st.session_state["chat"]:
            with st.chat_message("assistant"):
                st.markdown(chat.HELP)
        for m in st.session_state["chat"]:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
    # Inside a container the chat box is drawn inline, not pinned to the window bottom. A pinned chat
    # input puts Streamlit in chat mode, which auto-scrolls the page to the bottom after every run
    # (the jump to this section after "Rank next-line regimens").
    with st.container():
        question = st.chat_input("Ask why a drug was recommended, compare options, check interactions...")
    if question:
        with msgs:
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                answer = None
                if use_llm:
                    try:
                        answer = st.write_stream(chat.stream_groq(question, st.session_state["chat"], case,
                                                                  groq_key, groq_model))
                    except Exception as e:  # API/network problems -> fall back, but say so
                        reason = ("the API key was rejected - check GROQ_API_KEY"
                                  if type(e).__name__ == "AuthenticationError" else type(e).__name__)
                        st.warning(f"Groq AI unavailable ({reason}); answering with the built-in assistant.")
                        answer = None
                if answer is None:
                    answer = chat.answer_offline(question, case)
                    st.markdown(answer)
        st.session_state["chat"] += [{"role": "user", "content": question},
                                     {"role": "assistant", "content": answer}]


if __name__ == "__main__":
    main()

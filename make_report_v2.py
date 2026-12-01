#!/usr/bin/env python3
"""Before-vs-after table and figures for the Colab GPU re-run.

Reads only saved CSVs (never retrains):
  BEFORE  mA_06_out/summary.csv                 (original mA_06, CPU budget)
          mA_08_v4_out/recommendation_metrics.csv + mA_08_v4_out/run_config.csv
  AFTER   mA_06_v2_out/summary.csv               (bug-fixed GPU mA_06_experiment_v2)
          mA_06_v2_oldhp_out/summary.csv         (optional: v2 code, OLD hyper-parameters)
          mA_08_v5_out/recommendation_metrics_v5.csv, stage3_threshold_sweep.csv,
          treeshap_importance_by_fold.csv
Writes report_v2/before_after.csv, report_v2/before_after.md and figures/*_v2.png.
"""
import argparse, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FINDINGS = """
**Link prediction.**
- The original C/F arms were under-trained (about 12 gradient steps centrally, about 15 per federated client), which is why they sat at or below random. With the bug fixes, reciprocal (symmetric) training triples, mini-batches and hyper-parameters chosen on inner validation splits only (dim 256, lr 1e-3, gamma 6, 64 negatives, 200 epochs, 25x5 federated rounds), C0 rises from MRR 0.083 to 0.736 and beats both the random (0.131) and Adamic-Adar (0.443) references under the same protocol in 15/15 paired runs (Wilcoxon p = 6e-5).
- Control: the same v2 code with the ORIGINAL hyper-parameters gives C0 = 0.092, i.e. the gain comes from training properly, not from the evaluation changes.
- Rule augmentation does NOT help a properly trained model: hand-crafted alpha (C4, F1) and constant/shuffled controls (C1-C3) are all significantly below C0/F0. The learned confidence head down-weights inferred edges (C5 mean alpha 0.07) and recovers most of the gap; in the federated setting the (now persisted and aggregated) head drives alpha to ~0 (F2 = F0 within noise). AA fusion (C6) also hurts. This is a negative result for the rule-weighting hypothesis and should be reported as such.
- Federated vs centralised: under the project's patient-weighted MRR, masked-FedAvg RotatE (F0 0.73-0.76) matches centralised C0 (0.736). Under plain per-edge MRR it is lower (0.46 vs 0.65), because each hospital only learns drugs its own patients receive; pairs of rarely prescribed drugs remain poorly trained. Both numbers are reported.
- Evaluation note: the query drug is excluded from its own candidate list and ties are ranked by mean rank (applies to every arm).

**Stage 2 efficacy (same leakage-free patient-grouped CV as v4; hyper-parameters chosen by inner CV on training folds only).**
- Federated XGBoost (bagging, wider grid) is the best recommender: OOF AUROC 0.713 -> 0.811, Stage-2 Top-5 0.137 -> 0.185, final (Stage-3) Top-5 0.188 -> 0.205 (lift over random 1.59x -> 1.74x), Top-1 0.036 -> 0.050, rank-1 diversity 21 -> 43 regimens.
- The federated MLP and the XGB+MLP ensemble reach higher AUROC (0.855 / 0.863) but rank regimens worse (MLP Stage-2 Top-5 0.127, near random 0.118): they mainly learn WHICH PATIENTS respond, not WHICH REGIMEN is best for a patient. AUROC alone would be misleading here.
- Top-k recall measures where the regimen actually given lands; it is bounded well below 1 because about half of given regimens did not work and should be ranked low. Responder vs non-responder Top-5 (0.248 vs 0.168 for the chosen model) shows the ranker separates worked from failed regimens.
- TreeSHAP explanations are exact (additivity error < 2e-6); top global drivers: initial stage, prior best response, EGFR status, age, ALK status, regimen-class x line.

**Stage 3 safety.** Lowering the held-out precision target from 0.90 to 0.80 lowers the Adamic-Adar threshold from 4.94 to 4.00, raises safety recall from 0.283 to 0.505 (precision 0.903 -> 0.806, flagged pairs 31 -> 62) with no loss in final Top-5 (0.205). The threshold is calibrated on mA_05's fold-0 held-out pair split.

No causal or clinical-efficacy claim is made; these are retrospective ranking metrics.
"""

LP_ARMS = ["RND", "AA", "C0", "C1", "C2", "C3", "C4", "C5", "C6", "F0", "F1", "F2", "F3"]


def lp_table(path, label):
    if not os.path.isfile(path): return pd.DataFrame()
    s = pd.read_csv(path); s = s[s.metric.isin(["MRR", "Hits@1", "Hits@10"])]
    s["K"] = s["K"].fillna(0).astype(int)
    s["row"] = s.apply(lambda r: r.arm if r.K == 0 else f"{r.arm} (K={r.K})", axis=1)
    s["cell"] = s.apply(lambda r: f"{r['mean']:.3f} [{r.bootstrap_ci_lo:.3f}, {r.bootstrap_ci_hi:.3f}]", axis=1)
    out = s.pivot_table(index="row", columns="metric", values="mean", aggfunc="first")
    out.columns = [f"{label} {c}" for c in out.columns]
    ci = s[s.metric.eq("MRR")].set_index("row")["cell"].rename(f"{label} MRR [95% CI]")
    out = out.join(ci)
    if "query_mean" in s.columns:   # plain per-test-edge MRR (no patient weighting); the old summary.csv lacks it
        out = out.join(s[s.metric.eq("MRR")].set_index("row")["query_mean"].rename(f"{label} MRR (per-edge)"))
    return out


def order(idx):
    def key(r):
        a = r.split(" ")[0]; k = int(r.split("K=")[1][:-1]) if "K=" in r else 0
        return (LP_ARMS.index(a) if a in LP_ARMS else 99, k)
    return sorted(idx, key=key)


def rec_val(m, stage, metric, model=None, target=None, group="all"):
    q = m[(m.stage.eq(stage)) & (m.metric.eq(metric)) & (m.group.eq(group))]
    if model is not None and "model" in q: q = q[q.model.eq(model)]
    if target is not None and "ddi_target" in q: q = q[np.isclose(q.ddi_target.astype(float), target)]
    return float(q.value.iloc[0]) if len(q) else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--base", default="."); a = ap.parse_args()
    B = a.base; out = os.path.join(B, "report_v2"); fig = os.path.join(B, "figures"); os.makedirs(out, exist_ok=True); os.makedirs(fig, exist_ok=True)
    md = ["# FedNS-DDI: before vs after (bug-fixed, re-tuned re-run)\n"]

    # ---------------- link prediction
    before = lp_table(os.path.join(B, "mA_06_out/summary.csv"), "Before")
    after = lp_table(os.path.join(B, "mA_06_v2_out/summary.csv"), "After")
    oldhp = lp_table(os.path.join(B, "mA_06_v2_oldhp_out/summary.csv"), "v2-code+old-HP")
    lp = before.join(after, how="outer")
    if len(oldhp): lp = lp.join(oldhp[[c for c in oldhp.columns if "MRR" in c and "CI" not in c]], how="outer")
    lp = lp.loc[order(lp.index)]
    lp.to_csv(os.path.join(out, "link_prediction_before_after.csv"))
    md += ["## Link prediction (filtered ranking over all drugs, 3 seeds x 5 folds, patient-cluster bootstrap)\n",
           lp.round(4).to_markdown(), "\n"]

    # figure A v2: MRR before vs after
    rows = [r for r in lp.index if r.split(" ")[0] in LP_ARMS]
    x = np.arange(len(rows)); w = 0.4
    fa, ax = plt.subplots(figsize=(13, 4.5))
    b = lp.loc[rows, "Before MRR"] if "Before MRR" in lp else pd.Series(np.nan, rows)
    af = lp.loc[rows, "After MRR"] if "After MRR" in lp else pd.Series(np.nan, rows)
    ax.bar(x - w / 2, b.values, w, label="Before (original mA_06)", color="#9aa5b1")
    ax.bar(x + w / 2, af.values, w, label="After (bug-fixed, re-tuned)", color="#2f6fb0")
    for ref, col, nm in (("RND", "#c0392b", "random"), ("AA", "#27ae60", "Adamic-Adar")):
        if ref in lp.index and "After MRR" in lp: ax.axhline(lp.loc[ref, "After MRR"], ls="--", color=col, lw=1, label=f"{nm} reference (same protocol)")
    ax.set_xticks(x); ax.set_xticklabels(rows, rotation=45, ha="right"); ax.set_ylabel("MRR"); ax.legend(fontsize=8); ax.set_title("DDI link prediction: MRR by arm")
    fa.tight_layout(); fa.savefig(os.path.join(fig, "figure_a_arm_comparison_v2.png"), dpi=200); plt.close(fa)

    # figure C v2: federated K sweep
    fc, ax = plt.subplots(figsize=(6, 4))
    for arm, c in zip(["F0", "F1", "F2", "F3"], ["#555", "#e67e22", "#8e44ad", "#2f6fb0"]):
        ys = [lp.loc[f"{arm} (K={k})", "After MRR"] if f"{arm} (K={k})" in lp.index and "After MRR" in lp else np.nan for k in (2, 3, 5)]
        yb = [lp.loc[f"{arm} (K={k})", "Before MRR"] if f"{arm} (K={k})" in lp.index and "Before MRR" in lp else np.nan for k in (2, 3, 5)]
        ax.plot([2, 3, 5], ys, "-o", color=c, label=f"{arm} after"); ax.plot([2, 3, 5], yb, ":", color=c, alpha=.6, label=f"{arm} before")
    if "C0" in lp.index and "After MRR" in lp: ax.axhline(lp.loc["C0", "After MRR"], color="k", lw=1, ls="--", label="C0 centralised (after)")
    ax.set_xlabel("number of hospitals K"); ax.set_ylabel("MRR"); ax.set_xticks([2, 3, 5]); ax.legend(fontsize=7, ncol=2); ax.set_title("Federated arms vs K")
    fc.tight_layout(); fc.savefig(os.path.join(fig, "figure_c_federated_k_sweep_v2.png"), dpi=200); plt.close(fc)

    # ---------------- recommendation
    v4m = pd.read_csv(os.path.join(B, "mA_08_v4_out/recommendation_metrics.csv"))
    v4c = pd.read_csv(os.path.join(B, "mA_08_v4_out/run_config.csv")).iloc[0]
    p5 = os.path.join(B, "mA_08_v5_out/recommendation_metrics_v5.csv")
    if os.path.isfile(p5):
        v5 = pd.read_csv(p5); ps0 = os.path.join(B, "mA_08_v5_out/stage3_threshold_sweep.csv")
        sweep = pd.read_csv(ps0) if os.path.isfile(ps0) else pd.DataFrame()
        for sub in ("mA_08_v5b_out", "mA_08_v5c_out"):   # later runs: wide XGB + ensemble (b), federated MLP (c)
            p5b = os.path.join(B, sub, "recommendation_metrics_v5.csv")
            if os.path.isfile(p5b):
                v5 = pd.concat([v5[~v5.model.isin(pd.read_csv(p5b).model.unique())], pd.read_csv(p5b)], ignore_index=True)
                sweep = pd.concat([sweep, pd.read_csv(os.path.join(B, sub, "stage3_threshold_sweep.csv"))], ignore_index=True).drop_duplicates()
        recs = [dict(model="v4 report (Before)", AUROC=rec_val(v4m, "stage2", "auroc_given_regimens_oof"),
                     **{f"S2 Top-{k}": rec_val(v4m, "stage2", f"top{k}_recall") for k in (1, 3, 5)},
                     **{f"S3 Top-{k}": rec_val(v4m, "stage3", f"top{k}_recall") for k in (1, 3, 5)},
                     **{"S2 distinct rank-1": rec_val(v4m, "stage2", "distinct_rank1_regimens")})]
        for mdl in v5.model.unique():
            recs.append(dict(model=mdl, AUROC=rec_val(v5, "stage2", "auroc_given_regimens_oof", mdl),
                             **{f"S2 Top-{k}": rec_val(v5, "stage2", f"top{k}_recall", mdl) for k in (1, 3, 5)},
                             **{f"S3 Top-{k}": rec_val(v5, "stage3", f"top{k}_recall", mdl, 0.90) for k in (1, 3, 5)},
                             **{"S2 distinct rank-1": rec_val(v5, "stage2", "distinct_rank1_regimens", mdl)}))
        rec = pd.DataFrame(recs).set_index("model"); rec.to_csv(os.path.join(out, "stage2_models_before_after.csv"))
        md += ["## Stage 2 efficacy model (patient-grouped 5-fold CV x 3 seeds; Stage 3 at the v4 0.90 precision target)\n", rec.round(4).to_markdown(), "\n"]
        rnd = {k: float(v4m[(v4m.stage.eq('stage2')) & (v4m.metric.eq(f'top{k}_recall')) & (v4m.group.eq('all'))].random_reference.iloc[0]) for k in (1, 3, 5)}
        md += [f"Random top-k reference on the same candidate sets: Top-1 {rnd[1]:.3f}, Top-3 {rnd[3]:.3f}, Top-5 {rnd[5]:.3f}\n"]
        # lift over random, with bootstrap CIs, and responder vs non-responder Top-5
        def row(m, stage, mdl, tgt):
            r = {}
            for k in (1, 3, 5):
                q = m[(m.stage.eq(stage)) & (m.metric.eq(f"top{k}_recall")) & (m.group.eq("all"))]
                if mdl is not None: q = q[q.model.eq(mdl)]
                if tgt is not None and "ddi_target" in q: q = q[np.isclose(q.ddi_target.astype(float), tgt)] if stage == "stage3" else q[q.ddi_target.isna()]
                if len(q):
                    v = q.iloc[0]; r[f"Top-{k} [95% CI]"] = f"{v.value:.3f} [{v.ci_low:.3f}, {v.ci_high:.3f}]"; r[f"Top-{k} lift"] = round(v.value / v.random_reference, 2)
            for grp in ("responders", "non_responders"):
                q = m[(m.stage.eq(stage)) & (m.metric.eq("top5_recall")) & (m.group.eq(grp))]
                if mdl is not None: q = q[q.model.eq(mdl)]
                if tgt is not None and "ddi_target" in q: q = q[np.isclose(q.ddi_target.astype(float), tgt)] if stage == "stage3" else q[q.ddi_target.isna()]
                if len(q): r[f"Top-5 {grp}"] = round(float(q.value.iloc[0]), 3)
            return r
        lift = [dict(model="v4 report (Before)", stage="stage2", **row(v4m, "stage2", None, None)), dict(model="v4 report (Before)", stage="stage3", **row(v4m, "stage3", None, None))]
        for mdl in v5.model.unique():
            lift += [dict(model=mdl, stage="stage2", **row(v5, "stage2", mdl, 0.90)), dict(model=mdl, stage="stage3 (0.90)", **row(v5, "stage3", mdl, 0.90))]
        lift = pd.DataFrame(lift); lift.to_csv(os.path.join(out, "recommender_lift_over_random.csv"), index=False)
        md += ["## Recommender: Top-k with 95% patient-bootstrap CI, lift over random (x), responder vs non-responder Top-5\n", lift.to_markdown(index=False), "\n"]

        srows = [dict(model="v4 report (Before)", target=0.90, threshold=v4c.get("ddi_threshold"), heldout_auroc=v4c.get("ddi_heldout_auroc"),
                      precision=v4c.get("ddi_heldout_precision"), recall=v4c.get("ddi_heldout_recall"), n_flagged=v4c.get("ddi_n_flagged"),
                      final_top1=rec_val(v4m, "stage3", "top1_recall"), final_top3=rec_val(v4m, "stage3", "top3_recall"), final_top5=rec_val(v4m, "stage3", "top5_recall"))]
        for r in sweep.itertuples(index=False):
            srows.append(dict(model=r.model, target=r.ddi_precision_target, threshold=r.ddi_threshold, heldout_auroc=r.ddi_heldout_auroc,
                              precision=r.ddi_heldout_precision, recall=r.ddi_heldout_recall, n_flagged=r.ddi_n_flagged,
                              **{f"final_top{k}": rec_val(v5, "stage3", f"top{k}_recall", r.model, r.ddi_precision_target) for k in (1, 3, 5)}))
        st = pd.DataFrame(srows); st.to_csv(os.path.join(out, "stage3_sweep_before_after.csv"), index=False)
        md += ["## Stage 3 safety threshold sweep (Adamic-Adar, held-out DDI pairs)\n", st.round(4).to_markdown(index=False), "\n"]

        # figure G: stage-2 models
        fg, axs = plt.subplots(1, 2, figsize=(12, 4))
        rec["AUROC"].plot.bar(ax=axs[0], color="#2f6fb0"); axs[0].axhline(0.5, ls="--", c="r", lw=1); axs[0].set_ylim(0.45, max(0.8, rec.AUROC.max() + .02)); axs[0].set_title("Stage-2 OOF AUROC (given regimens)")
        rec[["S2 Top-1", "S2 Top-3", "S2 Top-5", "S3 Top-5"]].plot.bar(ax=axs[1]); axs[1].axhline(rnd[5], ls="--", c="r", lw=1, label="random Top-5"); axs[1].legend(fontsize=7); axs[1].set_title("Top-k recall of the given regimen")
        for a_ in axs: a_.tick_params(axis="x", rotation=30)
        fg.tight_layout(); fg.savefig(os.path.join(fig, "figure_g_stage2_models_v2.png"), dpi=200); plt.close(fg)

        # figure H: stage-3 sweep
        fh, ax = plt.subplots(figsize=(7, 4))
        for mdl, g in st[st.model.ne("v4 report (Before)")].groupby("model"):
            g = g.sort_values("target"); ax.plot(g.target, g.final_top5, "-o", label=f"{mdl}: final Top-5")
        g = st[st.model.eq(st.model.iloc[-1])].sort_values("target")
        ax2 = ax.twinx(); ax2.plot(g.target, g.recall, "k--s", label="held-out safety recall"); ax2.plot(g.target, g.precision, "k:^", label="held-out safety precision")
        ax.set_xlabel("held-out precision target"); ax.set_ylabel("final Top-5 recall"); ax2.set_ylabel("safety precision / recall")
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7); ax.set_title("Stage-3 threshold sweep")
        fh.tight_layout(); fh.savefig(os.path.join(fig, "figure_h_stage3_sweep_v2.png"), dpi=200); plt.close(fh)

        shp = [pd.read_csv(os.path.join(B, d, "treeshap_importance_by_fold.csv")) for d in ("mA_08_v5_out", "mA_08_v5b_out")
               if os.path.isfile(os.path.join(B, d, "treeshap_importance_by_fold.csv"))]
        if shp:
            sh = pd.concat(shp, ignore_index=True); md += [f"TreeSHAP additivity: max |sum(SHAP) - margin| over all folds = {sh.additivity_max_err.max():.2e}\n"]
            for mdl, g in sh.groupby("model"):
                imp = g.groupby("feature").mean_abs_shap.agg(["mean", "std"]).sort_values("mean", ascending=False)
                imp.to_csv(os.path.join(out, f"treeshap_global_importance_{mdl}.csv"))
                top = imp.head(15)[::-1]; ff, ax = plt.subplots(figsize=(7, 5)); ax.barh(top.index, top["mean"], xerr=top["std"], color="#2f6fb0")
                ax.set_xlabel("mean |TreeSHAP| (log-odds)"); ax.set_title(f"Global importance, {mdl} (exact TreeSHAP)"); ff.tight_layout()
                ff.savefig(os.path.join(fig, f"figure_f_xai_treeshap_{mdl}_v2.png"), dpi=200); plt.close(ff)

    md += ["## How to read these results (findings and caveats)\n", FINDINGS]
    open(os.path.join(out, "before_after.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Regimen-CLASS Top-k agreement for the v5 Fed-XGBoost (wide grid) recommender.

Reads the saved per-candidate rankings (mA_08_v5b_out/rankings_fedxgb_bag_wide.csv,
which holds the Stage-2 efficacy_prob for every eligible candidate) -- nothing is
retrained. Stage 3 is re-applied with v4.rerank at the requested precision targets
(0.90 -> threshold 4.94, 0.80 -> threshold 4.00) on those same Stage-2 scores.

Metric: for each labelled decision point, does the regimen CLASS of the regimen the
clinician gave appear among the classes of the Top-k ranked candidates (k=1,3,5)?
  * "covered" = decision points whose given regimen is in the candidate set (same
    denominator as the existing exact-regimen Top-k recall);
  * "itt"     = all labelled decision points (given regimen outside the candidate set
    still counts if its class is reached by the Top-k -- the class is what is scored).
Exact random reference on the SAME eligible candidate set: with n candidates of which
m share the given class, P(class in random top-k) = 1 - C(n-m, k) / C(n, k).
Point estimates and 95% CIs use the same patient-cluster bootstrap as v4.evaluate.
Writes report_v2/regimen_class_agreement.csv and report_v2/regimen_class_agreement.md.
"""
import argparse, os
from math import comb
import numpy as np
import pandas as pd

import mA_08_recommendation_v3 as v3
import mA_08_recommendation_v4 as v4


def p_random(n, m, k):
    if n <= 0 or m <= 0: return 0.0
    k = min(k, n)
    return 1.0 - comb(n - m, k) / comb(n, k)


def class_metrics(rk, dec, rank_col, cls, B, label):
    key = ["seed", "fold", "patient_id", "decision_line"]
    rk = rk.assign(cand_class=rk.candidate_regimen.map(cls))
    rows = []
    out = []
    for (s, f, p, l), g in rk.groupby(key, sort=False):
        g = g.sort_values(rank_col)
        given = g.given_regimen.iloc[0]
        gcls = cls.get(given)
        n = len(g); m = int((g.cand_class == gcls).sum()) if gcls is not None else 0
        r = dict(seed=s, fold=f, patient_id=p, decision_line=l, n=n, m=m, label=int(g.label.iloc[0]))
        for k in (1, 3, 5):
            r[f"hit{k}"] = float(gcls is not None and (g.cand_class.iloc[:k] == gcls).any())
            r[f"rnd{k}"] = p_random(n, m, k)
        out.append(r)
    d = pd.DataFrame(out).merge(dec[key + ["given_in_candidates"]], on=key, how="left")
    for scope, sub in (("covered", d[d.given_in_candidates.eq(1)]), ("itt", d)):
        for k in (1, 3, 5):
            v, lo, hi = v3.patient_cluster_bootstrap(sub, f"hit{k}", B)
            ref, _, _ = v3.patient_cluster_bootstrap(sub, f"rnd{k}", 1)
            rows.append(dict(stage=label, scope=scope, metric=f"class_top{k}_agreement", value=v, ci_low=lo, ci_high=hi,
                             random_reference=ref, lift=v / ref if ref else np.nan, n_decisions=len(sub)))
    return rows


def exact_metrics(rk, dec, rank_col, B, label):
    m = v4.evaluate(rk, dec, rank_col, B)
    m = m[m.group.eq("all") & m.metric.isin(["top1_recall", "top3_recall", "top5_recall", "itt_top1_recall", "itt_top3_recall", "itt_top5_recall"])]
    out = []
    for r in m.itertuples(index=False):
        scope = "itt" if r.metric.startswith("itt_") else "covered"; k = r.metric.replace("itt_", "").replace("_recall", "")
        out.append(dict(stage=label, scope=scope, metric=f"exact_{k}_recall", value=r.value, ci_low=r.ci_low, ci_high=r.ci_high,
                        random_reference=r.random_reference, lift=r.value / r.random_reference, n_decisions=r.n_decisions))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--rankings", default="mA_08_v5b_out/rankings_fedxgb_bag_wide.csv")
    ap.add_argument("--coverage", default="mA_08_v5b_out/candidate_coverage.csv")
    ap.add_argument("--targets", default="0.90,0.80"); ap.add_argument("--safety-weight", type=float, default=0.15)
    ap.add_argument("--bootstrap-reps", type=int, default=500)
    a = ap.parse_args(); root = os.path.abspath(a.root)
    df = pd.read_csv(os.path.join(root, "decision_points_nsclc.csv"))
    df[v4.PRIMARY] = pd.to_numeric(df[v4.PRIMARY], errors="coerce"); df[v4.SECONDARY] = pd.to_numeric(df[v4.SECONDARY], errors="coerce")
    cls = {k: r.regimen_class for k, r in v3.build_regimen_catalog(df).items()}
    stage2_cols = ["seed", "fold", "patient_id", "decision_line", "candidate_regimen", "given_regimen", "label",
                   "disease_control_label", "efficacy_prob", "eligible", "is_given", "observed_eligible", "egfr_status",
                   "prior_egfr_tki_progressed", "stage2_rank"]
    rk = pd.read_csv(os.path.join(root, a.rankings), usecols=stage2_cols)
    dec = pd.read_csv(os.path.join(root, a.coverage))
    dec = dec.drop_duplicates(["seed", "fold", "patient_id", "decision_line"])
    rows = class_metrics(rk, dec, "stage2_rank", cls, a.bootstrap_reps, "stage2") + exact_metrics(rk, dec, "stage2_rank", a.bootstrap_reps, "stage2")
    thr = {}
    for t in (float(x) for x in a.targets.split(",")):
        rr, info = v4.rerank(rk, df, root, a.safety_weight, t, 20)
        lab = f"stage3 (threshold {info['threshold']:.2f})"; thr[lab] = info
        rows += class_metrics(rr, dec, "stage3_rank", cls, a.bootstrap_reps, lab) + exact_metrics(rr, dec, "stage3_rank", a.bootstrap_reps, lab)
    res = pd.DataFrame(rows); res.insert(0, "model", "fedxgb_bag_wide")
    out = os.path.join(root, "report_v2"); os.makedirs(out, exist_ok=True)
    res.to_csv(os.path.join(out, "regimen_class_agreement.csv"), index=False)

    def cell(r): return f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]"
    md = ["# Regimen-class vs exact-regimen Top-k (Fed-XGBoost, wide grid)\n",
          "Class agreement = the class of the regimen actually given appears among the classes of the Top-k candidates. "
          "Random reference is exact on the same eligible candidate sets: 1 - C(n-m,k)/C(n,k). Values are patient-cluster means with 95% bootstrap CIs. "
          "'covered' = given regimen in the candidate set (same denominator as the reported exact Top-k); 'itt' = all labelled decision points.\n"]
    for scope in ("covered", "itt"):
        t = res[res.scope.eq(scope)].copy()
        t["k"] = t.metric.str.extract(r"top(\d)").astype(int); t["kind"] = np.where(t.metric.str.startswith("class"), "class", "exact")
        tab = []
        for (stage, k), g in t.groupby(["stage", "k"], sort=False):
            r = {"stage": stage, "k": k}
            for kind in ("exact", "class"):
                x = g[g.kind.eq(kind)].iloc[0]
                r[f"{kind} [95% CI]"] = cell(x); r[f"{kind} random"] = round(x.random_reference, 3); r[f"{kind} lift"] = round(x.lift, 2)
            tab.append(r)
        md += [f"## Scope: {scope} (n = {int(t.n_decisions.iloc[0])} decision-point evaluations)\n", pd.DataFrame(tab).to_markdown(index=False), "\n"]
    md += ["Stage-3 thresholds: " + "; ".join(f"{k}: precision {v['heldout_precision']:.3f}, recall {v['heldout_recall']:.3f}" for k, v in thr.items()) + "\n"]
    open(os.path.join(out, "regimen_class_agreement.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()

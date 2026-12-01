#!/usr/bin/env python3
"""Class-diverse Top-k re-ranking for the v5 Fed-XGBoost (wide grid) recommender.

Fixed, pre-specified rule (not tuned on test folds): walk the candidates in their
existing order (Stage-2 efficacy, or Stage-3 safety-adjusted score) and admit a
candidate into the head of the list only while its regimen class has fewer than
`cap` members there; candidates that were skipped keep their relative order and
follow afterwards. Both cap=1 and cap=2 are reported (no selection on test data).
Scores are read from the saved rankings; nothing is retrained.
Writes report_v2/class_diverse_rerank.csv and report_v2/class_diverse_rerank.md.
"""
import argparse, os
import numpy as np
import pandas as pd

import mA_08_recommendation_v3 as v3
import mA_08_recommendation_v4 as v4
from mA_08_class_agreement import class_metrics, exact_metrics

KEY = ["seed", "fold", "patient_id", "decision_line"]


def diversify(rk, score_col, out_col, cls, cap):
    rk = rk.copy(); rk["_cls"] = rk.candidate_regimen.map(cls)
    rk = rk.sort_values(KEY + [score_col], ascending=[True] * 4 + [False], kind="mergesort")
    ranks = np.empty(len(rk), dtype=int); pos = 0
    for _, g in rk.groupby(KEY, sort=False):
        cnt, head, tail = {}, [], []
        for i, c in enumerate(g["_cls"].to_numpy()):
            if cnt.get(c, 0) < cap: head.append(i); cnt[c] = cnt.get(c, 0) + 1
            else: tail.append(i)
        r = np.empty(len(g), dtype=int); r[head + tail] = np.arange(1, len(g) + 1)
        ranks[pos:pos + len(g)] = r; pos += len(g)
    rk[out_col] = ranks
    return rk.drop(columns="_cls")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--rankings", default="mA_08_v5b_out/rankings_fedxgb_bag_wide.csv")
    ap.add_argument("--coverage", default="mA_08_v5b_out/candidate_coverage.csv")
    ap.add_argument("--target", type=float, default=0.80); ap.add_argument("--safety-weight", type=float, default=0.15)
    ap.add_argument("--caps", default="1,2"); ap.add_argument("--bootstrap-reps", type=int, default=500)
    a = ap.parse_args(); root = os.path.abspath(a.root)
    df = pd.read_csv(os.path.join(root, "decision_points_nsclc.csv"))
    df[v4.PRIMARY] = pd.to_numeric(df[v4.PRIMARY], errors="coerce"); df[v4.SECONDARY] = pd.to_numeric(df[v4.SECONDARY], errors="coerce")
    cls = {k: r.regimen_class for k, r in v3.build_regimen_catalog(df).items()}
    cols = ["seed", "fold", "patient_id", "decision_line", "candidate_regimen", "given_regimen", "label", "disease_control_label",
            "efficacy_prob", "eligible", "is_given", "observed_eligible", "egfr_status", "prior_egfr_tki_progressed", "stage2_rank"]
    rk = pd.read_csv(os.path.join(root, a.rankings), usecols=cols)
    dec = pd.read_csv(os.path.join(root, a.coverage)).drop_duplicates(KEY)
    rr, info = v4.rerank(rk, df, root, a.safety_weight, a.target, 20)
    s3 = f"stage3 (threshold {info['threshold']:.2f})"
    rows = []
    variants = [("stage2", rr, "stage2_rank", "baseline order"), (s3, rr, "stage3_rank", "baseline order")]
    for cap in (int(c) for c in a.caps.split(",")):
        d2 = diversify(rr, "efficacy_prob", "div2_rank", cls, cap)
        d3 = diversify(rr, "rerank_score", "div3_rank", cls, cap)
        variants += [("stage2", d2, "div2_rank", f"class-diverse cap={cap}"), (s3, d3, "div3_rank", f"class-diverse cap={cap}")]
    for stage, frame, col, var in variants:
        for r in class_metrics(frame, dec, col, cls, a.bootstrap_reps, stage) + exact_metrics(frame, dec, col, a.bootstrap_reps, stage):
            r["variant"] = var; rows.append(r)
    # Matched reference for the diverse lists: RANDOM scores pushed through the SAME diversity rule
    # (Monte-Carlo over 20 random orderings). Plain-random lift overstates a diverse list.
    rng = np.random.default_rng(17)
    for cap in (int(c) for c in a.caps.split(",")):
        acc = {}
        for it in range(20):
            rz = rr.assign(_rand=rng.random(len(rr)))
            rz = diversify(rz, "_rand", "rand_rank", cls, cap)
            for r in class_metrics(rz, dec, "rand_rank", cls, 1, "random") + exact_metrics(rz, dec, "rand_rank", 1, "random"):
                acc.setdefault((r["scope"], r["metric"]), []).append(r["value"])
        for (scope, metric), v in acc.items():
            for r in rows:
                if r["variant"] == f"class-diverse cap={cap}" and r["scope"] == scope and r["metric"] == metric:
                    r["diverse_random_reference"] = float(np.mean(v)); r["lift_vs_diverse_random"] = r["value"] / float(np.mean(v)) if np.mean(v) else np.nan
    res = pd.DataFrame(rows); res.insert(0, "model", "fedxgb_bag_wide")
    out = os.path.join(root, "report_v2"); res.to_csv(os.path.join(out, "class_diverse_rerank.csv"), index=False)
    cov = res[res.scope.eq("covered")].copy()
    cov["k"] = cov.metric.str.extract(r"top(\d)").astype(int); cov["kind"] = np.where(cov.metric.str.startswith("class"), "class", "exact")
    def fmt(r):
        s = f"{r.value:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] ({r.lift:.2f}x"
        if "lift_vs_diverse_random" in r and pd.notna(r.lift_vs_diverse_random):
            s += f"; vs diverse-random {r.diverse_random_reference:.3f}: {r.lift_vs_diverse_random:.2f}x"
        return s + ")"
    cov["cell"] = cov.apply(fmt, axis=1)
    tab = cov.pivot_table(index=["stage", "variant", "k"], columns="kind", values="cell", aggfunc="first", sort=False).reset_index()
    md = ["# Class-diverse re-ranking (Fed-XGBoost wide grid; scores reused, nothing retrained)\n",
          "Cells: patient-cluster mean [95% bootstrap CI] (lift over the exact random reference on the same candidate sets). Scope: given regimen in the candidate set.\n",
          tab.to_markdown(index=False)]
    open(os.path.join(out, "class_diverse_rerank.md"), "w").write("\n".join(md)); print("\n".join(md))


if __name__ == "__main__":
    main()

"""Read-only progress summary for the Colab runs (prints tables from saved CSVs)."""
import glob, os, sys
import pandas as pd
pd.set_option("display.width", 250)
what = sys.argv[1] if len(sys.argv) > 1 else "all"
p = "/content/dn/mA_08_v5_out/recommendation_metrics_v5.csv"
if what in ("all", "rec") and os.path.isfile(p):
    m = pd.read_csv(p); m = m[m.group.eq("all") & m.metric.isin(["auroc_given_regimens_oof", "top1_recall", "top3_recall", "top5_recall", "distinct_rank1_regimens"])]
    print(m.pivot_table(index=["model", "stage", "ddi_target"], columns="metric", values="value", dropna=False).round(4).to_string())
    s = "/content/dn/mA_08_v5_out/stage3_threshold_sweep.csv"
    if os.path.isfile(s): print(pd.read_csv(s).round(4).to_string())
if what in ("all", "tune"):
    rows = []
    for d in sorted(glob.glob("/content/tune/d*")):
        f = os.path.join(d, "raw_results.csv")
        if os.path.isdir(d) and os.path.isfile(f):
            r = pd.read_csv(f)
            for arm, g in r.groupby("arm"): rows.append(dict(config=os.path.basename(d), arm=arm, MRR=g.MRR.mean(), n=len(g)))
    if rows:
        t = pd.DataFrame(rows); pv = t.pivot(index="config", columns="arm", values="MRR"); pv["n"] = t.groupby("config").n.min(); print(pv.round(4).to_string())
for d in sys.argv[2:]:
    f = os.path.join(d, "raw_results.csv")
    if os.path.isfile(f):
        r = pd.read_csv(f); print(d, len(r), "rows"); print(r.groupby(["arm", "K"])[["MRR", "Hits@1", "Hits@10"]].mean().round(4).to_string())

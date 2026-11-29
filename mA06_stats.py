
import pandas as pd
from scipy.stats import wilcoxon

d = pd.read_csv("mA_06_out/raw_results.csv")

print("CENTRALISED: C6 vs C0-C5")

c = d[d["arm"].str.startswith("C")]
a = c[c["arm"] == "C6"]

for arm in ["C0", "C1", "C2", "C3", "C4", "C5"]:
    b = c[c["arm"] == arm]

    m = a.merge(
        b,
        on=["fold", "seed"],
        suffixes=("_C6", f"_{arm}")
    )

    x = m["MRR_C6"] - m[f"MRR_{arm}"]

    print(
        arm,
        "n =", len(x),
        "mean_diff =", round(x.mean(), 5),
        "positive =", int((x > 0).sum()),
        "zero =", int((x == 0).sum()),
        "p =", wilcoxon(x, zero_method="pratt").pvalue
    )

print("\nFEDERATED: F1 vs F0, F2, F3")

f = d[d["arm"].str.startswith("F")]
a = f[f["arm"] == "F1"]

for arm in ["F0", "F2", "F3"]:
    b = f[f["arm"] == arm]

    m = a.merge(
        b,
        on=["fold", "seed", "K"],
        suffixes=("_F1", f"_{arm}")
    )

    x = m["MRR_F1"] - m[f"MRR_{arm}"]

    print(
        arm,
        "n =", len(x),
        "mean_diff =", round(x.mean(), 5),
        "positive =", int((x > 0).sum()),
        "zero =", int((x == 0).sum()),
        "p =", wilcoxon(x, zero_method="pratt").pvalue
    )

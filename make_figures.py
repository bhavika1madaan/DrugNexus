#!/usr/bin/env python3
"""Generate the five manuscript figures from Steps 0-7 artifacts.

The script is deliberately read-only: it never retrains a model and never alters
any calibrated probabilities. Missing optional artifacts are reported clearly.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


METRIC = "MRR"


def figure_a(outdir: Path, base: Path, mA06_out: Path | None = None):
    """
    Figure A:
    MRR performance for central and federated arms.

    Uses:
        mA_06_out/summary.csv
    """

    summary_path = (mA06_out or (base / "mA_06_out")) / "summary.csv"

    if not summary_path.exists():
        fallback = base / "summary.csv"
        if fallback.exists():
            summary_path = fallback
        else:
            print(f"[SKIPPED] Figure A: missing summary.csv: {summary_path}")
            return False

    try:
        s = pd.read_csv(summary_path)

        if "metric" not in s.columns:
            print("[FAILED] Figure A: summary.csv has no 'metric' column")
            return False

        s = s[s.metric.eq(METRIC)].copy()

        if s.empty:
            print("[SKIPPED] Figure A: no MRR rows found in summary.csv")
            return False

        s["K"] = pd.to_numeric(s["K"], errors="coerce")

        # Central arms are K=0.
        central = s[s.K.eq(0)].sort_values("arm")

        # Federated arms are K=2,3,5.
        fed = s[s.K.isin([2, 3, 5])].copy()

        labels = []
        means = []
        los = []
        his = []

        # Central results
        for _, row in central.iterrows():
            labels.append(str(row["arm"]))
            means.append(float(row["mean"]))
            los.append(
                float(row["mean"] - row["ci_low"])
                if "ci_low" in row and pd.notna(row["ci_low"])
                else np.nan
            )
            his.append(
                float(row["ci_high"] - row["mean"])
                if "ci_high" in row and pd.notna(row["ci_high"])
                else np.nan
            )

        # Federated results
        for _, row in fed.sort_values(["K", "arm"]).iterrows():
            labels.append(f"{row['arm']} (K={int(row['K'])})")
            means.append(float(row["mean"]))
            los.append(
                float(row["mean"] - row["ci_low"])
                if "ci_low" in row and pd.notna(row["ci_low"])
                else np.nan
            )
            his.append(
                float(row["ci_high"] - row["mean"])
                if "ci_high" in row and pd.notna(row["ci_high"])
                else np.nan
            )

        if not means:
            print("[SKIPPED] Figure A: no usable MRR summary rows")
            return False

        x = np.arange(len(labels))

        fig, ax = plt.subplots(figsize=(10, 5.5))

        yerr = np.vstack([
            np.nan_to_num(los, nan=0.0),
            np.nan_to_num(his, nan=0.0),
        ])

        ax.errorbar(
            x,
            means,
            yerr=yerr,
            fmt="o",
            capsize=4,
            linewidth=1.5,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_ylabel("MRR")
        ax.set_title("Model performance across central and federated arms")
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            outdir / "figure_a_model_performance.png",
            dpi=180,
        )
        plt.close(fig)

        print("[OK] Figure A")
        return True

    except Exception as exc:
        print(f"[FAILED] Figure A: {exc}")
        return False


def figure_b(outdir: Path, base: Path):
    """
    Figure B:
    Alpha/confidence distributions.

    Uses:
        alpha.csv
    """

    p = base / "alpha.csv"

    if not p.exists():
        print(f"[SKIPPED] Figure B: missing {p}")
        return False

    try:
        a = pd.read_csv(p)

        cols = [
            c
            for c in ["alpha_handcrafted", "alpha_learned"]
            if c in a.columns
        ]

        if len(cols) < 2:
            print(
                "[SKIPPED] Figure B: alpha.csv must contain "
                "alpha_handcrafted and alpha_learned"
            )
            return False

        fig, ax = plt.subplots(figsize=(8.5, 5.5))

        bins = np.linspace(0, 1, 21)

        for c in cols:
            v = pd.to_numeric(
                a[c],
                errors="coerce",
            ).dropna().to_numpy()

            if len(v) == 0:
                continue

            ax.hist(
                v,
                bins=bins,
                density=True,
                histtype="step",
                linewidth=2,
                label=c.replace("alpha_", "").replace("_", " "),
            )

        ax.set_xlabel("confidence α")
        ax.set_ylabel("density")
        ax.set_title(
            "Confidence mechanism: hand-crafted vs learned"
        )
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()
        fig.savefig(
            outdir / "figure_b_alpha_distributions.png",
            dpi=180,
        )
        plt.close(fig)

        print("[OK] Figure B")
        return True

    except Exception as exc:
        print(f"[FAILED] Figure B: {exc}")
        return False


def figure_c(
    outdir: Path,
    base: Path,
    mA06_out: Path | None = None,
):
    """
    Figure C:
    Federated gain F3 - F0 across number of clients K.

    Uses:
        mA_06_out/raw_results.csv
    """

    rawp = (mA06_out or (base / "mA_06_out")) / "raw_results.csv"

    if not rawp.exists():
        fallback = base / "raw_results.csv"
        if fallback.exists():
            rawp = fallback
        else:
            print(f"[SKIPPED] Figure C: missing {rawp}")
            return False

    try:
        r = pd.read_csv(rawp)

        required = {
            "arm",
            "K",
            "seed",
            "fold",
            METRIC,
        }

        missing = required - set(r.columns)

        if missing:
            print(
                f"[FAILED] Figure C: raw_results.csv missing columns: "
                f"{sorted(missing)}"
            )
            return False

        r = r[
            r.arm.isin(["F0", "F1", "F2", "F3"])
        ].copy()

        r["K"] = pd.to_numeric(
            r["K"],
            errors="coerce",
        )

        pivot = r.pivot_table(
            index=["seed", "fold", "K"],
            columns="arm",
            values=METRIC,
            aggfunc="first",
        ).reset_index()

        if not {"F0", "F3"}.issubset(pivot.columns):
            print(
                "[SKIPPED] Figure C: need both F0 and F3 "
                "in raw_results.csv"
            )
            return False

        pivot = pivot.dropna(
            subset=["F0", "F3"]
        )

        if pivot.empty:
            print(
                "[SKIPPED] Figure C: no paired F0/F3 observations"
            )
            return False

        pivot["gain"] = pivot["F3"] - pivot["F0"]

        g = (
            pivot
            .groupby("K")["gain"]
            .agg(["mean", "count"])
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(7.5, 5))

        ax.axhline(
            0,
            linestyle="--",
            linewidth=1,
        )

        ax.plot(
            g.K,
            g["mean"],
            marker="o",
        )

        ax.set_xticks([2, 3, 5])
        ax.set_xlabel("Clients K")
        ax.set_ylabel("F3 − F0 MRR")
        ax.set_title("Federated gain across K")
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            outdir / "figure_c_federated_k_sweep.png",
            dpi=180,
        )
        plt.close(fig)

        print("[OK] Figure C")
        return True

    except Exception as exc:
        print(f"[FAILED] Figure C: {exc}")
        return False


def figure_d(outdir: Path, base: Path):
    """
    Figure D:
    KL-alignment lambda sweep.

    IMPORTANT:
    This figure requires a dedicated lambda_sweep.csv containing:

        lambda
        mean_final_jsd

    The existing rec_02b lambda_sweep.csv is NOT compatible,
    because it measures efficacy constraints and contains
    different columns.

    Therefore, this function skips cleanly until the proper
    JSD sweep has been generated.
    """

    p = base / "lambda_sweep.csv"

    if not p.exists():
        print(
            "[SKIPPED] Figure D: confidence-histogram "
            "lambda_sweep.csv is not available"
        )
        print(
            "         This is expected until the dedicated "
            "KL/JSD lambda sweep is run."
        )
        return False

    try:
        d = pd.read_csv(p)

        required = {"lambda", "mean_final_jsd"}

        if not required.issubset(d.columns):
            print(
                "[SKIPPED] Figure D: lambda_sweep.csv exists "
                "but is not the required KL/JSD sweep"
            )
            print(
                f"         Found columns: {list(d.columns)}"
            )
            print(
                "         Expected columns: "
                "lambda, mean_final_jsd"
            )
            return False

        d["lambda"] = pd.to_numeric(
            d["lambda"],
            errors="coerce",
        )

        d["mean_final_jsd"] = pd.to_numeric(
            d["mean_final_jsd"],
            errors="coerce",
        )

        d = d.dropna(
            subset=["lambda", "mean_final_jsd"]
        )

        if d.empty:
            print(
                "[SKIPPED] Figure D: no valid JSD observations"
            )
            return False

        d = d.sort_values("lambda")

        fig, ax = plt.subplots(figsize=(7.5, 5))

        ax.plot(
            d["lambda"],
            d["mean_final_jsd"],
            marker="o",
        )

        ax.set_xlabel("KL alignment λ")
        ax.set_ylabel("mean final JSD to target")
        ax.set_title(
            "Confidence-histogram alignment sweep"
        )
        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            outdir / "figure_d_lambda_sweep.png",
            dpi=180,
        )
        plt.close(fig)

        print("[OK] Figure D")
        return True

    except Exception as exc:
        print(f"[FAILED] Figure D: {exc}")
        return False


def figure_e(outdir: Path, base: Path):
    """
    Figure E:
    Rule closure fraction vs recovery.

    Uses:
        rule_quality.csv
    """

    p = base / "rule_quality.csv"

    if not p.exists():
        print(f"[SKIPPED] Figure E: missing {p}")
        return False

    try:
        q = pd.read_csv(p)

        required = {
            "closure_frac",
            "recovery",
        }

        missing = required - set(q.columns)

        if missing:
            print(
                f"[FAILED] Figure E: rule_quality.csv missing "
                f"columns: {sorted(missing)}"
            )
            return False

        q["closure_frac"] = pd.to_numeric(
            q["closure_frac"],
            errors="coerce",
        )

        q["recovery"] = pd.to_numeric(
            q["recovery"],
            errors="coerce",
        )

        q = q.dropna(
            subset=["closure_frac", "recovery"]
        ).sort_values("closure_frac")

        if q.empty:
            print(
                "[SKIPPED] Figure E: no valid rule-quality rows"
            )
            return False

        fig, ax = plt.subplots(figsize=(7.5, 5))

        ax.plot(
            q.closure_frac,
            q.recovery,
            marker="o",
            label="Observed closure",
        )

        if "random_recovery" in q.columns:
            random_recovery = pd.to_numeric(
                q["random_recovery"],
                errors="coerce",
            )

            ax.plot(
                q.closure_frac,
                random_recovery,
                linestyle="--",
                label="Random-closure reference",
            )

        ax.set_xlabel("closure fraction")
        ax.set_ylabel("recovery")
        ax.set_title(
            "Rule closure fraction vs recovery"
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)

        fig.tight_layout()
        fig.savefig(
            outdir / "figure_e_closure_vs_recovery.png",
            dpi=180,
        )
        plt.close(fig)

        print("[OK] Figure E")
        return True

    except Exception as exc:
        print(f"[FAILED] Figure E: {exc}")
        return False


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--base",
        default=os.path.dirname(
            os.path.abspath(__file__)
        ),
    )

    ap.add_argument(
        "--mA06-out",
        default=None,
    )

    ap.add_argument(
        "--outdir",
        default=None,
    )

    ap.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any figure is skipped.",
    )

    args = ap.parse_args()

    base = Path(args.base).resolve()

    if args.mA06_out:
        mA06 = Path(args.mA06_out).resolve()
    else:
        mA06 = base / "mA_06_out"

    if args.outdir:
        out = Path(args.outdir).resolve()
    else:
        out = base / "figures"

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("GENERATING CAPSTONE FIGURES")
    print("=" * 60)

    results = {}

    results["A"] = figure_a(
        out,
        base,
        mA06,
    )

    results["B"] = figure_b(
        out,
        base,
    )

    results["C"] = figure_c(
        out,
        base,
        mA06,
    )

    results["D"] = figure_d(
        out,
        base,
    )

    results["E"] = figure_e(
        out,
        base,
    )

    print()
    print("=" * 60)
    print("FIGURE SUMMARY")
    print("=" * 60)

    for name, status in results.items():
        if status is True:
            print(f"[OK]      Figure {name}")
        elif status is False:
            print(f"[SKIPPED] Figure {name}")

    failed = [
        name
        for name, status in results.items()
        if status is None
    ]

    print()
    print(f"OUTPUT DIRECTORY: {out}")

    if args.strict and any(
        status is False
        for status in results.values()
    ):
        raise SystemExit(
            "Strict mode: one or more figures were skipped."
        )

    print("=" * 60)


if __name__ == "__main__":
    main()
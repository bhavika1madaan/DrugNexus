#!/usr/bin/env python3
"""
rec_01_candidates.py — hard symbolic next-line regimen candidate generation.

No learning is performed in this module. Candidate libraries are derived from
training-fold-only support, and every eligibility decision is auditable via a
reason string. The observed regimen at each decision point is always retained
in the final candidate set, even when a hard rule would otherwise exclude it;
such rows are flagged as forced observed overrides so downstream ranking remains
well-defined.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception as exc:  # pragma: no cover
    raise RuntimeError("scikit-learn with StratifiedGroupKFold is required") from exc


DEFAULT_SEED = 17
N_SPLITS = 5
TARGETED_EGFR = {"egfr-tki"}
TARGETED_ALK = {"alk-inhibitor"}


def norm(v) -> str:
    return "" if pd.isna(v) else str(v).strip()


def norm_class(v) -> str:
    return norm(v).lower()


def is_egfr_tki(regimen_class: str, regimen_name: str) -> bool:
    rc = norm_class(regimen_class)
    rn = norm(regimen_name).lower()
    return rc in TARGETED_EGFR or "egfr-tki" in rc or any(
        x in rn for x in ("afatinib", "erlotinib", "gefitinib", "osimertinib")
    )


def is_alk_inhibitor(regimen_class: str, regimen_name: str) -> bool:
    rc = norm_class(regimen_class)
    rn = norm(regimen_name).lower()
    return rc in TARGETED_ALK or "alk-inhibitor" in rc or rn in {
        "alectinib",
        "brigatinib",
        "ceritinib",
        "crizotinib",
    }


def valid_status(v: str) -> str:
    return norm(v).lower()


def binary_for_split(df: pd.DataFrame) -> np.ndarray:
    """Construct a stable stratification label without using future-fold data."""
    y = df["label_objective_response"].copy()
    y = y.where(y.notna(), df["label_disease_control"])
    y = y.fillna(0).astype(int)
    # StratifiedGroupKFold needs each class represented sufficiently often.
    if y.nunique() < 2:
        y[:] = np.arange(len(y)) % 2
    return y.to_numpy()


def fixed_group_folds(df: pd.DataFrame, seed: int) -> np.ndarray:
    X = np.zeros((len(df), 1), dtype=np.float32)
    y = binary_for_split(df)
    groups = df["patient_id"].astype(str).to_numpy()
    fold = np.full(len(df), -1, dtype=int)
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    for f, (_, test_idx) in enumerate(cv.split(X, y, groups)):
        fold[test_idx] = f
    if (fold < 0).any():
        raise RuntimeError("Some decision points were not assigned to a fold")
    return fold


def load_frame(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {
        "patient_id",
        "decision_line",
        "candidate_exact_regimen",
        "candidate_regimen_class",
        "egfr_status",
        "alk_status",
        "prior_egfr_tki_progressed",
        "prior_alk_inhibitor_progressed",
        "label_objective_response",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df["decision_line"] = pd.to_numeric(df["decision_line"], errors="coerce").astype(int)
    return df


def build_failed_history(df: pd.DataFrame) -> Dict[str, Dict[int, set]]:
    """Map patient -> prior decision line -> exact regimens that objectively failed."""
    out: Dict[str, Dict[int, set]] = defaultdict(lambda: defaultdict(set))
    for row in df.itertuples(index=False):
        y = getattr(row, "label_objective_response")
        if pd.notna(y) and float(y) == 0.0:
            out[str(row.patient_id)][int(row.decision_line)].add(norm(row.candidate_exact_regimen))
    return out


def regimen_library(train: pd.DataFrame, min_support: int) -> Dict[int, Dict[str, Tuple[str, int]]]:
    """Exact-regimen catalog with support computed solely from training rows."""
    lib: Dict[int, Dict[str, Tuple[str, int]]] = {}
    for line, g in train.groupby("decision_line"):
        counts = Counter(norm(x) for x in g["candidate_exact_regimen"] if norm(x))
        classes = (
            g.assign(_r=g["candidate_exact_regimen"].map(norm))
            .drop_duplicates("_r")
            .set_index("_r")["candidate_regimen_class"]
            .map(norm)
            .to_dict()
        )
        lib[int(line)] = {
            regimen: (classes.get(regimen, ""), int(cnt))
            for regimen, cnt in counts.items()
            if cnt >= min_support
        }
    return lib


def evaluate_rules(
    patient_row: pd.Series,
    regimen: str,
    regimen_class: str,
    line: int,
    train_line_classes: set,
    support: int,
    min_support: int,
    failed_exact: set,
) -> List[str]:
    reasons: List[str] = []

    if is_egfr_tki(regimen_class, regimen) and valid_status(patient_row.get("egfr_status")) != "positive":
        reasons.append(
            f"E1:EGFR-TKI requires egfr_status=positive (observed={norm(patient_row.get('egfr_status')) or 'missing'})"
        )

    if is_alk_inhibitor(regimen_class, regimen) and valid_status(patient_row.get("alk_status")) != "positive":
        reasons.append(
            f"E1:ALK-inhibitor requires alk_status=positive (observed={norm(patient_row.get('alk_status')) or 'missing'})"
        )

    if is_egfr_tki(regimen_class, regimen) and int(patient_row.get("prior_egfr_tki_progressed", 0) or 0) == 1:
        reasons.append("E2:patient already progressed on EGFR-TKI class")

    if is_alk_inhibitor(regimen_class, regimen) and int(patient_row.get("prior_alk_inhibitor_progressed", 0) or 0) == 1:
        reasons.append("E2:patient already progressed on ALK-inhibitor class")

    if regimen in failed_exact:
        reasons.append("E3:exact regimen previously failed by patient")

    if norm_class(regimen_class) not in {norm_class(x) for x in train_line_classes}:
        reasons.append(f"E4:regimen class not observed at decision_line={line} in training fold")

    if support < min_support:
        reasons.append(f"E5:training-fold support {support} < min_support {min_support}")

    return reasons


def main() -> None:
    ap = argparse.ArgumentParser(description="Hard symbolic next-line regimen candidate generation")
    ap.add_argument("--data", default=None, help="decision_points_nsclc.csv path")
    ap.add_argument("--out", default=None, help="output candidates.csv path")
    ap.add_argument("--min-support", type=int, default=5)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    root = Path(__file__).resolve().parent
    data_path = Path(args.data) if args.data else root / "decision_points_nsclc.csv"
    out_path = Path(args.out) if args.out else root / "candidates.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_frame(data_path)
    df = df.copy().reset_index(drop=True)
    df["fold"] = fixed_group_folds(df, args.seed)
    failed_history = build_failed_history(df)

    rows: List[dict] = []
    forced_count = 0
    rule_excluded_for_observed: List[Tuple[int, int, str]] = []

    for idx, patient_row in df.iterrows():
        line = int(patient_row["decision_line"])
        patient = str(patient_row["patient_id"])
        fold = int(patient_row["fold"])
        train = df[df["fold"] != fold]
        line_train = train[train["decision_line"] == line]
        lib_all = regimen_library(train, args.min_support)
        candidate_map = lib_all.get(line, {})

        # E4 is class-level and must be based on the training fold only.
        train_line_classes = set(line_train["candidate_regimen_class"].map(norm).dropna())
        failed_exact = set()
        for prior_line, regs in failed_history.get(patient, {}).items():
            if prior_line < line:
                failed_exact.update(regs)

        observed = norm(patient_row["candidate_exact_regimen"])
        observed_class = norm(patient_row["candidate_regimen_class"])

        # The observed regimen is retained even if it has insufficient support or fails a rule.
        # It is not included merely because it appears in the full dataset: support eligibility
        # for all other regimens is strictly training-fold-only.
        candidates = dict(candidate_map)
        if observed and observed not in candidates:
            candidates[observed] = (observed_class, 0)

        for regimen, (regimen_class, support) in sorted(candidates.items(), key=lambda kv: kv[0].lower()):
            reasons = evaluate_rules(
                patient_row,
                regimen,
                regimen_class,
                line,
                train_line_classes,
                support,
                args.min_support,
                failed_exact,
            )
            is_observed = regimen == observed
            rule_excluded = len(reasons) > 0
            forced = bool(is_observed and rule_excluded)
            final_eligible = bool(not rule_excluded or forced)

            if forced:
                forced_count += 1
                rule_excluded_for_observed.append((idx, line, observed))

            rows.append(
                {
                    "decision_point": idx,
                    "patient_id": patient,
                    "decision_line": line,
                    "fold": fold,
                    "candidate_regimen": regimen,
                    "candidate_regimen_class": regimen_class,
                    "train_support": int(support),
                    "eligible": int(final_eligible),
                    "exclusion_reasons": "; ".join(reasons),
                    "observed_regimen": int(is_observed),
                    "observed_regimen_forced_override": int(forced),
                }
            )

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)

    # Final candidate-set statistics count the post-rule candidate set. The observed regimen
    # override remains present by design, which keeps ranking evaluation defined.
    sizes = out.groupby("decision_point")["eligible"].sum().reindex(range(len(df)), fill_value=0)
    print(f"WROTE {out_path}")
    print(f"decision_points={len(df)} candidate_rows={len(out)}")
    print("candidate_set_size_distribution:")
    print(sizes.describe(percentiles=[0.10, 0.25, 0.50, 0.75, 0.90]).to_string())
    print(f"median_candidate_set_size={float(sizes.median()):.3f}")
    print(f"fraction_decision_points_le_3={float((sizes <= 3).mean()):.6f}")
    print(f"expected_reference_le_3=0.24")
    print(f"observed_regimen_forced_override_count={forced_count}")
    print(f"observed_regimen_forced_override_fraction={forced_count / max(1, len(df)):.6f}")

    if forced_count:
        print("NOTE: forced observed-regimen overrides are retained to keep downstream ranking evaluable.")

    # Additional audit table printed, not emitted, to avoid changing the requested output contract.
    by_line = out.groupby(["decision_line", "eligible"]).size().unstack(fill_value=0)
    print("eligible_rows_by_decision_line:")
    print(by_line.to_string())


if __name__ == "__main__":
    main()

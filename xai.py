"""
FedNS-DDI -- Explainable AI (XAI) utilities
==========================================

Shared, dependency-free explanation tools for the project's Stage-2 efficacy
models. Both efficacy models in this project are LINEAR-LOGISTIC:

  * app.py                      sklearn LogisticRegression (centralised demo)
  * mA_08_recommendation_v3.py  federated logistic model (FedAvg over clients)

For a linear model f(x) = b + w.x in log-odds space, the SHAP value of input
column j relative to a background distribution with mean mu is EXACTLY

        phi_j = w_j * (x_j - mu_j)

(interventional SHAP under feature independence -- what shap.LinearExplainer
computes). The values are additive by construction:

        logit(x) = [b + w.mu]  +  sum_j phi_j
                   base value      contributions

So no sampling, no approximation and no extra library (no `shap`/`lime`) is
needed, and every explanation can be checked numerically (see
`additivity_error`).

One-hot / scaled columns are mapped back to the ORIGINAL clinical feature
(e.g. all `histology_*` dummies -> "Histology"), and their SHAP values are
summed. For a linear model, the SHAP value of a feature group equals the sum of
its members, so grouping is exact too.

WHAT THESE EXPLANATIONS ARE -- AND ARE NOT
------------------------------------------
They explain what the MODEL does with its inputs. They are not causal effects
and not clinical evidence: "Histology raised the score" means the model's
weights push the prediction up for this histology, given the registry it was
trained on (cross-validated AUROC ~0.58, i.e. weak separation). Treat them as a
transparency / audit tool, not as reasons to prefer a treatment.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DRUG_PREFIX = "cand_drug__"
ABSENT_DRUGS_LABEL = "Drugs NOT in this regimen (vs. average regimen)"

# Human-readable names for the raw columns used by app.py and the v3 pipeline.
FEATURE_LABELS: Dict[str, str] = {
    "stage_initial": "Stage at diagnosis",
    "histology": "Histology",
    "egfr_status": "EGFR status",
    "alk_status": "ALK status",
    "smoking": "Smoking history",
    "gender": "Gender",
    "age_group": "Age group",
    "comorbidity_any": "Any comorbidity",
    "decision_line": "Treatment line",
    "candidate_regimen_class": "Regimen class",
    "candidate_exact_regimen": "Exact regimen",
    "prior_last_code": "Response on previous line",
    "prior_egfr_tki_exposed": "Prior EGFR-TKI exposure",
    "prior_alk_inhibitor_exposed": "Prior ALK-inhibitor exposure",
    "prior_platinum_exposed": "Prior platinum exposure",
    "prior_io_exposed": "Prior immunotherapy exposure",
    "n_prior_lines": "Number of prior lines",
    "n_prior_distinct_drugs": "Number of distinct prior drugs",
    "prior_any_progression": "Any prior progression",
    "prior_best_was_response": "Best prior response was a response",
    "pdl1_value": "PD-L1 value",
    "int_histology_regimen": "Histology x regimen class",
    "int_egfr_tki_match": "EGFR+ patient x EGFR-TKI regimen",
    "int_alk_inhibitor_match": "ALK+ patient x ALK-inhibitor regimen",
    "int_prior_platinum": "Prior platinum x platinum-doublet",
    "int_prior_io": "Prior immunotherapy x IO regimen",
    "int_class_x_line": "Regimen class x treatment line",
    "int_class_x_prior_io": "Regimen class x prior immunotherapy",
    "int_class_x_pdl1": "Regimen class x PD-L1 band",
    "int_class_x_egfr": "Regimen class x EGFR status",
}


def pretty_feature(name: str) -> str:
    if name.startswith(DRUG_PREFIX):
        return f"Drug: {name[len(DRUG_PREFIX):]}"
    return FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


# ============================================================================
# Column map: transformed column -> (source feature, category or None)
# ============================================================================
def _final_step(trans):
    return trans.steps[-1][1] if isinstance(trans, Pipeline) else trans


def column_map(pre: ColumnTransformer) -> List[Tuple[str, Optional[str]]]:
    """For every output column of a FITTED ColumnTransformer, return the raw
    source feature and (for one-hot columns) the category it encodes.

    Built from the fitted encoders themselves (not by parsing names), so it is
    exact even when feature names contain underscores.
    """
    out: List[Tuple[str, Optional[str]]] = []
    for name, trans, cols in pre.transformers_:
        if isinstance(trans, str) and trans == "drop":
            continue
        cols = list(cols) if not isinstance(cols, str) else [cols]
        if isinstance(trans, str) and trans == "passthrough":
            out.extend((c, None) for c in cols)
            continue
        last = _final_step(trans)
        if isinstance(last, OneHotEncoder):
            if getattr(last, "drop_idx_", None) is not None and any(
                d is not None for d in last.drop_idx_
            ):
                raise NotImplementedError("OneHotEncoder(drop=...) is not supported")
            for c, cats in zip(cols, last.categories_):
                out.extend((c, str(cat)) for cat in cats)
        else:
            out.extend((c, None) for c in cols)
    return out


def to_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)


# ============================================================================
# Linear model wrapper
# ============================================================================
@dataclass
class LinearExplainer:
    """Exact SHAP explainer for (preprocessor -> linear logit) models.

    pre        fitted ColumnTransformer
    feature_cols  raw columns, in the order `pre` expects
    w, b       logit weights over pre's output columns, and intercept
    background transformed background matrix (usually the training rows);
               only its column means are kept.
    """

    pre: ColumnTransformer
    feature_cols: List[str]
    w: np.ndarray
    b: float
    background: np.ndarray

    def __post_init__(self):
        self.w = np.asarray(self.w, dtype=float).ravel()
        self.mu = to_dense(self.background).mean(axis=0)
        self.cmap = column_map(self.pre)
        if len(self.cmap) != len(self.w) or len(self.mu) != len(self.w):
            raise ValueError(
                f"Column map ({len(self.cmap)}), weights ({len(self.w)}) and "
                f"background ({len(self.mu)}) disagree in width"
            )
        self.sources = np.array([s for s, _ in self.cmap], dtype=object)
        self.groups = list(dict.fromkeys(self.sources.tolist()))
        gi = {g: i for i, g in enumerate(self.groups)}
        # d x G indicator matrix used to sum one-hot columns back into features.
        self.G = np.zeros((len(self.w), len(self.groups)))
        for j, s in enumerate(self.sources):
            self.G[j, gi[s]] = 1.0
        self.base_logit = float(self.b + self.w @ self.mu)

    @classmethod
    def from_sklearn_pipeline(cls, pipe: Pipeline, X_background_raw: pd.DataFrame,
                              pre_step: str = "pre", clf_step: str = "clf"):
        pre = pipe.named_steps[pre_step]
        clf = pipe.named_steps[clf_step]
        if clf.coef_.shape[0] != 1:
            raise ValueError("Only binary logistic models are supported")
        cols = list(X_background_raw.columns)
        return cls(pre, cols, clf.coef_[0], float(clf.intercept_[0]),
                   to_dense(pre.transform(X_background_raw[cols])))

    # ---- core ---------------------------------------------------------------
    def transform(self, X_raw: pd.DataFrame) -> np.ndarray:
        return to_dense(self.pre.transform(X_raw[self.feature_cols]))

    def logit(self, Xt: np.ndarray) -> np.ndarray:
        return Xt @ self.w + self.b

    def column_shap(self, Xt: np.ndarray) -> np.ndarray:
        """n x d exact SHAP values in log-odds, one per transformed column."""
        return (np.atleast_2d(Xt) - self.mu) * self.w

    def feature_shap(self, Xt: np.ndarray) -> pd.DataFrame:
        """n x G SHAP values grouped by raw feature."""
        return pd.DataFrame(self.column_shap(Xt) @ self.G, columns=self.groups)

    def additivity_error(self, Xt: np.ndarray) -> float:
        """max |base + sum(phi) - logit|: should be ~1e-12. A sanity check that
        the explanation reproduces the model's actual output exactly."""
        phi = self.column_shap(Xt)
        return float(np.max(np.abs(self.base_logit + phi.sum(axis=1) - self.logit(np.atleast_2d(Xt)))))

    # ---- local explanation --------------------------------------------------
    def explain(self, X_raw_row: pd.DataFrame, group_absent_drugs: bool = True) -> "Explanation":
        """Explain a single prediction.

        With group_absent_drugs=True, the many drug indicator columns whose value
        is 0 (drugs NOT in the candidate regimen) are summed into one line so the
        explanation stays readable; drugs IN the regimen are listed individually.
        """
        row = X_raw_row.iloc[[0]]
        Xt = self.transform(row)
        per_feat = self.feature_shap(Xt).iloc[0]
        raw = row.iloc[0]
        items = []
        absent_total = 0.0
        for feat, phi in per_feat.items():
            val = raw.get(feat, np.nan)
            if feat.startswith(DRUG_PREFIX):
                present = pd.notna(val) and float(val) > 0
                if group_absent_drugs and not present:
                    absent_total += float(phi)
                    continue
                items.append((pretty_feature(feat), "in regimen" if present else "not in regimen", float(phi), feat))
            else:
                items.append((pretty_feature(feat), _fmt_value(val), float(phi), feat))
        if group_absent_drugs and absent_total != 0.0:
            items.append((ABSENT_DRUGS_LABEL, "", absent_total, "__absent_drugs__"))
        df = pd.DataFrame(items, columns=["feature", "value", "contribution", "raw_feature"])
        df = df.reindex(df.contribution.abs().sort_values(ascending=False).index).reset_index(drop=True)
        logit = float(self.logit(Xt)[0])
        return Explanation(df, self.base_logit, logit, self.additivity_error(Xt))

    # ---- global explanation -------------------------------------------------
    def global_importance(self, Xt: np.ndarray) -> pd.DataFrame:
        """Mean |SHAP| per raw feature over the rows of Xt (log-odds), plus the
        mean signed value. This is the standard SHAP global importance."""
        phi = self.feature_shap(Xt)
        out = pd.DataFrame({
            "raw_feature": phi.columns,
            "feature": [pretty_feature(c) for c in phi.columns],
            "mean_abs_shap": phi.abs().mean().to_numpy(),
            "mean_shap": phi.mean().to_numpy(),
        })
        return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    def category_effects(self, raw_feature: str) -> pd.DataFrame:
        """For a one-hot feature: the log-odds shift of each category relative to
        the background average. Useful for 'what has the model learned about X'."""
        rows = []
        for j, (s, cat) in enumerate(self.cmap):
            if s == raw_feature and cat is not None:
                idx = [k for k, (s2, _) in enumerate(self.cmap) if s2 == raw_feature]
                x = np.zeros(len(idx)); x[idx.index(j)] = 1.0
                rows.append((cat, float(self.w[idx] @ (x - self.mu[idx]))))
        return pd.DataFrame(rows, columns=["category", "log_odds_shift"]).sort_values(
            "log_odds_shift", ascending=False).reset_index(drop=True)


def _fmt_value(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "missing"
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


# ============================================================================
# Explanation object + plain-language rendering
# ============================================================================
@dataclass
class Explanation:
    table: pd.DataFrame        # feature, value, contribution (log-odds), raw_feature
    base_logit: float
    logit: float
    additivity_error: float

    @property
    def base_prob(self) -> float:
        return float(sigmoid(self.base_logit))

    @property
    def prob(self) -> float:
        return float(sigmoid(self.logit))

    def top(self, k: int = 5, sign: Optional[int] = None) -> pd.DataFrame:
        t = self.table
        if sign == 1:
            t = t[t.contribution > 0]
        elif sign == -1:
            t = t[t.contribution < 0]
        return t.head(k)

    def drivers_string(self, k: int = 3, sign: int = 1) -> str:
        t = self.top(k, sign)
        return "; ".join(
            f"{r.feature}{'=' + r.value if r.value else ''} ({r.contribution:+.3f})"
            for r in t.itertuples()
        )

    def narrative(self, k: int = 3, min_abs: float = 0.01) -> str:
        """A short plain-English summary of the explanation."""
        def phrase(r):
            v = f" = {r.value}" if r.value else ""
            return f"**{r.feature}{v}** ({r.contribution:+.2f})"

        up = [phrase(r) for r in self.top(k, 1).itertuples() if abs(r.contribution) >= min_abs]
        down = [phrase(r) for r in self.top(k, -1).itertuples() if abs(r.contribution) >= min_abs]
        s = (f"Starting from the model's average predicted response probability of "
             f"**{self.base_prob:.0%}**, this prediction ends at **{self.prob:.0%}**.")
        if up:
            s += " Pushed it up most: " + ", ".join(up) + "."
        if down:
            s += " Pushed it down most: " + ", ".join(down) + "."
        if not up and not down:
            s += " No single factor moved it noticeably."
        s += " (Values are log-odds contributions; they add up exactly to the prediction.)"
        return s


def compare(a: Explanation, b: Explanation, k: int = 5) -> pd.DataFrame:
    """Why does candidate A score higher than candidate B? Returns the features
    whose contribution differs most between the two (A minus B, log-odds).
    Base values cancel, so these differences sum exactly to logit(A)-logit(B).

    Pass explanations made with explain(..., group_absent_drugs=False) so every
    drug is attributed consistently; drugs in NEITHER regimen are then summed
    into a single line here."""
    for e in (a, b):
        if (e.table.raw_feature == "__absent_drugs__").any():
            raise ValueError("compare() needs explain(..., group_absent_drugs=False)")
    ta = a.table.set_index("raw_feature")
    tb = b.table.set_index("raw_feature")
    idx = ta.index.union(tb.index)
    d = pd.DataFrame({
        "feature": [pretty_feature(f) for f in idx],
        "value_A": ta["value"].reindex(idx).fillna("").to_numpy(),
        "value_B": tb["value"].reindex(idx).fillna("").to_numpy(),
        "difference": (ta["contribution"].reindex(idx).fillna(0)
                       - tb["contribution"].reindex(idx).fillna(0)).to_numpy(),
    })
    neither = (d.value_A == "not in regimen") & (d.value_B == "not in regimen")
    if neither.any():
        rest = pd.DataFrame([{"feature": "Drugs in neither regimen", "value_A": "", "value_B": "",
                              "difference": d.loc[neither, "difference"].sum()}])
        d = pd.concat([d[~neither], rest], ignore_index=True)
    d = d[d.difference.abs() > 1e-9]
    return d.reindex(d.difference.abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


# ============================================================================
# What-if (counterfactual sensitivity)
# ============================================================================
def what_if(predict_fn: Callable[[dict], float], ctx: dict,
            options: Dict[str, Sequence]) -> pd.DataFrame:
    """Change ONE patient attribute at a time and report how the predicted
    probability moves. `predict_fn(ctx) -> prob`. This is model sensitivity,
    not a causal counterfactual (e.g. a patient's histology cannot change)."""
    base = predict_fn(ctx)
    rows = []
    for feat, values in options.items():
        for v in values:
            if v == ctx.get(feat):
                continue
            p = predict_fn({**ctx, feat: v})
            rows.append({"feature": pretty_feature(feat), "current": _fmt_value(ctx.get(feat)),
                         "changed_to": _fmt_value(v), "new_prob": p, "change": p - base})
    out = pd.DataFrame(rows, columns=["feature", "current", "changed_to", "new_prob", "change"])
    return out.reindex(out.change.abs().sort_values(ascending=False).index).reset_index(drop=True)


# ============================================================================
# Tree-ensemble wrapper (v5 federated XGBoost)
# ============================================================================
class TreeExplainer(LinearExplainer):
    """Exact TreeSHAP explainer for (preprocessor -> XGBoost margin) models.

    Same interface as LinearExplainer, so app.py, explain_chat.py and the
    compare / what-if helpers work unchanged. `boosters` and `weights` describe
    the federated model: the global margin is sum_i weights[i] * margin_i(x)
    (bagging = client-size-weighted average of per-hospital boosters). TreeSHAP
    is linear in the margin, so the model's exact SHAP values are the same
    weighted sum of each booster's exact TreeSHAP values (xgboost pred_contribs).
    Unlike the linear case, a feature's contribution can depend on the patient's
    other features (the trees model interactions).
    """

    def __init__(self, pre, feature_cols, boosters, weights, background):
        import xgboost as xgb
        self._xgb = xgb
        self.pre, self.feature_cols = pre, list(feature_cols)
        self.boosters, self.weights = list(boosters), np.asarray(weights, dtype=float)
        self.background = background
        self.cmap = column_map(pre)
        d = len(self.cmap)
        self.sources = np.array([s for s, _ in self.cmap], dtype=object)
        self.groups = list(dict.fromkeys(self.sources.tolist()))
        gi = {g: i for i, g in enumerate(self.groups)}
        self.G = np.zeros((d, len(self.groups)))
        for j, s in enumerate(self.sources):
            self.G[j, gi[s]] = 1.0
        bg = to_dense(background)[:1]
        contrib = self._contribs(bg)
        if contrib.shape[1] != d + 1:
            raise ValueError(f"Column map ({d}) and model width ({contrib.shape[1] - 1}) disagree")
        self.base_logit = float(contrib[0, -1])       # expected margin (constant bias column)
        self.w = None                                 # no linear weights for trees

    def _contribs(self, Xt):
        dm = self._xgb.DMatrix(np.atleast_2d(np.asarray(Xt, dtype=np.float32)))
        return sum(w * b.predict(dm, pred_contribs=True) for w, b in zip(self.weights, self.boosters))

    def logit(self, Xt):
        dm = self._xgb.DMatrix(np.atleast_2d(np.asarray(Xt, dtype=np.float32)))
        return sum(w * b.predict(dm, output_margin=True) for w, b in zip(self.weights, self.boosters))

    def column_shap(self, Xt):
        return self._contribs(Xt)[:, :-1]

    def additivity_error(self, Xt):
        c = self._contribs(Xt)
        return float(np.max(np.abs(c.sum(axis=1) - self.logit(Xt))))

    def category_effects(self, raw_feature: str) -> pd.DataFrame:
        """Average TreeSHAP contribution of `raw_feature` among background rows in each
        category (log-odds). With trees the effect varies by patient; this is the mean."""
        Xb = to_dense(self.background)
        phi = self.feature_shap(Xb)[raw_feature].to_numpy() if raw_feature in self.groups else None
        cats = [(j, c) for j, (s, c) in enumerate(self.cmap) if s == raw_feature and c is not None]
        rows = []
        for j, c in cats:
            on = Xb[:, j] > 0.5
            if phi is not None and on.any():
                rows.append((c, float(phi[on].mean())))
        return pd.DataFrame(rows, columns=["category", "log_odds_shift"]).sort_values(
            "log_odds_shift", ascending=False).reset_index(drop=True)

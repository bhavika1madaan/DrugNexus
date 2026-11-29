#!/usr/bin/env python3
"""
mA_07_clinical_layer_corrected.py — annotation-only clinical interaction layer.

This corrected evaluation keeps the original model, checkpoint, calibration
fold, threshold-selection procedure, and annotation logic. It adds separate
patient-occurrence and unique-pair summaries, an exposure-frequency-weighted
co-prescription reference, and a degree-preserving DDI-edge permutation null.

This module appends observed and model-predicted DDI annotations to every
decision point. It does not modify, recalibrate, renormalise, or reorder any
upstream prediction or probability.

Inputs (project-root relative):
  data/decision_points_nsclc.csv
  kg_frozen/ddi_edges.csv
  kg_frozen/kg_triples.csv
  kg_frozen/entity_types.csv
  mA_05_global.pt

Outputs (separate from the original M07 outputs):
  regimen_annotations_corrected.csv
  coverage_vs_null_corrected.csv
  predicted_pairs_unique_corrected.csv

Predicted interactions are exploratory model annotations, not clinically
validated warnings or treatment recommendations.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_ROOT = ROOT


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pair_key(a: str, b: str) -> Tuple[str, str]:
    a, b = str(a), str(b)
    return (a, b) if a <= b else (b, a)


class RotatE:
    def __init__(self, ent_state: torch.Tensor, rel_state: torch.Tensor,
                 dim: int = 32, gamma: float = 6.0):
        self.ent = ent_state
        self.rel_phase = rel_state
        self.dim = dim
        self.gamma = gamma

    def score(self, h: torch.Tensor, r: torch.Tensor,
              t: torch.Tensor) -> torch.Tensor:
        he = self.ent[h]
        te = self.ent[t]
        ph = self.rel_phase[r]
        hr, hi = he[..., :self.dim], he[..., self.dim:]
        tr, ti = te[..., :self.dim], te[..., self.dim:]
        rc, rs = torch.cos(ph), torch.sin(ph)
        rr = hr * rc - hi * rs
        ri = hr * rs + hi * rc
        return self.gamma - torch.sqrt(
            (rr - tr).pow(2) + (ri - ti).pow(2) + 1e-9
        ).sum(-1)


def load_bundle(root: str, model_path: str):
    root = os.path.abspath(root)
    if not os.path.isabs(model_path):
        model_path = os.path.join(root, model_path)

    paths = {
        "decision_points": os.path.join(root, "data", "decision_points_nsclc.csv"),
        "ddi_edges": os.path.join(root, "kg_frozen", "ddi_edges.csv"),
        "kg_triples": os.path.join(root, "kg_frozen", "kg_triples.csv"),
        "entity_types": os.path.join(root, "kg_frozen", "entity_types.csv"),
    }
    missing = [f"{k}: {v}" for k, v in paths.items()
               if not os.path.isfile(v)]
    if not os.path.isfile(model_path):
        missing.append(f"model checkpoint: {model_path}")
    if missing:
        raise FileNotFoundError(
            "Required mA_07 inputs were not found:\n" + "\n".join(missing)
        )

    decision = pd.read_csv(paths["decision_points"])
    ddi = pd.read_csv(paths["ddi_edges"])
    kg = pd.read_csv(paths["kg_triples"])
    entity_types = pd.read_csv(paths["entity_types"])
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)

    required_ddi = {"src", "rel", "dst", "interaction_type", "direction",
                    "drugA", "drugB"}
    if not required_ddi.issubset(ddi.columns):
        raise ValueError(f"ddi_edges.csv missing columns: {sorted(required_ddi - set(ddi.columns))}")
    if not {"src", "rel", "dst"}.issubset(kg.columns):
        raise ValueError("kg_triples.csv must contain src, rel, dst.")
    if not {"entity", "entity_type"}.issubset(entity_types.columns):
        raise ValueError("entity_types.csv must contain entity, entity_type.")
    if not {"entity_names", "relation_names", "drug_ids", "model_state"}.issubset(ckpt):
        raise ValueError("Checkpoint is missing required model/entity metadata.")

    return decision, ddi, kg, entity_types, ckpt


def build_name_id_maps(ddi: pd.DataFrame, checkpoint_drug_ids: Sequence[str]):
    """
    Build an exact name↔DrugBank-ID mapping from the paired drugA/src and
    drugB/dst columns. Conflicting mappings fail loudly rather than guessing.
    """
    allowed = set(map(str, checkpoint_drug_ids))
    candidates: Dict[str, set] = defaultdict(set)
    id_to_names: Dict[str, set] = defaultdict(set)

    for r in ddi.itertuples(index=False):
        pairs = [(str(r.drugA).strip(), str(r.src).strip()),
                 (str(r.drugB).strip(), str(r.dst).strip())]
        for name, drug_id in pairs:
            if name and drug_id in allowed:
                candidates[name].add(drug_id)
                id_to_names[drug_id].add(name)

    conflicts = {name: sorted(ids) for name, ids in candidates.items()
                 if len(ids) > 1}
    if conflicts:
        sample = list(conflicts.items())[:10]
        raise ValueError(
            "Drug-name to DrugBank-ID mapping is ambiguous. "
            f"Examples: {sample}"
        )

    name_to_id = {name: next(iter(ids)) for name, ids in candidates.items()
                  if len(ids) == 1}
    id_to_name = {drug_id: sorted(names)[0]
                  for drug_id, names in id_to_names.items() if names}
    return name_to_id, id_to_name


def parse_set_field(value) -> List[str]:
    if pd.isna(value) or str(value).strip() == "":
        return []
    return [x.strip() for x in str(value).split("|") if x.strip()]


def regimen_drugs(row: pd.Series) -> Tuple[List[str], List[str]]:
    candidates = []
    for col in row.index:
        if col.startswith("cand_drug__"):
            try:
                present = float(row[col]) == 1.0
            except (TypeError, ValueError):
                present = False
            if present:
                candidates.append(col.split("__", 1)[1])
    prior = parse_set_field(row.get("prior_drug_set", ""))
    return candidates, prior


def reproduce_mA05_fold(ddi: pd.DataFrame, seed: int,
                        n_folds: int, heldout_fold: int):
    """
    Exact equivalent of mA_01_eval_baselines.make_folds(), called by mA_05:
      keys = sorted unique unordered (src, dst) DrugBank-ID pairs
      rng = default_rng(seed)
      perm = rng.permutation(...)
      fold = permutation position modulo n_folds

    Fold assignment is pair-level, so all typed relations for a drug pair
    stay in the same fold.
    """
    keys = [pair_key(a, b) for a, b in zip(ddi.src.astype(str),
                                          ddi.dst.astype(str))]
    unique_pairs = sorted(set(keys))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_pairs))
    fold_map = {unique_pairs[p]: i % n_folds
                for i, p in enumerate(perm)}
    heldout = [p for p in unique_pairs
               if fold_map[p] == heldout_fold]
    return unique_pairs, heldout, fold_map


def calibrate_threshold(model: RotatE, drug_ids: Sequence[str],
                        drug_to_idx: Dict[str, int], ddi: pd.DataFrame,
                        rels: Sequence[str], seed: int,
                        target_precision: float, n_folds: int = 5,
                        heldout_fold: int = 0, n_negative: int = 20):
    """
    Calibrate on the exact held-out pair fold used by mA_05. Negative pairs
    are sampled only from pairs absent from the complete observed DDI graph.
    Only ddi_* relation channels are scored for this DDI-specific threshold.
    """
    unique_pairs, heldout_all, _ = reproduce_mA05_fold(
        ddi, seed, n_folds, heldout_fold
    )
    drug_set = set(map(str, drug_ids))
    observed_pairs = {p for p in unique_pairs
                      if p[0] in drug_set and p[1] in drug_set}
    heldout = [p for p in heldout_all
               if p[0] in drug_to_idx and p[1] in drug_to_idx]

    rng = np.random.default_rng(seed)
    all_pairs = list(combinations(sorted(drug_set), 2))
    negatives_pool = [p for p in all_pairs if p not in observed_pairs]
    rng.shuffle(negatives_pool)

    nneg = min(len(negatives_pool),
               max(200, len(heldout) * n_negative))
    negatives = negatives_pool[:nneg]

    ddi_relations = [r for r in rels if str(r).startswith("ddi_")]
    if not ddi_relations:
        raise ValueError("Checkpoint has no ddi_* relation channels.")
    rel_indices = torch.tensor([list(rels).index(r)
                                for r in ddi_relations], dtype=torch.long)

    rows = []
    with torch.no_grad():
        for label, pairs in ((1, heldout), (0, negatives)):
            for a, b in pairs:
                h = torch.full((len(rel_indices),), drug_to_idx[a],
                               dtype=torch.long)
                t = torch.full((len(rel_indices),), drug_to_idx[b],
                               dtype=torch.long)
                scores = model.score(h, rel_indices, t)
                rows.append({
                    "drug_a_id": a,
                    "drug_b_id": b,
                    "label": label,
                    "score": float(scores.max().item()),
                })

    cal = pd.DataFrame(rows)
    if cal.empty or not (cal.label == 1).any():
        raise RuntimeError(
            "Calibration set has no held-out positive pairs in the checkpoint "
            "drug universe. Check the checkpoint/data version and fold seed."
        )

    thresholds = np.sort(cal.score.unique())[::-1]
    best_t = float(thresholds[-1])
    best_recall = -1.0
    best_precision = -1.0

    for threshold in thresholds:
        predicted = cal.score >= threshold
        n_pred = int(predicted.sum())
        if not n_pred:
            continue
        tp = int(((cal.label == 1) & predicted).sum())
        precision = tp / n_pred
        recall = tp / max(1, int((cal.label == 1).sum()))
        if precision >= target_precision and recall > best_recall:
            best_recall = recall
            best_precision = precision
            best_t = float(threshold)

    if best_recall < 0:
        candidates = []
        for threshold in thresholds:
            predicted = cal.score >= threshold
            n_pred = int(predicted.sum())
            if not n_pred:
                continue
            tp = int(((cal.label == 1) & predicted).sum())
            if tp == 0:
                continue
            precision = tp / n_pred
            recall = tp / max(1, int((cal.label == 1).sum()))
            candidates.append((precision, recall, float(threshold)))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best_precision, best_recall, best_t = candidates[0]
        else:
            best_t = float(cal.loc[cal.label.eq(1), "score"].max())

    # Hard validation: observed DDI pairs must never be calibration negatives.
    negative_pairs = set(zip(
        cal.loc[cal.label.eq(0), "drug_a_id"],
        cal.loc[cal.label.eq(0), "drug_b_id"]
    ))
    overlap = negative_pairs & observed_pairs
    if overlap:
        raise AssertionError(
            f"{len(overlap)} observed DDI pairs leaked into calibration negatives."
        )

    return best_t, cal, {
        "n_observed_pairs_in_checkpoint_universe": len(observed_pairs),
        "n_heldout_positive_pairs": len(heldout),
        "n_calibration_negative_pairs": len(negatives),
        "ddi_relation_channels": "|".join(ddi_relations),
        "fold_seed": seed,
        "n_folds": n_folds,
        "heldout_fold": heldout_fold,
    }


def build_prediction_index(model: RotatE, drug_ids: Sequence[str],
                           drug_to_idx: Dict[str, int],
                           rels: Sequence[str]) -> Dict[Tuple[str, str], dict]:
    """Score every unordered pair and retain its strongest DDI relation."""
    ddi_relations = [r for r in rels if str(r).startswith("ddi_")]
    rel_indices = torch.tensor([list(rels).index(r)
                                for r in ddi_relations], dtype=torch.long)
    out = {}
    with torch.no_grad():
        for a, b in combinations(sorted(drug_ids), 2):
            h = torch.full((len(rel_indices),), drug_to_idx[a],
                           dtype=torch.long)
            t = torch.full((len(rel_indices),), drug_to_idx[b],
                           dtype=torch.long)
            scores = model.score(h, rel_indices, t)
            j = int(torch.argmax(scores).item())
            out[(a, b)] = {
                "score": float(scores[j].item()),
                "relation": ddi_relations[j],
            }
    return out


def type_direction_from_relation(rel: str) -> Tuple[str, str]:
    # Current KG relation names encode interaction type, not direction.
    name = str(rel)
    if name.startswith("ddi_"):
        return name[len("ddi_"):], "unknown"
    return name, "unknown"


def summarize_observed(records: Sequence[dict]):
    types = Counter(r["interaction_type"] for r in records)
    directions = Counter(r["direction"] for r in records)
    return (json.dumps(dict(sorted(types.items())), sort_keys=True),
            json.dumps(dict(sorted(directions.items())), sort_keys=True))


def observed_index(ddi: pd.DataFrame, allowed_drugs: set):
    by_pair: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in ddi.itertuples(index=False):
        a, b = str(r.src), str(r.dst)
        if a not in allowed_drugs or b not in allowed_drugs:
            continue
        by_pair[pair_key(a, b)].append({
            "interaction_type": str(r.interaction_type),
            "direction": str(r.direction),
            "src": a,
            "dst": b,
        })
    return by_pair


def annotate(decision: pd.DataFrame, ddi: pd.DataFrame,
             name_to_id: Dict[str, str], pred_index: dict,
             threshold: float, co_rx_pairs: set,
             checkpoint_drugs: set):
    obs_idx = observed_index(ddi, checkpoint_drugs)
    rows = []
    predicted_unobserved = []
    unresolved = Counter()

    for decision_index, row in decision.iterrows():
        candidates, prior = regimen_drugs(row)
        pair_scope = []
        pair_scope.extend((a, b, "candidate-candidate")
                          for a, b in combinations(sorted(set(candidates)), 2))
        pair_scope.extend(
            (c, p, "candidate-prior")
            for c in sorted(set(candidates))
            for p in sorted(set(prior)) if c != p
        )

        observed_records = []
        predicted_records = []
        checked_id_pairs = []

        for a_name, b_name, scope in pair_scope:
            a_id = name_to_id.get(a_name)
            b_id = name_to_id.get(b_name)
            if (a_id is None or b_id is None or
                    a_id not in checkpoint_drugs or
                    b_id not in checkpoint_drugs):
                if a_id is None:
                    unresolved[a_name] += 1
                if b_id is None:
                    unresolved[b_name] += 1
                continue

            pair_id = pair_key(a_id, b_id)
            checked_id_pairs.append(pair_id)
            observed = obs_idx.get(pair_id, [])

            if observed:
                for record in observed:
                    item = dict(record)
                    item.update({
                        "drug_a": a_name,
                        "drug_b": b_name,
                        "drug_a_id": a_id,
                        "drug_b_id": b_id,
                        "scope": scope,
                    })
                    observed_records.append(item)
                continue

            prediction = pred_index.get(pair_id)
            if prediction and prediction["score"] >= threshold:
                interaction_type, direction = type_direction_from_relation(
                    prediction["relation"]
                )
                item = {
                    "drug_a": a_name,
                    "drug_b": b_name,
                    "drug_a_id": a_id,
                    "drug_b_id": b_id,
                    "pair_id": pair_id,
                    "scope": scope,
                    "score": prediction["score"],
                    "relation": prediction["relation"],
                    "interaction_type": interaction_type,
                    "direction": direction,
                    "co_prescribed": pair_id in co_rx_pairs,
                }
                predicted_records.append(item)
                predicted_unobserved.append(item)

        observed_types, observed_directions = summarize_observed(
            observed_records
        )
        predicted_types, predicted_directions = summarize_observed(
            predicted_records
        )
        unique_observed_pairs = {
            pair_key(x["src"], x["dst"]) for x in observed_records
        }
        coverage_denominator = max(1, len(pair_scope))
        rows.append({
            "decision_index": decision_index,
            "patient_id": row.get("patient_id"),
            "decision_line": row.get("decision_line"),
            "candidate_exact_regimen": row.get("candidate_exact_regimen"),
            "candidate_drugs": "|".join(candidates),
            "prior_drugs": "|".join(prior),
            "n_pairs_checked": len(pair_scope),
            "n_pairs_mappable_to_checkpoint": len(checked_id_pairs),
            "n_observed_interactions": len(observed_records),
            "observed_pair_coverage": (
                len(unique_observed_pairs) / coverage_denominator
            ),
            "observed_types_json": observed_types,
            "observed_directions_json": observed_directions,
            "predicted_threshold": float(threshold),
            "n_predicted_unobserved": len(predicted_records),
            "predicted_types_json": predicted_types,
            "predicted_directions_json": predicted_directions,
            "predicted_unobserved_json": json.dumps(
                predicted_records, sort_keys=True
            ),
            "n_total_tagged": len(observed_records) + len(predicted_records),
        })

    return pd.DataFrame(rows), predicted_unobserved, unresolved


def degree_preserving_rewire(edges: set, rng: np.random.Generator,
                            target_swaps: int) -> Tuple[set, int, int]:
    """Randomise a simple undirected graph using double-edge swaps.

    Every accepted swap preserves each drug node's degree and the total edge
    count. Self-loops and duplicate edges are rejected.
    """
    current = set(edges)
    edge_list = list(current)
    if len(edge_list) < 2:
        return current, 0, 0

    accepted = 0
    attempts = 0
    max_attempts = max(1000, target_swaps * 20)

    while accepted < target_swaps and attempts < max_attempts:
        attempts += 1
        i, j = rng.choice(len(edge_list), size=2, replace=False)
        a, b = edge_list[int(i)]
        c, d = edge_list[int(j)]
        if len({a, b, c, d}) < 4:
            continue

        # Randomly choose one of the two valid cross-wiring patterns.
        if rng.integers(0, 2) == 0:
            new1, new2 = pair_key(a, d), pair_key(c, b)
        else:
            new1, new2 = pair_key(a, c), pair_key(b, d)

        old1, old2 = edge_list[int(i)], edge_list[int(j)]
        if new1 == new2 or new1 in current or new2 in current:
            continue

        current.remove(old1)
        current.remove(old2)
        current.add(new1)
        current.add(new2)
        edge_list[int(i)] = new1
        edge_list[int(j)] = new2
        accepted += 1

    return current, accepted, attempts


def _regimen_pair_ids(ann: pd.DataFrame, name_to_id: Dict[str, str],
                      checkpoint_drugs: set) -> List[set]:
    """Return unique, mappable unordered drug pairs for each decision point."""
    regimen_pairs = []
    for _, row in ann.iterrows():
        candidates = [x for x in str(row["candidate_drugs"]).split("|") if x]
        prior = [x for x in str(row["prior_drugs"]).split("|") if x]
        named_pairs = (
            list(combinations(sorted(set(candidates)), 2)) +
            [(c, p) for c in sorted(set(candidates))
             for p in sorted(set(prior)) if c != p]
        )
        ids = {
            pair_key(name_to_id[a], name_to_id[b])
            for a, b in named_pairs
            if a in name_to_id and b in name_to_id
            and name_to_id[a] in checkpoint_drugs
            and name_to_id[b] in checkpoint_drugs
        }
        regimen_pairs.append(ids)
    return regimen_pairs


def permutation_null(ann: pd.DataFrame, ddi: pd.DataFrame,
                     name_to_id: Dict[str, str], checkpoint_drugs: set,
                     n_perm: int, seed: int, swap_multiplier: int):
    """Degree-preserving edge-swap null with the observed regimens fixed.

    The regimen pair sets are held fixed. Each null graph has the same number
    of unique DDI edges and exactly the same degree for every drug as the
    observed graph. Thus the null accounts for drug-level DDI popularity and
    retains the actual candidate/prior regimen composition.
    """
    rng = np.random.default_rng(seed)
    observed_pairs = {
        pair_key(a, b)
        for a, b in zip(ddi.src.astype(str), ddi.dst.astype(str))
        if a in checkpoint_drugs and b in checkpoint_drugs and a != b
    }
    regimen_pairs = _regimen_pair_ids(ann, name_to_id, checkpoint_drugs)

    row_denominators = np.asarray([len(x) for x in regimen_pairs], dtype=float)
    row_denominators[row_denominators == 0] = 1.0

    def metrics(edge_set):
        row_hits = [len(ids & edge_set) for ids in regimen_pairs]
        any_hit = float(np.mean([x > 0 for x in row_hits])) if row_hits else 0.0
        pair_cov = float(np.mean(np.asarray(row_hits) / row_denominators)) if row_hits else 0.0
        return any_hit, pair_cov

    observed_any_hit, observed_pair_cov = metrics(observed_pairs)
    observed_degrees = Counter(x for edge in observed_pairs for x in edge)
    target_swaps = max(1000, swap_multiplier * len(observed_pairs))
    null_any_hit = []
    null_pair_coverage = []
    accepted_counts = []
    attempt_counts = []

    for _ in range(n_perm):
        rewired, accepted, attempts = degree_preserving_rewire(
            observed_pairs, rng, target_swaps
        )
        # The swap routine never changes node degrees or edge count.
        rewired_degrees = Counter(x for edge in rewired for x in edge)
        if len(rewired) != len(observed_pairs) or rewired_degrees != observed_degrees:
            raise AssertionError("Degree-preserving null changed edge count or node degrees.")
        null_any, null_pair = metrics(rewired)
        null_any_hit.append(null_any)
        null_pair_coverage.append(null_pair)
        accepted_counts.append(accepted)
        attempt_counts.append(attempts)

    # Empirical upper-tail p-values, with the standard +1 correction.
    p_any = (1 + sum(x >= observed_any_hit for x in null_any_hit)) / (n_perm + 1)
    p_pair = (1 + sum(x >= observed_pair_cov for x in null_pair_coverage)) / (n_perm + 1)

    return {
        "observed_any_hit_coverage": observed_any_hit,
        "null_any_hit_mean": float(np.mean(null_any_hit)),
        "null_any_hit_ci95_low": float(np.quantile(null_any_hit, 0.025)),
        "null_any_hit_ci95_high": float(np.quantile(null_any_hit, 0.975)),
        "empirical_p_any_hit_upper_tail": float(p_any),
        "observed_pair_coverage_mean": observed_pair_cov,
        "null_pair_coverage_mean": float(np.mean(null_pair_coverage)),
        "null_pair_coverage_ci95_low": float(np.quantile(null_pair_coverage, 0.025)),
        "null_pair_coverage_ci95_high": float(np.quantile(null_pair_coverage, 0.975)),
        "empirical_p_pair_coverage_upper_tail": float(p_pair),
        "n_permutations": n_perm,
        "edge_count_preserved": len(observed_pairs),
        "drug_universe": len(checkpoint_drugs),
        "degree_preserving_swaps_target_per_permutation": target_swaps,
        "degree_preserving_swaps_accepted_mean": float(np.mean(accepted_counts)),
        "degree_preserving_swaps_accepted_min": int(np.min(accepted_counts)),
        "degree_preserving_swap_attempts_mean": float(np.mean(attempt_counts)),
        "random_seed": seed,
    }


def unique_prediction_table(predicted_unobserved: Sequence[dict]) -> pd.DataFrame:
    """Collapse repeated patient-level predictions to one row per drug pair."""
    if not predicted_unobserved:
        return pd.DataFrame(columns=[
            "pair_id", "drug_a_id", "drug_b_id", "score", "relation",
            "interaction_type", "direction", "co_prescribed", "occurrence_count"
        ])

    counts = Counter(pair_key(x["drug_a_id"], x["drug_b_id"])
                     for x in predicted_unobserved)
    first = {}
    for item in predicted_unobserved:
        key = pair_key(item["drug_a_id"], item["drug_b_id"])
        if key not in first:
            first[key] = item

    rows = []
    for key, item in sorted(first.items()):
        rows.append({
            "pair_id": "|".join(key),
            "drug_a_id": key[0],
            "drug_b_id": key[1],
            "score": item["score"],
            "relation": item["relation"],
            "interaction_type": item["interaction_type"],
            "direction": item["direction"],
            "co_prescribed": bool(item["co_prescribed"]),
            "occurrence_count": int(counts[key]),
        })
    return pd.DataFrame(rows)


def coprescription_reference(unique_predictions: pd.DataFrame,
                              co_rx_pairs: set, drug_ids: Sequence[str],
                              observed_pairs: set, drug_exposure: Dict[str, int],
                              n_rep: int, seed: int):
    """Compare unique predicted pairs with exposure-frequency-weighted pairs.

    Drug exposure is the number of decision points in which a drug appears in
    either the candidate or prior regimen. Non-DDI control pairs are sampled
    without replacement with probability proportional to the product of their
    endpoint exposure counts (plus-one smoothing). This adjusts the reference
    for drug popularity while keeping the observed decision-point regimens
    fixed in the separate degree-preserving coverage test.
    """
    rng = np.random.default_rng(seed)
    occurrence_count = int(unique_predictions["occurrence_count"].sum()) if len(unique_predictions) else 0
    n_unique = int(len(unique_predictions))
    unique_rate = (float(unique_predictions["co_prescribed"].mean())
                   if n_unique else np.nan)
    occurrence_rate = np.nan
    if occurrence_count:
        occurrence_hits = sum(
            int(row.co_prescribed) * int(row.occurrence_count)
            for row in unique_predictions.itertuples(index=False)
        )
        occurrence_rate = occurrence_hits / occurrence_count

    # Drug exposure counts are calculated from the actual decision-point rows
    # in main(), counting each drug at most once per decision point.
    id_exposure = drug_exposure
    universe = list(combinations(sorted(map(str, drug_ids)), 2))
    observed_id_pairs = {pair_key(a, b) for a, b in observed_pairs}
    controls = [p for p in universe if p not in observed_id_pairs]

    if n_unique == 0 or not controls:
        return {
            "n_predicted_unobserved_occurrences": occurrence_count,
            "n_unique_predicted_unobserved_pairs": n_unique,
            "unique_pair_coprescribed_rate": unique_rate,
            "occurrence_weighted_coprescribed_rate": occurrence_rate,
            "frequency_weighted_reference_mean": np.nan,
            "frequency_weighted_reference_ci95_low": np.nan,
            "frequency_weighted_reference_ci95_high": np.nan,
            "frequency_weighted_reference_empirical_p": np.nan,
            "reference_sampling": "non-DDI pairs weighted by endpoint decision-point exposure",
        }

    weights = np.asarray([
        (float(id_exposure.get(a, 0)) + 1.0) *
        (float(id_exposure.get(b, 0)) + 1.0)
        for a, b in controls
    ], dtype=float)
    probs = weights / weights.sum()
    sample_size = min(n_unique, len(controls))
    draws = []
    for _ in range(n_rep):
        sample_idx = rng.choice(len(controls), size=sample_size,
                                replace=False, p=probs)
        hits = sum(controls[int(i)] in co_rx_pairs for i in np.atleast_1d(sample_idx))
        draws.append(hits / max(1, sample_size))

    ref_mean = float(np.mean(draws))
    p_value = (1 + sum(x >= unique_rate for x in draws)) / (n_rep + 1)
    return {
        "n_predicted_unobserved_occurrences": occurrence_count,
        "n_unique_predicted_unobserved_pairs": n_unique,
        "unique_pair_coprescribed_count": int(unique_predictions["co_prescribed"].sum()),
        "unique_pair_coprescribed_rate": unique_rate,
        "occurrence_weighted_coprescribed_count": int(round(occurrence_rate * occurrence_count)),
        "occurrence_weighted_coprescribed_rate": occurrence_rate,
        "frequency_weighted_reference_mean": ref_mean,
        "frequency_weighted_reference_ci95_low": float(np.quantile(draws, 0.025)),
        "frequency_weighted_reference_ci95_high": float(np.quantile(draws, 0.975)),
        "frequency_weighted_reference_empirical_p": float(p_value),
        "reference_sampling": "non-DDI pairs weighted by endpoint decision-point exposure",
        "n_reference_pairs": len(controls),
        "n_reference_replicates": n_rep,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=DEFAULT_DATA_ROOT)
    parser.add_argument("--model", default="mA_05_global.pt")
    parser.add_argument("--target-precision", type=float, default=0.10)
    parser.add_argument("--calibration-seed", type=int, default=17)
    parser.add_argument("--calibration-fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--swap-multiplier", type=int, default=5,
                        help="Accepted edge swaps per observed edge, minimum 1000.")
    parser.add_argument("--output-suffix", default="_sensitivity",
                        help="Suffix for output filenames to avoid overwriting results.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--expected-decision-points", type=int, default=2137)
    args = parser.parse_args()

    if not 0.0 < args.target_precision <= 1.0:
        raise ValueError("--target-precision must be in (0, 1].")
    if args.permutations < 1:
        raise ValueError("--permutations must be >= 1.")
    if args.swap_multiplier < 1:
        raise ValueError("--swap-multiplier must be >= 1.")
    if not args.output_suffix or any(ch in args.output_suffix for ch in "/\\"):
        raise ValueError("--output-suffix must be a non-empty filename suffix.")

    seed_all(args.seed)
    root = os.path.abspath(args.root)
    decision, ddi, kg, entity_types, ckpt = load_bundle(root, args.model)

    if args.expected_decision_points and len(decision) != args.expected_decision_points:
        raise ValueError(
            f"Expected {args.expected_decision_points} decision points, "
            f"found {len(decision)}. Use --expected-decision-points 0 "
            "to disable this count check."
        )

    entity_names = list(ckpt["entity_names"])
    relation_names = list(ckpt["relation_names"])
    state = ckpt["model_state"]
    drug_ids = list(map(str, ckpt["drug_ids"]))
    checkpoint_drugs = set(drug_ids)

    if int(ckpt.get("K", -1)) != 5:
        print(f"WARNING: checkpoint K={ckpt.get('K')} (expected K=5).")
    if int(ckpt.get("fold", -1)) != args.calibration_fold:
        raise ValueError(
            f"Checkpoint fold={ckpt.get('fold')} but calibration fold "
            f"requested is {args.calibration_fold}."
        )
    if len(drug_ids) != len(checkpoint_drugs):
        raise ValueError("Checkpoint drug_ids contains duplicates.")

    entity_to_index = {name: i for i, name in enumerate(entity_names)}
    missing_drugs = checkpoint_drugs - set(entity_to_index)
    if missing_drugs:
        raise ValueError(
            f"{len(missing_drugs)} checkpoint drug IDs are absent from entity_names."
        )
    if state["ent"].shape[0] != len(entity_names):
        raise ValueError("Entity embedding count does not match entity_names.")
    if state["rel_phase"].shape[0] != len(relation_names):
        raise ValueError("Relation embedding count does not match relation_names.")

    drug_to_idx = {drug_id: entity_to_index[drug_id]
                   for drug_id in drug_ids}
    model = RotatE(
        state["ent"], state["rel_phase"],
        dim=state["ent"].shape[1] // 2, gamma=6.0
    )

    name_to_id, id_to_name = build_name_id_maps(ddi, drug_ids)
    mapped_names = set(name_to_id)
    print(f"CHECKPOINT DRUG UNIVERSE: {len(drug_ids)}")
    print(f"DRUG NAMES MAPPED TO CHECKPOINT: {len(mapped_names)}")
    print(f"DECISION POINTS: {len(decision)}")

    threshold, calibration, calibration_meta = calibrate_threshold(
        model, drug_ids, drug_to_idx, ddi, relation_names,
        args.calibration_seed, args.target_precision,
        n_folds=args.n_folds, heldout_fold=args.calibration_fold
    )
    prediction_index = build_prediction_index(
        model, drug_ids, drug_to_idx, relation_names
    )

    # Keep only co_prescribed pairs whose two endpoints are checkpoint drugs.
    co_rx_pairs = set()
    co_rows = kg[kg.rel.astype(str).eq("co_prescribed")]
    for r in co_rows.itertuples(index=False):
        a, b = str(r.src), str(r.dst)
        if a in checkpoint_drugs and b in checkpoint_drugs:
            co_rx_pairs.add(pair_key(a, b))

    annotations, predicted_unobserved, unresolved = annotate(
        decision, ddi, name_to_id, prediction_index, threshold,
        co_rx_pairs, checkpoint_drugs
    )

    # The matched reference is ID-based throughout.
    observed_pairs = {
        pair_key(str(a), str(b))
        for a, b in zip(ddi.src, ddi.dst)
        if str(a) in checkpoint_drugs and str(b) in checkpoint_drugs
    }
    unique_predictions = unique_prediction_table(predicted_unobserved)

    # Count each drug at most once per decision point, across candidate and
    # prior regimens, then map names into the checkpoint DrugBank-ID universe.
    drug_id_exposure = Counter()
    for _, decision_row in decision.iterrows():
        candidates, prior = regimen_drugs(decision_row)
        for drug_name in set(candidates) | set(prior):
            drug_id = name_to_id.get(drug_name)
            if drug_id in checkpoint_drugs:
                drug_id_exposure[drug_id] += 1
    coprescription = coprescription_reference(
        unique_predictions, co_rx_pairs, drug_ids, observed_pairs,
        dict(drug_id_exposure), n_rep=max(500, args.permutations),
        seed=args.seed + 101
    )
    null = permutation_null(
        annotations, ddi, name_to_id, checkpoint_drugs,
        args.permutations, args.seed + 202, args.swap_multiplier
    )

    annotations["model_score_threshold"] = float(threshold)
    annotations["threshold_target_precision"] = float(args.target_precision)
    annotations["n_unresolved_drug_names"] = int(sum(unresolved.values()))
    annotations["checkpoint_K"] = int(ckpt.get("K", -1))
    annotations["checkpoint_fold"] = int(ckpt.get("fold", -1))
    annotations["checkpoint_selected_lambda"] = float(
        ckpt.get("selected_lambda", np.nan)
    )

    output_annotations = os.path.join(root, f"regimen_annotations{args.output_suffix}.csv")
    output_coverage = os.path.join(root, f"coverage_vs_null{args.output_suffix}.csv")
    output_unique_pairs = os.path.join(root, f"predicted_pairs_unique{args.output_suffix}.csv")
    annotations.to_csv(output_annotations, index=False)
    unique_predictions.to_csv(output_unique_pairs, index=False)

    calibration_mask = calibration.score >= threshold
    calibration_predicted = int(calibration_mask.sum())
    calibration_tp = int(
        ((calibration.label == 1) & calibration_mask).sum()
    )
    calibration_positive_n = int((calibration.label == 1).sum())
    calibration_precision = calibration_tp / max(1, calibration_predicted)
    calibration_recall = calibration_tp / max(1, calibration_positive_n)

    coverage_rows = [
        {"analysis": "permutation_edge_null", **null},
        {"analysis": "predicted_unobserved_coprescription", **coprescription},
        {
            "analysis": "calibration",
            "target_precision": args.target_precision,
            "threshold": threshold,
            "calibration_n": len(calibration),
            "calibration_positive_n": calibration_positive_n,
            "calibration_negative_n": int((calibration.label == 0).sum()),
            "calibration_empirical_precision": calibration_precision,
            "calibration_empirical_recall": calibration_recall,
            **calibration_meta,
        },
    ]
    pd.DataFrame(coverage_rows).to_csv(output_coverage, index=False)

    print(f"DRUGBANK PAIRS IN CHECKPOINT UNIVERSE: {len(observed_pairs)}")
    print(f"CALIBRATION POSITIVES: {calibration_positive_n}")
    print(f"CALIBRATION NEGATIVES: {int((calibration.label == 0).sum())}")
    print(f"DDI RELATION CHANNELS: {calibration_meta['ddi_relation_channels']}")
    print(f"PREDICTION THRESHOLD: {threshold:.6f}")
    print(
        f"CALIBRATION: precision={calibration_precision:.3f} "
        f"recall={calibration_recall:.3f}"
    )
    print(f"UNRESOLVED DRUG-NAME OCCURRENCES: {sum(unresolved.values())}")
    print(f"OBSERVED ANY-HIT COVERAGE: {null['observed_any_hit_coverage']:.4f}")
    print(
        f"PERMUTATION NULL ANY-HIT: {null['null_any_hit_mean']:.4f} "
        f"[{null['null_any_hit_ci95_low']:.4f}, "
        f"{null['null_any_hit_ci95_high']:.4f}]"
    )
    print(f"OBSERVED PAIR COVERAGE: {null['observed_pair_coverage_mean']:.4f}")
    print(
        f"PERMUTATION NULL PAIR COVERAGE: {null['null_pair_coverage_mean']:.4f} "
        f"[{null['null_pair_coverage_ci95_low']:.4f}, "
        f"{null['null_pair_coverage_ci95_high']:.4f}]"
    )
    print(f"PREDICTION OCCURRENCES: {coprescription['n_predicted_unobserved_occurrences']}")
    print(f"UNIQUE PREDICTED-BUT-UNOBSERVED PAIRS: {coprescription['n_unique_predicted_unobserved_pairs']}")
    print(
        f"  unique-pair co-prescription: "
        f"{coprescription['unique_pair_coprescribed_rate']:.4f} "
        f"({coprescription.get('unique_pair_coprescribed_count', 0)}/"
        f"{coprescription['n_unique_predicted_unobserved_pairs']})"
    )
    print(
        f"  occurrence-weighted co-prescription: "
        f"{coprescription['occurrence_weighted_coprescribed_rate']:.4f}"
    )
    print(
        f"  exposure-frequency-weighted reference: "
        f"{coprescription['frequency_weighted_reference_mean']:.4f} "
        f"[{coprescription['frequency_weighted_reference_ci95_low']:.4f}, "
        f"{coprescription['frequency_weighted_reference_ci95_high']:.4f}] "
        f"p={coprescription['frequency_weighted_reference_empirical_p']:.4g}"
    )
    print(f"SWAP MULTIPLIER: {args.swap_multiplier}x observed DDI edges")
    print(
        f"DEGREE-PRESERVING NULL: accepted swaps/permutation mean="
        f"{null['degree_preserving_swaps_accepted_mean']:.1f}; "
        f"any-hit empirical p={null['empirical_p_any_hit_upper_tail']:.4g}; "
        f"pair-coverage empirical p={null['empirical_p_pair_coverage_upper_tail']:.4g}"
    )
    print(
        "\nCLINICAL LAYER: ANNOTATION ONLY. Predicted interactions are "
        "exploratory and are not clinically validated recommendations."
    )
    print("OUTPUTS:")
    print(output_annotations)
    print(output_coverage)
    print(output_unique_pairs)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
mA_07_clinical_layer.py — annotation-only clinical interaction layer.

This module appends observed and model-predicted DDI annotations to every
decision point. It does not modify, recalibrate, renormalise, or reorder any
upstream prediction or probability.

Inputs (project-root relative):
  data/decision_points_nsclc.csv
  kg_frozen/ddi_edges.csv
  kg_frozen/kg_triples.csv
  kg_frozen/entity_types.csv
  mA_05_global.pt

Outputs:
  regimen_annotations.csv
  coverage_vs_null.csv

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


def permutation_null(ann: pd.DataFrame, ddi: pd.DataFrame,
                     name_to_id: Dict[str, str], checkpoint_drugs: set,
                     n_perm: int, seed: int):
    """Rewire the observed unique DDI pair count over the 51-drug universe."""
    rng = np.random.default_rng(seed)
    observed_pairs = {
        pair_key(a, b)
        for a, b in zip(ddi.src.astype(str), ddi.dst.astype(str))
        if a in checkpoint_drugs and b in checkpoint_drugs
    }
    m = len(observed_pairs)
    universe = list(combinations(sorted(checkpoint_drugs), 2))
    if m > len(universe):
        raise ValueError("Observed DDI edge count exceeds possible drug pairs.")

    # Convert each regimen's candidate/prior names into checkpoint-ID pairs once.
    regimen_pairs = []
    for _, row in ann.iterrows():
        candidates = [x for x in str(row["candidate_drugs"]).split("|") if x]
        prior = [x for x in str(row["prior_drugs"]).split("|") if x]
        named_pairs = (
            list(combinations(sorted(set(candidates)), 2)) +
            [(c, p) for c in sorted(set(candidates))
             for p in sorted(set(prior)) if c != p]
        )
        ids = [
            pair_key(name_to_id[a], name_to_id[b])
            for a, b in named_pairs
            if a in name_to_id and b in name_to_id
            and name_to_id[a] in checkpoint_drugs
            and name_to_id[b] in checkpoint_drugs
        ]
        regimen_pairs.append(ids)

    observed_any_hit = float(
        ann["n_observed_interactions"].gt(0).mean()
    )
    null_any_hit = []
    null_pair_coverage = []

    for _ in range(n_perm):
        sampled_indices = rng.choice(len(universe), size=m, replace=False)
        null_pairs = {universe[i] for i in sampled_indices}
        row_hits = []
        row_coverage = []
        for ids in regimen_pairs:
            hits = sum(pair in null_pairs for pair in ids)
            row_hits.append(hits > 0)
            row_coverage.append(hits / max(1, len(ids)))
        null_any_hit.append(float(np.mean(row_hits)))
        null_pair_coverage.append(float(np.mean(row_coverage)))

    return {
        "observed_any_hit_coverage": observed_any_hit,
        "null_any_hit_mean": float(np.mean(null_any_hit)),
        "null_any_hit_ci95_low": float(np.quantile(null_any_hit, 0.025)),
        "null_any_hit_ci95_high": float(np.quantile(null_any_hit, 0.975)),
        "observed_pair_coverage_mean": float(ann.observed_pair_coverage.mean()),
        "null_pair_coverage_mean": float(np.mean(null_pair_coverage)),
        "null_pair_coverage_ci95_low": float(np.quantile(null_pair_coverage, 0.025)),
        "null_pair_coverage_ci95_high": float(np.quantile(null_pair_coverage, 0.975)),
        "n_permutations": n_perm,
        "drugbank_edges_permutation_count": m,
        "drug_universe": len(checkpoint_drugs),
        "random_seed": seed,
    }


def coprescription_reference(predicted_unobserved: Sequence[dict],
                             co_rx_pairs: set, drug_ids: Sequence[str],
                             observed_pairs: set, n_rep: int, seed: int):
    rng = np.random.default_rng(seed)
    focal = [p for p in predicted_unobserved
             if p.get("score") is not None and p.get("pair_id") is not None]
    observed_hits = sum(p["pair_id"] in co_rx_pairs for p in focal)
    observed_rate = observed_hits / max(1, len(focal))

    universe = list(combinations(sorted(map(str, drug_ids)), 2))
    observed_id_pairs = {pair_key(a, b) for a, b in observed_pairs}
    universe_nonddi = [p for p in universe if p not in observed_id_pairs]

    if not focal or not universe_nonddi:
        return {
            "n_predicted_unobserved": len(focal),
            "observed_coprescribed_rate": observed_rate,
            "matched_random_mean": np.nan,
            "matched_random_ci95_low": np.nan,
            "matched_random_ci95_high": np.nan,
        }

    draws = []
    for _ in range(n_rep):
        sample = rng.choice(
            len(universe_nonddi), size=len(focal),
            replace=len(universe_nonddi) < len(focal)
        )
        hits = sum(
            universe_nonddi[i] in co_rx_pairs
            for i in np.atleast_1d(sample)
        )
        draws.append(hits / max(1, len(focal)))

    return {
        "n_predicted_unobserved": len(focal),
        "observed_coprescribed_rate": observed_rate,
        "matched_random_mean": float(np.mean(draws)),
        "matched_random_ci95_low": float(np.quantile(draws, 0.025)),
        "matched_random_ci95_high": float(np.quantile(draws, 0.975)),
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
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--expected-decision-points", type=int, default=2137)
    args = parser.parse_args()

    if not 0.0 < args.target_precision <= 1.0:
        raise ValueError("--target-precision must be in (0, 1].")
    if args.permutations < 1:
        raise ValueError("--permutations must be >= 1.")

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
    coprescription = coprescription_reference(
        predicted_unobserved, co_rx_pairs, drug_ids, observed_pairs,
        n_rep=max(500, args.permutations), seed=args.seed + 101
    )
    null = permutation_null(
        annotations, ddi, name_to_id, checkpoint_drugs,
        args.permutations, args.seed + 202
    )

    annotations["model_score_threshold"] = float(threshold)
    annotations["threshold_target_precision"] = float(args.target_precision)
    annotations["n_unresolved_drug_names"] = int(sum(unresolved.values()))
    annotations["checkpoint_K"] = int(ckpt.get("K", -1))
    annotations["checkpoint_fold"] = int(ckpt.get("fold", -1))
    annotations["checkpoint_selected_lambda"] = float(
        ckpt.get("selected_lambda", np.nan)
    )

    output_annotations = os.path.join(root, "regimen_annotations.csv")
    output_coverage = os.path.join(root, "coverage_vs_null.csv")
    annotations.to_csv(output_annotations, index=False)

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
    print(f"PREDICTED-BUT-UNOBSERVED PAIRS: {coprescription['n_predicted_unobserved']}")
    print(
        f"  co-prescribed in registry: "
        f"{coprescription['observed_coprescribed_rate']:.4f}"
    )
    print(
        f"  matched random-pair reference: "
        f"{coprescription['matched_random_mean']:.4f} "
        f"[{coprescription['matched_random_ci95_low']:.4f}, "
        f"{coprescription['matched_random_ci95_high']:.4f}]"
    )
    print(
        "\nCLINICAL LAYER: ANNOTATION ONLY. Predicted interactions are "
        "exploratory and are not clinically validated recommendations."
    )
    print("OUTPUTS:")
    print(output_annotations)
    print(output_coverage)


if __name__ == "__main__":
    main()

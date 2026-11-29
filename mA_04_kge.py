#!/usr/bin/env python3
"""
FedNS-DDI mA_04_kge.py
======================
Plain-PyTorch RotatE + training-graph structural fusion.

Core model
----------
* Entity table: (n_ent, 2 * dim), first dim real / second dim imag.
* Relation table: (n_rel, dim), stored as phases.
* RotatE: h o r, where r = exp(i * phase).
* Score: gamma - ||h o r - t||_2.

Fusion
------
final = g * rotate_score_normalised + (1 - g) * structural_score_normalised
where g is a learned scalar in (0, 1).
The structural score is Adamic-Adar computed strictly from TRAINING DDI edges.
The implementation also computes CN and degree features for the optional live
ConfidenceHead controlling rule-inferred triple weights.

Training weights
----------------
Observed training triples are pinned at w=1 and are never re-weighted.
Only rule-inferred triples receive alpha / confidence weights.
Loss is ALWAYS a weighted mean:
    sum(w * (pos_loss + neg_loss)) / sum(w)
This avoids the trivial w -> 0 solution of an unnormalised weighted sum.

Negative sampling
-----------------
Self-adversarial negative sampling is used for every positive triple. For each
positive, n_neg tails are sampled uniformly from the target entity set and are
reweighted by softmax(adv_temp * negative_score).

Evaluation
----------
The held-out split follows mA_02_rules.py / mA_01_eval_baselines.py. Filtered
ranks are reported for both directions. The mandatory ablation is printed on
every run:
    fused-vs-AA-alone
If fusion does not beat AA-alone, the output explicitly says so.

Designed for the frozen CAPSTONE graph (493 DDI edges, 47 rankable drugs), but
paths are configurable.
"""

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import mA_01_eval_baselines as EV


# ---------------------------------------------------------------------------
# Reproducibility / helpers
# ---------------------------------------------------------------------------


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def canonical_edge(s: int, r: int, t: int) -> Tuple[int, int, int]:
    return (min(s, t), r, max(s, t))


# ---------------------------------------------------------------------------
# Structure: TRAINING EDGES ONLY
# ---------------------------------------------------------------------------


class StructuralFeatures:
    """Dense training-graph structural features for the rankable entities."""

    def __init__(self, entity_ids: Sequence[str], train_pairs: Sequence[Tuple[str, str]]):
        self.entity_ids = list(entity_ids)
        self.idx = {x: i for i, x in enumerate(self.entity_ids)}
        n = len(self.entity_ids)

        A = np.zeros((n, n), dtype=np.float32)
        for a, b in train_pairs:
            if a in self.idx and b in self.idx and a != b:
                i, j = self.idx[a], self.idx[b]
                A[i, j] = 1.0
                A[j, i] = 1.0
        np.fill_diagonal(A, 0.0)
        self.A = A
        self.degree = A.sum(axis=1).astype(np.float32)
        self.CN = (A @ A).astype(np.float32)

        # Adamic-Adar: sum over common neighbors z of 1/log(deg(z)).
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_log = np.where(
                self.degree > 1.0,
                1.0 / np.log(np.maximum(self.degree, 1.0000001)),
                0.0,
            ).astype(np.float32)
        self.AA = ((A * inv_log[None, :]) @ A.T).astype(np.float32)
        self.AA = np.maximum(self.AA, 0.0)
        self.CN = np.maximum(self.CN, 0.0)

    def pair_features(self, left: int, right: int) -> Tuple[float, float, float, float]:
        """Return (AA, CN, degree_sum, degree_product) for two node indices."""
        return (
            float(self.AA[left, right]),
            float(self.CN[left, right]),
            float(self.degree[left] + self.degree[right]),
            float(self.degree[left] * self.degree[right]),
        )

    def aa_matrix_for_candidates(self, query_idx: int, candidate_indices: np.ndarray) -> np.ndarray:
        return self.AA[query_idx, candidate_indices]


# ---------------------------------------------------------------------------
# RotatE
# ---------------------------------------------------------------------------


class RotatE(nn.Module):
    """Plain PyTorch RotatE."""

    def __init__(self, n_ent: int, n_rel: int, dim: int = 32, gamma: float = 6.0):
        super().__init__()
        self.n_ent = n_ent
        self.n_rel = n_rel
        self.dim = dim
        self.gamma = float(gamma)

        self.ent = nn.Parameter(torch.empty(n_ent, 2 * dim))
        self.rel_phase = nn.Parameter(torch.empty(n_rel, dim))
        nn.init.uniform_(self.ent, -0.05, 0.05)
        nn.init.uniform_(self.rel_phase, -np.pi, np.pi)

    def entity_complex(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        e = self.ent[ids]
        return e[..., : self.dim], e[..., self.dim :]

    def relation_complex(self, ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        phase = self.rel_phase[ids]
        return torch.cos(phase), torch.sin(phase)

    def rotate(self, h_ids: torch.Tensor, r_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hr, hi = self.entity_complex(h_ids)
        rc, rs = self.relation_complex(r_ids)
        return hr * rc - hi * rs, hr * rs + hi * rc

    def score(self, h_ids: torch.Tensor, r_ids: torch.Tensor, t_ids: torch.Tensor) -> torch.Tensor:
        """Broadcasting score: (...,) inputs can expand to compatible shapes."""
        rr, ri = self.rotate(h_ids, r_ids)
        tr, ti = self.entity_complex(t_ids)
        dist = torch.sqrt((rr - tr).pow(2) + (ri - ti).pow(2) + 1e-9).sum(dim=-1)
        return self.gamma - dist

    def score_candidates(
        self,
        h_ids: torch.Tensor,
        r_ids: torch.Tensor,
        candidate_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Broadcast over a candidate list.

        If h_ids/r_ids are shape (B,) and candidate_ids is (C,), returns (B, C).
        Scalar h/r and candidate list returns (C,).
        """
        h = h_ids.unsqueeze(-1) if h_ids.ndim == 1 else h_ids
        r = r_ids.unsqueeze(-1) if r_ids.ndim == 1 else r_ids
        t = candidate_ids.view(*([1] * h.ndim), -1) if candidate_ids.ndim == 1 else candidate_ids
        return self.score(h, r, t)


# ---------------------------------------------------------------------------
# Confidence head for rule-inferred triples
# ---------------------------------------------------------------------------


class ConfidenceHead(nn.Module):
    """Live alpha head over [AA, CN, degree_sum] features."""

    def __init__(self, hidden: int = 12, init_bias: float = -2.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        nn.init.zeros_(self.net[-1].bias)
        with torch.no_grad():
            self.net[-1].bias.fill_(init_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(-1)


class ScalarGate(nn.Module):
    """Learned scalar g in (0,1)."""

    def __init__(self, init_g: float = 0.50):
        super().__init__()
        init_g = float(np.clip(init_g, 1e-4, 1.0 - 1e-4))
        self.logit = nn.Parameter(torch.tensor(np.log(init_g / (1.0 - init_g)), dtype=torch.float32))

    def forward(self) -> torch.Tensor:
        return torch.sigmoid(self.logit)


# ---------------------------------------------------------------------------
# Structural normalisation and fusion
# ---------------------------------------------------------------------------


def minmax_row(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Per-query min-max normalisation, useful for ranking candidate lists."""
    mn = x.min(dim=-1, keepdim=True).values
    mx = x.max(dim=-1, keepdim=True).values
    span = (mx - mn).clamp_min(eps)
    return (x - mn) / span


def scalar_minmax(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mn = x.min()
    mx = x.max()
    return (x - mn) / (mx - mn).clamp_min(eps)


@dataclass
class TrainBundle:
    src: torch.Tensor
    rel: torch.Tensor
    dst: torch.Tensor
    weights: torch.Tensor
    inferred_mask: torch.Tensor
    conf_features: torch.Tensor
    struct_src: torch.Tensor
    struct_dst: torch.Tensor


# ---------------------------------------------------------------------------
# Data loading / rule inferred weights
# ---------------------------------------------------------------------------


def load_alpha_table(alpha_path: str) -> pd.DataFrame:
    if not os.path.exists(alpha_path):
        raise FileNotFoundError(f"alpha file not found: {alpha_path}")
    a = pd.read_csv(alpha_path)
    need = {"src", "rel", "dst"}
    if not need.issubset(a.columns):
        raise ValueError(f"{alpha_path} needs columns {sorted(need)}")
    return a


def build_train_bundle(
    train: pd.DataFrame,
    inferred: pd.DataFrame,
    entity_to_id: Dict[str, int],
    rel_to_id: Dict[str, int],
    structural: StructuralFeatures,
    alpha_mode: str,
    alpha_table: Optional[pd.DataFrame],
    fixed_alpha: float,
    seed: int,
) -> TrainBundle:
    """Observed train edges + rule inferred edges with only-inferred alpha."""
    rng = np.random.default_rng(seed)
    rows_s: List[int] = []
    rows_r: List[int] = []
    rows_t: List[int] = []
    weights: List[float] = []
    inferred_mask: List[bool] = []
    conf_features: List[List[float]] = []
    struct_src: List[int] = []
    struct_dst: List[int] = []

    observed_keys = set()
    for s, r, t in train[["src", "rel", "dst"]].itertuples(index=False, name=None):
        k = (s, r, t)
        if k in observed_keys:
            continue
        observed_keys.add(k)
        rows_s.append(entity_to_id[s])
        rows_r.append(rel_to_id[r])
        rows_t.append(entity_to_id[t])
        weights.append(1.0)  # PINNED: observed triples never re-weighted.
        inferred_mask.append(False)
        i, j = structural.idx[s], structural.idx[t]
        aa, cn, dsum, _ = structural.pair_features(i, j)
        conf_features.append([aa, cn, dsum])
        struct_src.append(i)
        struct_dst.append(j)

    # Canonicalised inferred set, excluding every observed edge.
    observed_canon = {canonical_edge(entity_to_id[s], rel_to_id[r], entity_to_id[t])
                      for s, r, t in train[["src", "rel", "dst"]].itertuples(index=False, name=None)}
    seen_inf = set()

    alpha_lookup: Dict[Tuple[str, str, str], float] = {}
    alpha_col = None
    if alpha_table is not None:
        if alpha_mode == "learned" and "alpha_learned" in alpha_table.columns:
            alpha_col = "alpha_learned"
        elif alpha_mode == "handcrafted" and "alpha_handcrafted" in alpha_table.columns:
            alpha_col = "alpha_handcrafted"
        elif "alpha_handcrafted" in alpha_table.columns:
            alpha_col = "alpha_handcrafted"
        elif "alpha_learned" in alpha_table.columns:
            alpha_col = "alpha_learned"
        if alpha_col:
            for s, r, t, a in alpha_table[["src", "rel", "dst", alpha_col]].itertuples(index=False, name=None):
                alpha_lookup[(s, r, t)] = float(a)

    for s, r, t in inferred[["src", "rel", "dst"]].itertuples(index=False, name=None):
        if s not in entity_to_id or t not in entity_to_id or r not in rel_to_id:
            continue
        k = canonical_edge(entity_to_id[s], rel_to_id[r], entity_to_id[t])
        if k in observed_canon or k in seen_inf:
            continue
        seen_inf.add(k)
        rows_s.append(entity_to_id[s])
        rows_r.append(rel_to_id[r])
        rows_t.append(entity_to_id[t])

        if alpha_mode == "constant":
            a = fixed_alpha
        elif alpha_mode == "shuffled":
            # Same alpha population, randomly reassigned to inferred triples.
            vals = list(alpha_lookup.values()) or [fixed_alpha]
            # Shuffle is created once below by a deterministic permutation over insertion order.
            a = float(vals[len(seen_inf) - 1] if len(vals) <= 0 else vals[(len(seen_inf) - 1) % len(vals)])
        elif alpha_mode in {"handcrafted", "learned"}:
            a = alpha_lookup.get((s, r, t), fixed_alpha)
        elif alpha_mode == "live":
            a = 1.0  # replaced by the live ConfidenceHead before each batch/use.
        else:
            raise ValueError(f"unknown alpha_mode={alpha_mode}")

        weights.append(float(a))
        inferred_mask.append(True)
        i, j = structural.idx[s], structural.idx[t]
        aa, cn, dsum, _ = structural.pair_features(i, j)
        conf_features.append([aa, cn, dsum])
        struct_src.append(i)
        struct_dst.append(j)

    if alpha_mode == "shuffled" and len(seen_inf) > 1 and alpha_lookup:
        vals = np.asarray(list(alpha_lookup.values()), dtype=np.float32)
        rng.shuffle(vals)
        n_obs = int(np.sum(inferred_mask))
        weights[-n_obs:] = [float(vals[i % len(vals)]) for i in range(n_obs)]

    return TrainBundle(
        src=torch.tensor(rows_s, dtype=torch.long),
        rel=torch.tensor(rows_r, dtype=torch.long),
        dst=torch.tensor(rows_t, dtype=torch.long),
        weights=torch.tensor(weights, dtype=torch.float32),
        inferred_mask=torch.tensor(inferred_mask, dtype=torch.bool),
        conf_features=torch.tensor(conf_features, dtype=torch.float32),
        struct_src=torch.tensor(struct_src, dtype=torch.long),
        struct_dst=torch.tensor(struct_dst, dtype=torch.long),
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def sample_negatives(dst: torch.Tensor, candidate_ids: torch.Tensor, n_neg: int, generator: torch.Generator) -> torch.Tensor:
    """Uniform tail corruption over rankable DDI target entities only."""
    b = dst.shape[0]
    j = torch.randint(0, len(candidate_ids), (b, n_neg), generator=generator, device=dst.device)
    neg = candidate_ids[j]
    mask = neg.eq(dst.unsqueeze(1))
    while mask.any():
        repl_j = torch.randint(0, len(candidate_ids), (int(mask.sum()),), generator=generator, device=dst.device)
        neg[mask] = candidate_ids[repl_j]
        mask = neg.eq(dst.unsqueeze(1))
    return neg


def weighted_adversarial_loss(
    model: RotatE,
    gate: ScalarGate,
    structural: StructuralFeatures,
    src: torch.Tensor,
    rel: torch.Tensor,
    dst: torch.Tensor,
    neg_dst: torch.Tensor,
    struct_src: torch.Tensor,
    struct_dst: torch.Tensor,
    neg_struct_dst: torch.Tensor,
    weights: torch.Tensor,
    adv_temp: float,
) -> torch.Tensor:
    """Self-adversarial loss on the actual fused score.

    RotatE and Adamic-Adar are normalised over each positive + sampled-negative
    candidate list before applying the learned scalar gate.
    """
    pos_score = model.score(src, rel, dst)
    neg_score = model.score(src.unsqueeze(1), rel.unsqueeze(1), neg_dst)

    b = src.shape[0]
    aa_pos = torch.as_tensor(
        structural.AA[struct_src.cpu().numpy(), struct_dst.cpu().numpy()],
        dtype=torch.float32,
    ).to(pos_score.device)
    aa_neg = torch.as_tensor(
        structural.AA[struct_src.unsqueeze(1).cpu().numpy(), neg_struct_dst.cpu().numpy()],
        dtype=torch.float32,
    ).to(pos_score.device)

    rot_all = torch.cat([pos_score.unsqueeze(1), neg_score], dim=1)
    aa_all = torch.cat([aa_pos.unsqueeze(1), aa_neg], dim=1)
    rot_n = minmax_row(rot_all)
    aa_n = minmax_row(aa_all)
    fused_all = gate() * rot_n + (1.0 - gate()) * aa_n

    fused_pos = fused_all[:, 0]
    fused_neg = fused_all[:, 1:]
    # Detach only the adversarial distribution, not the gate/model loss path.
    adv_w = F.softmax(adv_temp * fused_neg.detach(), dim=1)
    pos_loss = F.softplus(-fused_pos)
    neg_loss = (adv_w * F.softplus(fused_neg)).sum(dim=1)
    per_triple = pos_loss + neg_loss
    # MANDATORY: weighted MEAN, never a sum.
    return (weights * per_triple).sum() / weights.sum().clamp_min(1e-8)


def train_model(
    train_bundle: TrainBundle,
    n_ent: int,
    n_rel: int,
    structural: StructuralFeatures,
    args: argparse.Namespace,
    candidate_ids: torch.Tensor,
    entity_to_id: Dict[str, int],
) -> Tuple[RotatE, ScalarGate, Optional[ConfidenceHead], float]:
    model = RotatE(n_ent, n_rel, dim=args.dim, gamma=args.gamma)
    gate = ScalarGate(init_g=args.init_g)
    conf_head = ConfidenceHead(hidden=args.conf_hidden) if args.alpha_mode == "live" else None

    params: List[nn.Parameter] = list(model.parameters()) + list(gate.parameters())
    if conf_head is not None:
        params += list(conf_head.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(args.seed + 7001)

    src_all = train_bundle.src
    rel_all = train_bundle.rel
    dst_all = train_bundle.dst
    base_w = train_bundle.weights
    inferred_mask = train_bundle.inferred_mask
    phi_all = train_bundle.conf_features

    n = len(src_all)
    batch = min(args.batch, n)
    all_to_struct = torch.full((n_ent,), -1, dtype=torch.long)
    for name, eid in entity_to_id.items():
        if name in structural.idx:
            all_to_struct[eid] = structural.idx[name]

    model.train()
    for ep in range(args.epochs):
        perm = torch.randperm(n, generator=gen)
        for st in range(0, n, batch):
            ix = perm[st : st + batch]
            src = src_all[ix]
            rel = rel_all[ix]
            dst = dst_all[ix]
            phi = phi_all[ix]
            if conf_head is None:
                w = base_w[ix]
            else:
                live_alpha = conf_head(phi)
                # Observed triples are pinned at 1.0; ONLY inferred triples use alpha.
                w = torch.where(inferred_mask[ix], live_alpha, torch.ones_like(live_alpha))

            neg_dst = sample_negatives(dst, candidate_ids, args.n_neg, gen)
            neg_struct_dst = torch.empty_like(neg_dst)
            # candidate IDs are rankable target entities; convert all-entity IDs to
            # structural indices through the fixed mapping below.
            neg_struct_dst = all_to_struct[neg_dst]
            loss = weighted_adversarial_loss(
                model, gate, structural, src, rel, dst, neg_dst,
                train_bundle.struct_src[ix], train_bundle.struct_dst[ix],
                neg_struct_dst, w, args.adv_temp
            )

            # Mild norm control so the very high lr budget remains stable.
            reg = args.l2 * (model.ent.pow(2).mean() + model.rel_phase.pow(2).mean())
            loss = loss + reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            opt.step()

        # A tiny progress print keeps long runs transparent without flooding stdout.
        if args.verbose and (ep == 0 or (ep + 1) % 20 == 0 or ep + 1 == args.epochs):
            with torch.no_grad():
                print(f"epoch={ep + 1:03d} g={gate().item():.4f} loss={loss.item():.4f}")

    return model, gate, conf_head, float(gate().detach())


# ---------------------------------------------------------------------------
# Ranking / metrics
# ---------------------------------------------------------------------------


def rank_metrics(ranks: np.ndarray) -> Dict[str, float]:
    if len(ranks) == 0:
        return dict(n=0, mrr=np.nan, hits1=np.nan, hits3=np.nan, hits10=np.nan, mean_rank=np.nan)
    return dict(
        n=int(len(ranks)),
        mrr=float(np.mean(1.0 / ranks)),
        hits1=float(np.mean(ranks <= 1)),
        hits3=float(np.mean(ranks <= 3)),
        hits10=float(np.mean(ranks <= 10)),
        mean_rank=float(np.mean(ranks)),
    )


def filtered_ranks_from_score_matrix(
    S: np.ndarray,
    eval_pairs: Sequence[Tuple[str, str, str]],
    known: Dict[str, set],
    ents: Sequence[str],
    rel_index: Dict[str, int],
    target_entities: Sequence[str],
    rng: np.random.Generator,
) -> np.ndarray:
    idx = {e: i for i, e in enumerate(target_entities)}
    ranks: List[float] = []
    for a, r, b in eval_pairs:
        if a not in idx or b not in idx or r not in rel_index:
            continue
        ia, ib = idx[a], idx[b]
        rj = rel_index[r]
        for u, v in ((ia, ib), (ib, ia)):
            scores = S[u, rj].copy()
            mask = np.zeros(len(target_entities), dtype=bool)
            mask[u] = True
            entity_u = target_entities[u]
            for w in known.get(entity_u, set()):
                if w != target_entities[v] and w in idx:
                    mask[idx[w]] = True
            candidates = np.where(~mask)[0]
            if v not in candidates:
                continue
            tgt = scores[v]
            greater = int((scores[candidates] > tgt).sum())
            ties = int((scores[candidates] == tgt).sum()) - 1
            rank = greater + 1 + (rng.integers(0, ties + 1) if ties > 0 else 0)
            ranks.append(float(rank))
    return np.asarray(ranks, dtype=float)


def make_rank_scores(
    model: RotatE,
    gate: ScalarGate,
    structural: StructuralFeatures,
    target_entities: Sequence[str],
    entity_to_id: Dict[str, int],
    rel_to_id: Dict[str, int],
    relations: Sequence[str],
    fusion_mode: str = "fused",
) -> np.ndarray:
    model.eval()
    n_target = len(target_entities)
    t_ids = torch.tensor([entity_to_id[e] for e in target_entities], dtype=torch.long)
    S_rot = np.zeros((n_target, len(relations), n_target), dtype=np.float32)
    with torch.no_grad():
        for ri, rel in enumerate(relations):
            r_id = torch.full((1,), rel_to_id[rel], dtype=torch.long)
            for st in range(0, n_target, 64):
                h_chunk = t_ids[st : st + 64]
                rot = model.score_candidates(h_chunk, r_id.expand(len(h_chunk)), t_ids)
                S_rot[st : st + len(h_chunk), ri] = rot.cpu().numpy()

    # Normalise each query's candidate vector. AA is from TRAINING graph ONLY.
    S_aa = np.zeros_like(S_rot)
    for i in range(n_target):
        aa = structural.aa_matrix_for_candidates(structural.idx[target_entities[i]],
                                                  np.asarray([structural.idx[e] for e in target_entities]))
        S_aa[i, :, :] = aa[None, :]

    rot_t = torch.from_numpy(S_rot)
    aa_t = torch.from_numpy(S_aa)
    rot_n = minmax_row(rot_t).numpy()
    aa_n = minmax_row(aa_t).numpy()

    if fusion_mode == "rotate":
        return rot_n
    if fusion_mode == "aa":
        return aa_n
    g = float(gate().detach())
    return g * rot_n + (1.0 - g) * aa_n


# ---------------------------------------------------------------------------
# Rule inference loader
# ---------------------------------------------------------------------------


def load_inferred(args: argparse.Namespace, train: pd.DataFrame, kg: pd.DataFrame, ddi_edges: pd.DataFrame) -> pd.DataFrame:
    """Use the existing rule engine on TRAIN only when possible.

    If --inferred is supplied, it is used directly. Otherwise, alpha.csv's rows
    define the already-computed min_paths=2 inferred set. This keeps the script
    self-contained and fast while preserving the frozen rule artefact.
    """
    if args.inferred and os.path.exists(args.inferred):
        d = pd.read_csv(args.inferred)
        return d[["src", "rel", "dst"]].drop_duplicates().reset_index(drop=True)

    alpha_path = args.alpha or os.path.join(args.kg_dir, "alpha.csv")
    alpha = pd.read_csv(alpha_path) if os.path.exists(alpha_path) else None
    if alpha is not None and {"src", "rel", "dst"}.issubset(alpha.columns):
        return alpha[["src", "rel", "dst"]].drop_duplicates().reset_index(drop=True)

    # Empty fallback: RotatE + AA still runs correctly.
    return pd.DataFrame(columns=["src", "rel", "dst"])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="FedNS-DDI RotatE + Adamic-Adar fusion")
    p.add_argument("--kg-dir", default=".")
    p.add_argument("--ddi", default=None, help="ddi_edges.csv")
    p.add_argument("--kg", default=None, help="kg_triples.csv")
    p.add_argument("--alpha", default=None, help="alpha.csv")
    p.add_argument("--inferred", default=None, help="CSV with src,rel,dst rule-inferred triples")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--split-seed", type=int, default=0,
                   help="fixed seed used only to construct the train/test folds; keep identical across model seeds")
    p.add_argument("--ablation-sd", type=float, default=None,
                   help="across-seed SD of fused-vs-AA MRR delta; if supplied, used for the mandatory statistical verdict")

    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--n-neg", type=int, default=8)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=8e-3)
    p.add_argument("--gamma", type=float, default=6.0)
    p.add_argument("--adv-temp", type=float, default=1.0)
    p.add_argument("--l2", type=float, default=1e-6)
    p.add_argument("--grad-clip", type=float, default=5.0)

    p.add_argument(
        "--alpha-mode",
        choices=["constant", "shuffled", "handcrafted", "learned", "live"],
        default="learned",
        help="confidence treatment for rule-inferred triples",
    )
    p.add_argument("--fixed-alpha", type=float, default=0.25)
    p.add_argument("--conf-hidden", type=int, default=12)
    p.add_argument("--init-g", type=float, default=0.50)
    p.add_argument("--eval-split", default=None, choices=["train", "test"],
                   help="retained for compatibility; fold selects the held-out slice")
    p.add_argument("--out", default=None, help="optional CSV for one-row result")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    seed_all(args.seed)

    base = args.kg_dir
    ddi_path = args.ddi or os.path.join(base, "ddi_edges.csv")
    kg_path = args.kg or os.path.join(base, "kg_triples.csv")
    alpha_path = args.alpha or os.path.join(base, "alpha.csv")

    ddi_edges = pd.read_csv(ddi_path)
    kg = pd.read_csv(kg_path)
    alpha_table = load_alpha_table(alpha_path) if os.path.exists(alpha_path) else None

    folds = EV.make_folds(ddi_edges[["src", "rel", "dst"]],
                          n_folds=args.n_folds, seed=args.split_seed)
    train = ddi_edges.loc[folds != args.fold].copy().reset_index(drop=True)
    held = ddi_edges.loc[folds == args.fold].copy().reset_index(drop=True)

    target_entities = sorted(set(ddi_edges["src"]) | set(ddi_edges["dst"]))
    relations = sorted(ddi_edges["rel"].unique())
    all_entities = sorted(set(kg["src"]) | set(kg["dst"]))

    entity_to_id = {e: i for i, e in enumerate(all_entities)}
    rel_to_id = {r: i for i, r in enumerate(relations)}

    # Structural graph: TRAINING DDI edges only.
    structural = StructuralFeatures(
        target_entities,
        list(zip(train["src"], train["dst"])),
    )

    inferred = load_inferred(args, train, kg, ddi_edges)
    # Keep only relation/entity universe and remove observed training edges.
    # Rule-inferred DDI triples must be drug-drug targets so the structural
    # branch is defined for every inferred row; exclude context-only/unmapped
    # entities such as UNMAPPED__Irvalec.
    inferred = inferred[
        inferred["rel"].isin(relations)
        & inferred["src"].isin(target_entities)
        & inferred["dst"].isin(target_entities)
    ].copy()

    bundle = build_train_bundle(
        train=train,
        inferred=inferred,
        entity_to_id=entity_to_id,
        rel_to_id=rel_to_id,
        structural=structural,
        alpha_mode=args.alpha_mode,
        alpha_table=alpha_table,
        fixed_alpha=args.fixed_alpha,
        seed=args.seed,
    )

    candidate_ids = torch.tensor([entity_to_id[e] for e in target_entities], dtype=torch.long)
    model, gate, conf_head, g = train_model(
        bundle, len(all_entities), len(relations), structural, args, candidate_ids, entity_to_id
    )

    known: Dict[str, set] = {}
    # Filter only against TRAINING positives. Held-out edges must remain visible
    # to the ranking evaluator so they are actually tested, not pre-filtered.
    for s, t in train[["src", "dst"]].itertuples(index=False, name=None):
        known.setdefault(s, set()).add(t)
        known.setdefault(t, set()).add(s)

    eval_edges = [(s, r, t) for s, r, t in held[["src", "rel", "dst"]].itertuples(index=False, name=None)]
    rng = np.random.default_rng(args.seed)

    fused_S = make_rank_scores(model, gate, structural, target_entities, entity_to_id,
                               rel_to_id, relations, fusion_mode="fused")
    aa_S = make_rank_scores(model, gate, structural, target_entities, entity_to_id,
                            rel_to_id, relations, fusion_mode="aa")
    rot_S = make_rank_scores(model, gate, structural, target_entities, entity_to_id,
                             rel_to_id, relations, fusion_mode="rotate")

    fused_r = filtered_ranks_from_score_matrix(fused_S, eval_edges, known,
                                               target_entities, rel_to_id,
                                               target_entities, rng)
    aa_r = filtered_ranks_from_score_matrix(aa_S, eval_edges, known,
                                            target_entities, rel_to_id,
                                            target_entities, np.random.default_rng(args.seed))
    rot_r = filtered_ranks_from_score_matrix(rot_S, eval_edges, known,
                                             target_entities, rel_to_id,
                                             target_entities, np.random.default_rng(args.seed))

    mf = rank_metrics(fused_r)
    ma = rank_metrics(aa_r)
    mr = rank_metrics(rot_r)

    # ------------------------------------------------------------------ output
    print("=" * 78)
    print("FedNS-DDI  mA_04_kge  |  RotatE + Adamic-Adar fusion")
    print("=" * 78)
    print(f"train edges={len(train)}  held-out edges={len(held)}  target entities={len(target_entities)}")
    print(f"augmented triples={len(bundle.src)}  observed={int((~bundle.inferred_mask).sum())}  "
          f"inferred={int(bundle.inferred_mask.sum())}")
    print(f"dim={args.dim} n_neg={args.n_neg} batch={args.batch} epochs={args.epochs} "
          f"lr={args.lr:g} gamma={args.gamma:g} alpha_mode={args.alpha_mode}")
    print()
    print(f"LEARNED g = {g:.6f}")
    print("  final score = g * normalised_RotatE + (1-g) * normalised_AdamicAdar")
    print("  structural scores use TRAINING DDI edges only")
    print()
    print("METRICS")
    print(f"  RotatE       MRR={mr['mrr']:.4f}  H@1={mr['hits1']:.4f}  H@3={mr['hits3']:.4f}  H@10={mr['hits10']:.4f}")
    print(f"  AA alone     MRR={ma['mrr']:.4f}  H@1={ma['hits1']:.4f}  H@3={ma['hits3']:.4f}  H@10={ma['hits10']:.4f}")
    print(f"  FUSED        MRR={mf['mrr']:.4f}  H@1={mf['hits1']:.4f}  H@3={mf['hits3']:.4f}  H@10={mf['hits10']:.4f}")
    print()

    # MANDATORY ABLATION — prominent and unconditional.
    delta = mf["mrr"] - ma["mrr"] if np.isfinite(mf["mrr"]) and np.isfinite(ma["mrr"]) else np.nan
    print("MANDATORY ABLATION: fused-vs-AA-alone")
    print(f"  single-run MRR delta = {delta:+.4f}")
    if args.ablation_sd is None or not np.isfinite(args.ablation_sd):
        print("  statistical verdict = NOT ASSESSED HERE")
        print("  Final verdict must come from the paired multi-seed aggregation; a positive single-run delta is NOT called a win.")
    else:
        sd = float(args.ablation_sd)
        if not np.isfinite(delta):
            verdict = "NOT DISTINGUISHABLE"
        elif abs(delta) <= sd:
            verdict = "NOT DISTINGUISHABLE"
        elif delta > 0:
            verdict = "BEATS AA ALONE"
        else:
            verdict = "DOES NOT BEAT AA ALONE"
        print(f"  across-seed SD = {sd:.4f}")
        print(f"  statistical verdict = {verdict}")
        if verdict != "BEATS AA ALONE":
            print("  Fusion did not beat AA alone on the supplied across-seed variability threshold.")

    if args.alpha_mode == "live" and conf_head is not None:
        with torch.no_grad():
            alpha_all = conf_head(bundle.conf_features)
            inf_alpha = alpha_all[bundle.inferred_mask]
            print(f"LIVE CONFIDENCE: inferred alpha mean={inf_alpha.mean().item():.4f} "
                  f"min={inf_alpha.min().item():.4f} max={inf_alpha.max().item():.4f}")

    result = {
        "fold": args.fold,
        "split_seed": args.split_seed,
        "alpha_mode": args.alpha_mode,
        "g": g,
        "rot_mrr": mr["mrr"],
        "aa_mrr": ma["mrr"],
        "fused_mrr": mf["mrr"],
        "fused_minus_aa_mrr": delta,
        "rot_h1": mr["hits1"],
        "aa_h1": ma["hits1"],
        "fused_h1": mf["hits1"],
        "n_augmented": len(bundle.src),
        "n_observed": int((~bundle.inferred_mask).sum()),
        "n_inferred": int(bundle.inferred_mask.sum()),
    }
    if args.out:
        pd.DataFrame([result]).to_csv(args.out, index=False)
        print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
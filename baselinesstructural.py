#!/usr/bin/env python3
"""
FedNS-DDI Module 2 -- baselines_structural.py
=============================================
Structural link-prediction heuristics on the DDI graph, evaluated with
FILTERED ranking metrics (MRR, Hits@1/3/10).

WHY THIS IS THE BACKBONE, NOT A BASELINE ROW
  47 nodes / 493 pairs = 0.456 density. Neighbourhood-overlap statistics are
  close to sufficient at this scale, and embeddings starve. Measured on this
  graph: Adamic-Adar MRR ~0.586, RotatE ~0.25. So the scorers here are the
  feature backbone that the learned confidence module consumes.

SCORERS
  adamic_adar, resource_allocation, jaccard, common_neighbors,
  preferential_attachment, katz (truncated), plus TYPE-CONDITIONED
  Adamic-Adar restricted to each interaction_type subgraph (CYP-mediated
  overlap is a different signal from excretion overlap).

LEAKAGE CONTRACT
  Every scorer is fitted on the TRAIN adjacency only. Valid/test edges are
  never present in the matrix used to compute scores.

FILTERING
  For test pair (a,b), rank b among all candidates c != a, excluding any c
  that forms a KNOWN edge (train/valid/test) with a, except the target b.
  Both directions are scored, giving 2 ranks per test pair.
"""

import argparse
import os
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Structural DDI link-prediction baselines.")
    p.add_argument("--edges", default="kg_out/kg_edges.csv")
    p.add_argument("--outdir", default="baseline_out")
    p.add_argument("--eval-split", choices=["valid", "test"], default="test")
    p.add_argument("--katz-beta", type=float, default=0.05)
    p.add_argument("--katz-terms", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    return p.parse_args()


# ---------------------------------------------------------------- adjacency --
def adjacency(edges, ents):
    idx = {e: i for i, e in enumerate(ents)}
    n = len(ents)
    A = np.zeros((n, n), dtype=np.float64)
    for s, d in zip(edges["src"], edges["dst"]):
        i, j = idx[s], idx[d]
        A[i, j] = A[j, i] = 1.0
    return A


# ------------------------------------------------------------------ scorers --
def s_common_neighbors(A):
    return A @ A


def s_jaccard(A):
    inter = A @ A
    deg = A.sum(1)
    union = deg[:, None] + deg[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        S = np.where(union > 0, inter / union, 0.0)
    return S


def s_adamic_adar(A):
    deg = A.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(deg > 1, 1.0 / np.log(np.maximum(deg, 1.0000001)), 0.0)
    return (A * w[None, :]) @ A.T


def s_resource_allocation(A):
    deg = A.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(deg > 0, 1.0 / deg, 0.0)
    return (A * w[None, :]) @ A.T


def s_preferential_attachment(A):
    deg = A.sum(1)
    return np.outer(deg, deg)


def s_katz(A, beta, terms):
    S = np.zeros_like(A)
    P = np.eye(A.shape[0])
    for k in range(1, terms + 1):
        P = P @ A
        S += (beta ** k) * P
    return S


SCORERS = {
    "adamic_adar": s_adamic_adar,
    "resource_allocation": s_resource_allocation,
    "jaccard": s_jaccard,
    "common_neighbors": s_common_neighbors,
    "preferential_attachment": s_preferential_attachment,
}


# --------------------------------------------------------------- evaluation --
def filtered_ranks(S, eval_pairs, known, ents, rng):
    """Filtered ranking. Ties broken at random (seeded) to avoid the
    optimistic-tie inflation that plagues dense-graph link prediction."""
    idx = {e: i for i, e in enumerate(ents)}
    n = len(ents)
    ranks = []
    for a, b in eval_pairs:
        if a not in idx or b not in idx:
            continue
        for u, v in ((a, b), (b, a)):
            iu, iv = idx[u], idx[v]
            scores = S[iu].copy()
            # mask self and all known partners of u except the target v
            mask = np.zeros(n, dtype=bool)
            mask[iu] = True
            for w in known.get(u, ()):
                if w != v and w in idx:
                    mask[idx[w]] = True
            cand = np.where(~mask)[0]
            if iv not in set(cand.tolist()):
                continue
            sc = scores[cand]
            tgt = scores[iv]
            greater = int((sc > tgt).sum())
            ties = int((sc == tgt).sum()) - 1        # exclude target itself
            rank = greater + 1 + (rng.integers(0, ties + 1) if ties > 0 else 0)
            ranks.append(rank)
    return np.array(ranks, dtype=float)


def metrics(ranks):
    if len(ranks) == 0:
        return dict(n=0, mrr=np.nan, hits1=np.nan, hits3=np.nan, hits10=np.nan,
                    mean_rank=np.nan)
    return dict(n=len(ranks),
                mrr=float((1.0 / ranks).mean()),
                hits1=float((ranks <= 1).mean()),
                hits3=float((ranks <= 3).mean()),
                hits10=float((ranks <= 10).mean()),
                mean_rank=float(ranks.mean()))


def bootstrap_mrr(ranks, rng, n_boot=1000):
    if len(ranks) == 0:
        return (np.nan, np.nan)
    draws = rng.integers(0, len(ranks), size=(n_boot, len(ranks)))
    vals = (1.0 / ranks[draws]).mean(axis=1)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --------------------------------------------------------------------- main --
def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    kg = pd.read_csv(args.edges)
    ents = sorted(set(kg["src"]) | set(kg["dst"]))

    train = kg[kg["split"] == "train"]
    ev = kg[kg["split"] == args.eval_split]

    # known = ALL edges (any split) -> used only for filtering, never scoring
    known = {}
    for s, d in zip(kg["src"], kg["dst"]):
        known.setdefault(s, set()).add(d)
        known.setdefault(d, set()).add(s)

    eval_pairs = list({tuple(sorted(t)) for t in zip(ev["src"], ev["dst"])})
    A = adjacency(train, ents)

    rows = []
    rank_store = {}

    # global scorers
    for name, fn in SCORERS.items():
        S = fn(A)
        r = filtered_ranks(S, eval_pairs, known, ents,
                           np.random.default_rng(args.seed))
        rank_store[name] = r
        m = metrics(r)
        lo, hi = bootstrap_mrr(r, rng)
        rows.append(dict(scorer=name, variant="global", **m,
                         mrr_ci_lo=lo, mrr_ci_hi=hi))

    # katz
    S = s_katz(A, args.katz_beta, args.katz_terms)
    r = filtered_ranks(S, eval_pairs, known, ents, np.random.default_rng(args.seed))
    rank_store["katz"] = r
    m = metrics(r)
    lo, hi = bootstrap_mrr(r, rng)
    rows.append(dict(scorer=f"katz(b={args.katz_beta},k={args.katz_terms})",
                     variant="global", **m, mrr_ci_lo=lo, mrr_ci_hi=hi))

    # type-conditioned Adamic-Adar (train subgraph per interaction type)
    train = train.copy()
    train["itype"] = train["rel"].str.split("__").str[0]
    for t, sub in train.groupby("itype"):
        At = adjacency(sub, ents)
        S = s_adamic_adar(At)
        r = filtered_ranks(S, eval_pairs, known, ents,
                           np.random.default_rng(args.seed))
        m = metrics(r)
        lo, hi = bootstrap_mrr(r, rng)
        rows.append(dict(scorer="adamic_adar", variant=f"type={t}", **m,
                         mrr_ci_lo=lo, mrr_ci_hi=hi))

    # random reference
    Srand = np.random.default_rng(args.seed).random((len(ents), len(ents)))
    Srand = (Srand + Srand.T) / 2
    r = filtered_ranks(Srand, eval_pairs, known, ents,
                       np.random.default_rng(args.seed))
    m = metrics(r)
    lo, hi = bootstrap_mrr(r, rng)
    rows.append(dict(scorer="random_reference", variant="global", **m,
                     mrr_ci_lo=lo, mrr_ci_hi=hi))

    res = pd.DataFrame(rows).sort_values("mrr", ascending=False)
    os.makedirs(args.outdir, exist_ok=True)
    res.to_csv(f"{args.outdir}/structural_baselines_{args.eval_split}.csv", index=False)

    # per-edge ranks for the best global scorer, for downstream error analysis
    best = res[res["variant"] == "global"].iloc[0]["scorer"].split("(")[0]
    if best in rank_store:
        pd.DataFrame({"rank": rank_store[best]}).to_csv(
            f"{args.outdir}/ranks_{best}_{args.eval_split}.csv", index=False)

    print("=" * 78)
    print(f"MODULE 2  baselines_structural   (eval split = {args.eval_split})")
    print("=" * 78)
    print(f"  train edges {len(train)} | eval pairs {len(eval_pairs)} "
          f"| ranked queries {int(res['n'].max())}")
    print()
    hdr = f"  {'scorer':<26}{'variant':<22}{'MRR':>7}{'95% CI':>16}{'H@1':>7}{'H@3':>7}{'H@10':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for _, r_ in res.iterrows():
        ci = f"[{r_['mrr_ci_lo']:.3f},{r_['mrr_ci_hi']:.3f}]"
        print(f"  {r_['scorer']:<26}{r_['variant']:<22}{r_['mrr']:>7.3f}{ci:>16}"
              f"{r_['hits1']:>7.3f}{r_['hits3']:>7.3f}{r_['hits10']:>7.3f}")
    print(f"\n  written to ./{args.outdir}/")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
FedNS-DDI  mA_01_eval_baselines.py
==================================
The evaluation protocol, written BEFORE any neural model, and the four
non-neural baselines it scores. Every later module imports PART 1 from here so
that no arm is ever evaluated under a protocol tuned to it.

PART 1 -- PROTOCOL (importable)
  make_folds(ddi_df, n_folds, seed)
      Folds are cut on UNORDERED drug pairs, so (A,r,B) and (B,r,A) always land
      in the same fold. Anything else leaks the target through symmetry.
  evaluate(score_fn, test_triples, drug_ids, filter_set, seed)
      Type-constrained (candidates are Drug entities only) and filtered (other
      known-true partners removed from the candidate list). BOTH head and tail
      corruption are evaluated and averaged.
  random_reference(test_triples, drug_ids, filter_set)
      Analytic expected MRR/Hits for uniform random ranking over the SAME
      filtered candidate lists. Reported beside every result.

TIE-BREAKING
  Dense graphs produce huge score ties: CN and AA return integer-ish values and
  a 0.456-density graph puts dozens of candidates on the same score. Optimistic
  tie handling would inflate MRR badly. Ties are broken by seeded uniform noise
  at 1e-9 scale, i.e. uniformly at random.

PART 2 -- BASELINES (train edges only)
  CN    common neighbours, per relation
  AA    Adamic-Adar, sum of 1/log(1+deg) over shared neighbours, per relation
  AMIE  rule scoring under standard confidence and PCA confidence
  RND   random-closure reference for rule coverage

SCORE FUNCTION CONTRACT
  A score_fn is a callable rel -> (n_drugs x n_drugs) float matrix, aligned to
  drug_ids. Matrix form (rather than per-triple) keeps 15 evaluations well
  inside the runtime budget on one core.
"""

import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd

# ============================================================================
# PART 1 -- EVALUATION PROTOCOL
# ============================================================================


def make_folds(ddi_df, n_folds=5, seed=0):
    """Assign each UNORDERED drug pair to a fold.

    ddi_df needs columns src, rel, dst. Returns an int array aligned to
    ddi_df rows. Symmetry safety: the fold key is the sorted pair, so both
    orientations of an edge are always in the same fold.
    """
    keys = [tuple(sorted((a, b))) for a, b in zip(ddi_df["src"], ddi_df["dst"])]
    uniq = sorted(set(keys))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fold_of = {uniq[p]: i % n_folds for i, p in enumerate(perm)}
    return np.array([fold_of[k] for k in keys], dtype=int)


def symmetrize(triples):
    """Materialise both orientations of every undirected DDI edge."""
    out = set()
    for s, r, d in triples:
        out.add((s, r, d))
        out.add((d, r, s))
    return sorted(out)


def build_filter_set(all_triples):
    """(src, rel) -> set of known-true dsts, over the FULL graph.

    Used only to remove other true answers from candidate lists. This is the
    standard filtered setting; it does not expose test edges to any scorer.
    """
    f = defaultdict(set)
    for s, r, d in all_triples:
        f[(s, r)].add(d)
        f[(d, r)].add(s)
    return f


def evaluate(score_fn, test_triples, drug_ids, filter_set, seed=0):
    """Type-constrained, filtered ranking over Drug entities.

    Both head and tail corruption are scored and averaged. Returns a dict with
    MRR, Hits@1, Hits@3, Hits@10, n_queries, mean_candidates.
    """
    idx = {d: i for i, d in enumerate(drug_ids)}
    n = len(drug_ids)
    rng = np.random.default_rng(seed)
    cache = {}
    ranks, cand_sizes = [], []

    for s, r, d in test_triples:
        if s not in idx or d not in idx:
            continue
        if r not in cache:
            M = np.asarray(score_fn(r), dtype=float)
            # seeded tie-break noise, tiny relative to any real score gap
            M = M + rng.uniform(0, 1e-9, size=M.shape)
            cache[r] = M
        M = cache[r]

        # ---- tail corruption: rank d among drugs, given (s, r, ?) ----
        # ---- head corruption: rank s among drugs, given (?, r, d) ----
        for query, target, row in ((s, d, M[idx[s]]), (d, s, M[idx[d]])):
            mask = np.zeros(n, dtype=bool)
            mask[idx[query]] = True                       # no self-pairs
            for other in filter_set.get((query, r), ()):
                if other != target and other in idx:
                    mask[idx[other]] = True               # filtered setting
            cand = ~mask
            if not cand[idx[target]]:
                continue
            sc = row[cand]
            rank = int((sc > row[idx[target]]).sum()) + 1
            ranks.append(rank)
            cand_sizes.append(int(cand.sum()))

    if not ranks:
        return dict(MRR=np.nan, **{f"Hits@{k}": np.nan for k in (1, 3, 10)},
                    n_queries=0, mean_candidates=np.nan)
    ranks = np.asarray(ranks, dtype=float)
    return dict(MRR=float((1.0 / ranks).mean()),
                **{f"Hits@{k}": float((ranks <= k).mean()) for k in (1, 3, 10)},
                n_queries=len(ranks),
                mean_candidates=float(np.mean(cand_sizes)))


def random_reference(test_triples, drug_ids, filter_set):
    """Analytic expectation for uniform random ranking on the SAME lists.

    For a candidate list of size m, a uniformly random rank has
    E[1/rank] = H_m / m and P(rank <= k) = min(k, m) / m. Averaged over queries.
    Analytic rather than simulated: zero Monte-Carlo noise in the reference.
    """
    idx = {d: i for i, d in enumerate(drug_ids)}
    n = len(drug_ids)
    inv, h1, h3, h10, sizes = [], [], [], [], []
    for s, r, d in test_triples:
        if s not in idx or d not in idx:
            continue
        for query, target in ((s, d), (d, s)):
            mask = np.zeros(n, dtype=bool)
            mask[idx[query]] = True
            for other in filter_set.get((query, r), ()):
                if other != target and other in idx:
                    mask[idx[other]] = True
            m = int((~mask).sum())
            if m <= 0 or mask[idx[target]]:
                continue
            H = float(np.sum(1.0 / np.arange(1, m + 1)))
            inv.append(H / m)
            h1.append(min(1, m) / m)
            h3.append(min(3, m) / m)
            h10.append(min(10, m) / m)
            sizes.append(m)
    if not inv:
        return dict(MRR=np.nan, **{f"Hits@{k}": np.nan for k in (1, 3, 10)},
                    n_queries=0, mean_candidates=np.nan)
    return dict(MRR=float(np.mean(inv)), **{"Hits@1": float(np.mean(h1)),
                                            "Hits@3": float(np.mean(h3)),
                                            "Hits@10": float(np.mean(h10))},
                n_queries=len(inv), mean_candidates=float(np.mean(sizes)))


# ============================================================================
# PART 2 -- BASELINE SCORERS (train edges only)
# ============================================================================


def rel_adjacency(train_triples, drug_ids):
    """rel -> symmetric binary adjacency over drug_ids, from TRAIN edges only."""
    idx = {d: i for i, d in enumerate(drug_ids)}
    n = len(drug_ids)
    A = defaultdict(lambda: np.zeros((n, n), dtype=np.float64))
    for s, r, d in train_triples:
        if s in idx and d in idx:
            i, j = idx[s], idx[d]
            A[r][i, j] = A[r][j, i] = 1.0
    return A


def make_cn(train_triples, drug_ids):
    A = rel_adjacency(train_triples, drug_ids)
    n = len(drug_ids)
    zero = np.zeros((n, n))

    def score(rel):
        M = A.get(rel)
        return zero if M is None else M @ M
    return score


def make_aa(train_triples, drug_ids):
    """Adamic-Adar with 1/log(1+deg), which is finite at deg=1 (unlike 1/log(deg))."""
    A = rel_adjacency(train_triples, drug_ids)
    n = len(drug_ids)
    zero = np.zeros((n, n))

    def score(rel):
        M = A.get(rel)
        if M is None:
            return zero
        deg = M.sum(1)
        w = np.zeros(n)
        nz = deg > 0
        w[nz] = 1.0 / np.log(1.0 + deg[nz])
        return (M * w[None, :]) @ M.T
    return score


def mine_amie_rules(train_triples, drug_ids, target_rels, aux_edges=None,
                    min_support=3):
    """AMIE-style rules with standard and PCA confidence.

    Patterns mined:
      P1 composition   r1(x,y) & r2(y,z) => r3(x,z)
      P2 shared class  cls(x,k) & cls(y,k) => r3(x,y)

    Standard confidence = support / |body|.
    PCA confidence      = support / |body restricted to x that have SOME r3 edge|.
    PCA is the more honest denominator under the open-world assumption: it does
    not punish a rule for predicting pairs whose true label is simply absent.
    """
    idx = {d: i for i, d in enumerate(drug_ids)}
    n = len(drug_ids)
    A = rel_adjacency(train_triples, drug_ids)
    body_rels = sorted(A.keys())

    heads = {r: (A[r] > 0) for r in target_rels}
    has_head = {r: (heads[r].sum(1) > 0) for r in target_rels}

    # shared-class body, if a drug-class map was supplied
    class_body = None
    if aux_edges is not None and len(aux_edges):
        C = np.zeros((n, n), dtype=bool)
        by_class = defaultdict(list)
        for dsrc, k in aux_edges:
            if dsrc in idx:
                by_class[k].append(idx[dsrc])
        for k, members in by_class.items():
            for i in members:
                for j in members:
                    if i != j:
                        C[i, j] = True
        class_body = C

    rules = []
    for r3 in target_rels:
        H = heads[r3]
        hh = has_head[r3]
        for r1 in body_rels:
            for r2 in body_rels:
                B = ((A[r1] @ A[r2]) > 0)
                np.fill_diagonal(B, False)
                nb = int(B.sum())
                if nb < min_support:
                    continue
                sup = int((B & H).sum())
                if sup < min_support:
                    continue
                pca_den = int((B & hh[:, None]).sum())
                rules.append(dict(head=r3, kind="comp", b1=r1, b2=r2,
                                  support=sup, body=nb,
                                  std_conf=sup / nb,
                                  pca_conf=sup / pca_den if pca_den else 0.0))
        if class_body is not None:
            B = class_body.copy()
            np.fill_diagonal(B, False)
            nb = int(B.sum())
            if nb >= min_support:
                sup = int((B & H).sum())
                pca_den = int((B & hh[:, None]).sum())
                if sup >= min_support:
                    rules.append(dict(head=r3, kind="class", b1="has_drug_class",
                                      b2="has_drug_class", support=sup, body=nb,
                                      std_conf=sup / nb,
                                      pca_conf=sup / pca_den if pca_den else 0.0))
    return rules, A, class_body


def make_amie(train_triples, drug_ids, target_rels, aux_edges=None,
              conf="std", min_support=3):
    """Score a pair by the MAX confidence over all rules that fire on it.

    Max, not sum: summing rewards a pair merely for matching many low-confidence
    rules, which on a dense graph is nearly every pair.
    """
    rules, A, class_body = mine_amie_rules(train_triples, drug_ids, target_rels,
                                           aux_edges, min_support)
    n = len(drug_ids)
    key = "std_conf" if conf == "std" else "pca_conf"
    by_head = defaultdict(list)
    for r in rules:
        by_head[r["head"]].append(r)

    cache = {}

    def score(rel):
        if rel in cache:
            return cache[rel]
        M = np.zeros((n, n))
        for r in by_head.get(rel, []):
            if r["kind"] == "class":
                B = class_body
            else:
                B = ((A[r["b1"]] @ A[r["b2"]]) > 0)
            if B is None:
                continue
            M = np.maximum(M, B.astype(float) * r[key])
        cache[rel] = M
        return M
    return score, rules


def make_rnd(drug_ids, seed=0):
    """Random-closure reference: a symmetric random score matrix per relation.

    This is the coverage reference for the rule arms -- what a rule set that
    proposes pairs with no structural basis would score.
    """
    n = len(drug_ids)
    cache = {}

    def score(rel):
        if rel not in cache:
            rng = np.random.default_rng(abs(hash((seed, rel))) % (2 ** 32))
            M = rng.random((n, n))
            cache[rel] = (M + M.T) / 2
        return cache[rel]
    return score


# ============================================================================
# DRIVER
# ============================================================================


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluation protocol + non-neural DDI baselines.")
    p.add_argument("--kg", default="kg_frozen/kg_triples.csv")
    p.add_argument("--entity-types", default="kg_frozen/entity_types.csv")
    p.add_argument("--outdir", default="baseline_eval")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--min-support", type=int, default=3)
    p.add_argument("--expect-aa-mrr", type=float, default=0.58,
                   help="Prior expectation for AA MRR; deviation is flagged.")
    p.add_argument("--expect-tol", type=float, default=0.08)
    return p.parse_args()


def main():
    args = parse_args()
    kg = pd.read_csv(args.kg)
    et = pd.read_csv(args.entity_types)
    drug_ids = sorted(et.loc[et["entity_type"] == "Drug", "entity"])

    ddi = kg[kg["role"] == "target"][["src", "rel", "dst"]].copy()
    target_rels = sorted(ddi["rel"].unique())

    aux = kg[kg["rel"] == "has_drug_class"][["src", "dst"]].values.tolist()

    all_sym = symmetrize(list(map(tuple, ddi.values)))
    filter_set = build_filter_set(all_sym)

    rows = []
    for seed in args.seeds:
        folds = make_folds(ddi, n_folds=args.n_folds, seed=seed)
        for f in range(args.n_folds):
            tr = list(map(tuple, ddi.values[folds != f]))
            te = list(map(tuple, ddi.values[folds == f]))
            tr_sym = symmetrize(tr)
            te_sym = symmetrize(te)

            arms = {
                "CN": make_cn(tr_sym, drug_ids),
                "AA": make_aa(tr_sym, drug_ids),
                "RND": make_rnd(drug_ids, seed=seed * 100 + f),
            }
            amie_std, rules = make_amie(tr_sym, drug_ids, target_rels, aux,
                                        conf="std", min_support=args.min_support)
            amie_pca, _ = make_amie(tr_sym, drug_ids, target_rels, aux,
                                    conf="pca", min_support=args.min_support)
            arms["AMIE_std"] = amie_std
            arms["AMIE_pca"] = amie_pca

            for arm, fn in arms.items():
                m = evaluate(fn, te_sym, drug_ids, filter_set,
                             seed=seed * 1000 + f)
                rows.append(dict(arm=arm, fold=f, seed=seed, n_rules=len(rules), **m))

            m = random_reference(te_sym, drug_ids, filter_set)
            rows.append(dict(arm="RandomReference", fold=f, seed=seed,
                             n_rules=0, **m))

    res = pd.DataFrame(rows)
    os.makedirs(args.outdir, exist_ok=True)
    cols = ["arm", "fold", "seed", "MRR", "Hits@1", "Hits@3", "Hits@10",
            "n_queries", "mean_candidates", "n_rules"]
    res[cols].to_csv(f"{args.outdir}/baselines.csv", index=False)

    agg = (res.groupby("arm")[["MRR", "Hits@1", "Hits@3", "Hits@10"]]
              .agg(["mean", "std"]))
    order = ["AA", "CN", "AMIE_pca", "AMIE_std", "RND", "RandomReference"]
    agg = agg.reindex([a for a in order if a in agg.index])

    print("=" * 82)
    print("mA_01  BASELINE LADDER   "
          f"({len(args.seeds)} seeds x {args.n_folds} folds = "
          f"{len(args.seeds) * args.n_folds} test sets)")
    print("=" * 82)
    print(f"  drug entities (candidate space) : {len(drug_ids)}")
    print(f"  target relations               : {target_rels}")
    print(f"  mean filtered candidates/query : "
          f"{res['mean_candidates'].mean():.1f}")
    print(f"  queries per test set (head+tail): "
          f"{res.groupby(['seed','fold'])['n_queries'].first().mean():.0f}")
    print()
    hdr = f"  {'arm':<18}{'MRR':>16}{'Hits@1':>16}{'Hits@3':>16}{'Hits@10':>16}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for arm in agg.index:
        cells = "".join(
            f"{agg.loc[arm, (m, 'mean')]:>10.3f}±{agg.loc[arm, (m, 'std')]:<5.3f}"
            for m in ["MRR", "Hits@1", "Hits@3", "Hits@10"])
        print(f"  {arm:<18}{cells}")
    print()

    aa = float(agg.loc["AA", ("MRR", "mean")])
    ref = float(agg.loc["RandomReference", ("MRR", "mean")])
    print(f"  AA lift over random reference : {aa / ref:.2f}x "
          f"(AA {aa:.3f} vs {ref:.3f})")
    print()

    lo, hi = args.expect_aa_mrr - args.expect_tol, args.expect_aa_mrr + args.expect_tol
    if not (lo <= aa <= hi):
        print("!" * 82)
        print(f"!! AA MRR = {aa:.3f}, OUTSIDE the expected "
              f"{args.expect_aa_mrr:.2f} ± {args.expect_tol:.2f}.")
        print("!! Check, in this order, before assuming a protocol bug:")
        print("!!   1. Candidate space. This ranks against "
              f"{len(drug_ids)} Drug entities.")
        print("!!      A smaller/larger drug vocabulary moves MRR a lot.")
        print("!!   2. Filtering. Mean candidate list is "
              f"{res['mean_candidates'].mean():.1f}; on a dense graph filtering")
        print("!!      removes many true partners and RAISES MRR.")
        print("!!   3. Per-relation vs global adjacency. This scores AA within")
        print("!!      each target relation separately, which is much harder")
        print("!!      than scoring on the union graph.")
        print("!!   4. Provenance of the expected value: if it was measured on a")
        print("!!      different graph, it does not transfer.")
        print("!" * 82)
    else:
        print(f"  AA MRR = {aa:.3f}, within expected "
              f"{args.expect_aa_mrr:.2f} ± {args.expect_tol:.2f}.")
    print(f"\n  written to ./{args.outdir}/baselines.csv")


if __name__ == "__main__":
    main()

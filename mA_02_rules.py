#!/usr/bin/env python3
"""
FedNS-DDI  mA_02_rules.py
=========================
A Datalog-style forward-chaining Horn rule engine over observed DDI edges,
with a directional algebra that lets distinct derivations of the same triple
DISAGREE -- which is what turns "consistency" into a real signal rather than a
dead constant.

HAND-SPECIFIED RULES
  R1 chain      ddi_r(A,B)  & ddi_r(B,C)  & A!=C      -> ddi_r(A,C)
  R2 cross-type ddi_r1(A,B) & ddi_r2(B,C) & r1!=r2    -> ddi_r1(A,C)
  R3 class      class(A,K)  & class(B,K)  & ddi_r(B,C)-> ddi_r(A,C)
  R4 co-Rx      coRx(A,B)   & ddi_r(B,C)  & A!=C      -> ddi_r(A,C)
Plus AMIE-style mined length-2 rules kept above a confidence threshold that is
ESTIMATED ON TRAINING DATA (not hand-picked), so the threshold itself never
sees held-out edges.

DIRECTIONAL ALGEBRA
  increase -> +1, decrease -> -1, unknown -> 0. A chain composes
  multiplicatively, so a +1 hop through a -1 hop yields -1. Two derivations of
  the same triple can land on opposite signs. s_consistency measures the
  largest share among SIGNED derivations only.

  A triple with zero signed derivations returns 0.5, NOT 1.0. Returning 1.0
  scores total ignorance as perfect agreement, which is precisely what made
  this term statistically indistinguishable from a constant before: almost
  every triple had some unknown-direction hop, so almost every triple got 1.0.

LEAKAGE CONTRACT
  Forward chaining, rule mining and the confidence threshold all see TRAIN
  edges only. Held-out edges are touched once, to measure recovery.
"""

import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import mA_01_eval_baselines as EV


SIGN = {"increase": 1, "decrease": -1, "unknown": 0}


# ============================================================================
# Rule engine
# ============================================================================

class Derivation:
    """One proof of an inferred triple."""
    __slots__ = ("rule", "sign", "length", "rels")

    def __init__(self, rule, sign, length, rels):
        self.rule = rule
        self.sign = sign
        self.length = length
        self.rels = rels


def index_edges(ddi_train):
    """Build the adjacency structures the engine chains over.

    out[rel][A] -> list of (B, sign)   for forward chaining
    signed[(A,rel,B)] -> sign          for direction lookup
    """
    out = defaultdict(lambda: defaultdict(list))
    signed = {}
    for s, r, d, direction in ddi_train:
        sg = SIGN.get(direction, 0)
        out[r][s].append((d, sg))
        out[r][d].append((s, sg))          # DDI edges are undirected pairs
        signed[(s, r, d)] = sg
        signed[(d, r, s)] = sg
    return out, signed


def forward_chain(ddi_train, class_map, corx, min_paths=2, mined_rules=None):
    """One forward-chaining pass. Returns {(A, rel, C): [Derivation, ...]}.

    Single pass, not to fixpoint: a fixpoint on a 0.456-density graph saturates
    to nearly the complete pair space and the derivations stop carrying
    information. Length-2 derivations are the informative ones.
    """
    adj, signed = index_edges(ddi_train)
    rels = sorted(adj.keys())
    derivs = defaultdict(list)

    # ---- R1 chain / R2 cross-type -----------------------------------------
    for r1 in rels:
        for B, nbrs in adj[r1].items():
            for A, s_ab in nbrs:
                for r2 in rels:
                    if B not in adj[r2]:
                        continue
                    for C, s_bc in adj[r2][B]:
                        if A == C:
                            continue
                        rule = "R1" if r1 == r2 else "R2"
                        head = r1                     # R2 keeps r1 as the head
                        derivs[(A, head, C)].append(
                            Derivation(rule, s_ab * s_bc, 2, frozenset((r1, r2))))

    # ---- R3 class: class(A,K) & class(B,K) & ddi_r(B,C) -> ddi_r(A,C) ------
    by_class = defaultdict(list)
    for d, k in class_map.items():
        by_class[k].append(d)
    for k, members in by_class.items():
        for A in members:
            for B in members:
                if A == B:
                    continue
                for r in rels:
                    for C, s_bc in adj[r].get(B, ()):
                        if A == C:
                            continue
                        # the class hop carries no direction; sign passes through
                        derivs[(A, r, C)].append(
                            Derivation("R3", s_bc, 2, frozenset((r,))))

    # ---- R4 co-Rx: coRx(A,B) & ddi_r(B,C) -> ddi_r(A,C) -------------------
    corx_adj = defaultdict(set)
    for a, b in corx:
        corx_adj[a].add(b)
        corx_adj[b].add(a)
    for A, partners in corx_adj.items():
        for B in partners:
            for r in rels:
                for C, s_bc in adj[r].get(B, ()):
                    if A == C:
                        continue
                    derivs[(A, r, C)].append(
                        Derivation("R4", s_bc, 2, frozenset((r,))))

    # ---- mined AMIE rules: r1(A,B) & r2(B,C) -> r3(A,C) -------------------
    if mined_rules:
        for mr in mined_rules:
            r1, r2, r3 = mr["b1"], mr["b2"], mr["head"]
            if r1 not in adj or r2 not in adj:
                continue
            for B in adj[r1]:
                if B not in adj[r2]:
                    continue
                for A, s_ab in adj[r1][B]:
                    for C, s_bc in adj[r2][B]:
                        if A == C:
                            continue
                        derivs[(A, r3, C)].append(
                            Derivation(f"MINED:{r1}|{r2}=>{r3}",
                                       s_ab * s_bc, 2, frozenset((r1, r2))))

    # ---- drop triples already known in train, apply --min-paths -----------
    known = set(signed.keys())
    out = {}
    for k, ds in derivs.items():
        if k in known:
            continue
        if len(ds) < min_paths:
            continue
        out[k] = ds
    return out, adj, signed


# ============================================================================
# Score components
# ============================================================================

def s_paths(n_paths, max_paths):
    if max_paths <= 0:
        return 0.0
    return float(np.log1p(n_paths) / np.log1p(max_paths))


def s_length(min_len):
    return 1.0 / float(min_len)


def s_consistency(sign_counter):
    """Largest share among SIGNED derivations.

    Unsigned (0) derivations are excluded from both numerator and denominator.
    If NOTHING is signed, return 0.5 -- uninformative, not unanimous. Returning
    1.0 here is the bug that collapsed this term to a constant.
    """
    signed_total = sign_counter.get(1, 0) + sign_counter.get(-1, 0)
    if signed_total == 0:
        return 0.5
    return max(sign_counter.get(1, 0), sign_counter.get(-1, 0)) / signed_total


# ============================================================================
# Feature matrix
# ============================================================================

def build_features(inferred, adj, class_map, corx_set, amie_lookup, rels,
                   all_rules):
    """Feature matrix for the differentiable confidence head (mA_03)."""
    rule_names = ["R1", "R2", "R3", "R4"]
    feat_names = (["s_paths", "s_length", "s_consistency", "log_n_paths",
                   "log_deg_head", "log_deg_tail", "frac_rules", "frac_types",
                   "co_prescribed", "same_class", "amie_std_conf",
                   "amie_pca_conf"]
                  + [f"fired_{r}" for r in rule_names]
                  + [f"rel_{r}" for r in rels])

    deg = Counter()
    for r in adj:
        for a, nbrs in adj[r].items():
            deg[a] += len(nbrs)

    max_paths = max((len(v) for v in inferred.values()), default=1)
    n_rule_kinds = max(len(all_rules), 1)
    n_types = max(len(rels), 1)

    rows, keys = [], []
    for (A, r, C), ds in sorted(inferred.items()):
        n_paths = len(ds)
        min_len = min(d.length for d in ds)
        signs = Counter(d.sign for d in ds)
        fired = Counter(d.rule for d in ds)
        types = set()
        for d in ds:
            types |= set(d.rels)

        same_class = float(class_map.get(A) is not None
                           and class_map.get(A) == class_map.get(C))
        corx = float(tuple(sorted((A, C))) in corx_set)
        std_c, pca_c = amie_lookup.get(r, (0.0, 0.0))

        rows.append([
            s_paths(n_paths, max_paths),
            s_length(min_len),
            s_consistency(signs),
            float(np.log1p(n_paths)),
            float(np.log1p(deg.get(A, 0))),
            float(np.log1p(deg.get(C, 0))),
            len(fired) / n_rule_kinds,
            len(types) / n_types,
            corx,
            same_class,
            std_c,
            pca_c,
        ] + [float(fired.get(rn, 0) > 0) for rn in rule_names]
          + [float(r == rr) for rr in rels])
        keys.append((A, r, C))

    X = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(feat_names)))
    return X, keys, feat_names


# ============================================================================
# Driver
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="Forward-chaining Horn rule engine with directional algebra.")
    p.add_argument("--kg", default="kg_frozen/kg_triples.csv")
    p.add_argument("--ddi-edges", default="kg_frozen/ddi_edges.csv")
    p.add_argument("--entity-types", default="kg_frozen/entity_types.csv")
    p.add_argument("--outdir", default="rules_engine")
    p.add_argument("--min-paths", type=int, nargs="+", default=[1, 2, 3, 5],
                   help="Precision sweep. Default operating point is 2.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0,
                   help="fixed seed used only to define the outer train/test folds")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--amie-min-support", type=int, default=3)
    p.add_argument("--amie-quantile", type=float, default=0.75,
                   help="Keep mined rules above this quantile of TRAIN std_conf.")
    p.add_argument("--n-random-closure", type=int, default=200)
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    kg = pd.read_csv(args.kg)
    et = pd.read_csv(args.entity_types)
    edges = pd.read_csv(args.ddi_edges)
    drug_ids = sorted(et.loc[et["entity_type"] == "Drug", "entity"])
    rels = sorted(edges["rel"].unique())

    class_map = dict(kg.loc[kg["rel"] == "has_drug_class", ["src", "dst"]].values)
    corx = [tuple(x) for x in kg.loc[kg["rel"] == "co_prescribed",
                                     ["src", "dst"]].values]
    corx_set = {tuple(sorted(c)) for c in corx}

    # ---- train / held-out split, reusing the frozen protocol ---------------
    ddi_df = edges[["src", "rel", "dst"]]
    folds = EV.make_folds(ddi_df, n_folds=args.n_folds, seed=args.split_seed)
    tr_mask = folds != args.fold
    train = edges[tr_mask]
    held = edges[~tr_mask]
    train_tuples = list(zip(train["src"], train["rel"], train["dst"],
                            train["direction"]))
    held_pairs = {(min(a, b), r, max(a, b))
                  for a, r, b in zip(held["src"], held["rel"], held["dst"])}
    train_pairs = {(min(a, b), r, max(a, b))
                   for a, r, b in zip(train["src"], train["rel"], train["dst"])}

    # ---- AMIE mining on TRAIN only, threshold estimated on TRAIN ----------
    tr_sym = EV.symmetrize([(s, r, d) for s, r, d, _ in train_tuples])
    aux = kg.loc[kg["rel"] == "has_drug_class", ["src", "dst"]].values.tolist()
    mined, _, _ = EV.mine_amie_rules(tr_sym, drug_ids, rels, aux,
                                     min_support=args.amie_min_support)
    comp = [m for m in mined if m["kind"] == "comp"]
    if comp:
        thr = float(np.quantile([m["std_conf"] for m in comp], args.amie_quantile))
    else:
        thr = 1.0
    kept = [m for m in comp if m["std_conf"] >= thr]
    amie_lookup = {}
    for m in mined:
        s, p = amie_lookup.get(m["head"], (0.0, 0.0))
        amie_lookup[m["head"]] = (max(s, m["std_conf"]), max(p, m["pca_conf"]))

    # ---- random-closure reference -----------------------------------------
    n_drugs = len(drug_ids)
    possible = n_drugs * (n_drugs - 1) // 2 * len(rels)

    # ---- sweep over --min-paths -------------------------------------------
    qual_rows, ref_rows = [], []
    feature_dump = None
    for mp in args.min_paths:
        inferred, adj, signed = forward_chain(
            train_tuples, class_map, corx, min_paths=mp, mined_rules=kept)

        canon = {(min(a, c), r, max(a, c)) for (a, r, c) in inferred}
        canon -= train_pairs
        n_inf = len(canon)
        closure = n_inf / possible if possible else 0.0
        hit = canon & held_pairs
        recovery = len(hit) / max(len(held_pairs), 1)
        precision = len(hit) / max(n_inf, 1)

        # random closure: draw n_inf pairs uniformly from the open space
        open_space = possible - len(train_pairs)
        exp_prec = len(held_pairs) / max(open_space, 1)
        rand_rec, rand_prec = [], []
        for _ in range(args.n_random_closure):
            k = min(n_inf, open_space)
            hits = rng.hypergeometric(len(held_pairs),
                                      max(open_space - len(held_pairs), 0), k)
            rand_rec.append(hits / max(len(held_pairs), 1))
            rand_prec.append(hits / max(k, 1))
        med_rec = float(np.median(rand_rec))
        med_prec = float(np.median(rand_prec))

        qual_rows.append(dict(
            min_paths=mp, n_inferred=n_inf, closure_frac=closure,
            recovery=recovery, precision=precision,
            random_recovery=med_rec, random_precision=med_prec,
            lift_recovery=recovery / med_rec if med_rec > 0 else np.nan,
            lift_precision=precision / med_prec if med_prec > 0 else np.nan,
            perm_p=float(np.mean(np.asarray(rand_prec) >= precision))))
        ref_rows.append(dict(min_paths=mp, open_space=open_space,
                             expected_precision=exp_prec,
                             n_random_draws=args.n_random_closure,
                             random_precision_median=med_prec,
                             random_recovery_median=med_rec))

        # consistency diagnostics + feature matrix at the default operating point
        if mp == 2 or (2 not in args.min_paths and feature_dump is None):
            X, keys, names = build_features(inferred, adj, class_map, corx_set,
                                            amie_lookup, rels, ["R1", "R2", "R3", "R4"])
            feature_dump = (X, keys, names, inferred)

    qual = pd.DataFrame(qual_rows)
    ref = pd.DataFrame(ref_rows)
    os.makedirs(args.outdir, exist_ok=True)
    qual.to_csv(f"{args.outdir}/rule_quality.csv", index=False)
    ref.to_csv(f"{args.outdir}/closure_reference.csv", index=False)

    X, keys, names, inferred = feature_dump
    np.save(f"{args.outdir}/rule_features.npy", X)
    pd.DataFrame(keys, columns=["src", "rel", "dst"]).to_csv(
        f"{args.outdir}/rule_feature_keys.csv", index=False)
    with open(f"{args.outdir}/FEATURE_NAMES.json", "w") as f:
        json.dump(names, f, indent=2)

    mined_df = pd.DataFrame(comp)
    if len(mined_df):
        mined_df["kept"] = mined_df["std_conf"] >= thr
        mined_df.sort_values("std_conf", ascending=False).to_csv(
            f"{args.outdir}/mined_rules.csv", index=False)

    # ------------------------------------------------------------- summary --
    print("=" * 78)
    print(f"mA_02  RULE ENGINE   (seed={args.seed} fold={args.fold})")
    print("=" * 78)
    print(f"  train edges {len(train)} | held-out edges {len(held)}")
    print(f"  drugs {n_drugs} | relations {rels}")
    print(f"  pair x relation space : {possible}")
    print()
    print(f"  MINED RULES (AMIE, train-only threshold = "
          f"q{args.amie_quantile:.2f} of train std_conf = {thr:.3f})")
    print(f"    candidates {len(comp)} -> kept {len(kept)}")
    for m in sorted(kept, key=lambda x: -x["std_conf"])[:8]:
        print(f"      {m['b1']:<24} & {m['b2']:<24} => {m['head']:<24}"
              f" std={m['std_conf']:.3f} pca={m['pca_conf']:.3f}")
    print()
    print("  PRECISION SWEEP (--min-paths)")
    hdr = (f"    {'mp':>3}{'inferred':>10}{'closure':>9}{'recov':>8}{'prec':>8}"
           f"{'rand_prec':>11}{'lift_p':>8}{'perm_p':>8}")
    print(hdr)
    print("    " + "-" * (len(hdr) - 4))
    for _, r in qual.iterrows():
        print(f"    {int(r['min_paths']):>3}{int(r['n_inferred']):>10}"
              f"{r['closure_frac']:>9.3f}{r['recovery']:>8.3f}"
              f"{r['precision']:>8.3f}{r['random_precision']:>11.3f}"
              f"{r['lift_precision']:>8.2f}{r['perm_p']:>8.3f}")
    print()
    print("    Read lift_p, not recov. Recovery near 1.0 on a dense graph means")
    print("    the rule set proposes nearly everything, not that it is accurate.")
    print()

    signs_all = Counter()
    cons_vals = []
    unsigned = 0
    for ds in inferred.values():
        c = Counter(d.sign for d in ds)
        signs_all.update(c)
        cons_vals.append(s_consistency(c))
        if c.get(1, 0) + c.get(-1, 0) == 0:
            unsigned += 1
    cons_vals = np.asarray(cons_vals)
    disagree = float(np.mean((cons_vals < 1.0) & (cons_vals != 0.5)))
    print("  DIRECTIONAL ALGEBRA (at min_paths=2)")
    print(f"    inferred triples          : {len(inferred)}")
    print(f"    derivation signs          : "
          f"+1={signs_all.get(1,0)}  -1={signs_all.get(-1,0)}  0={signs_all.get(0,0)}")
    print(f"    triples with NO signed derivation : {unsigned} "
          f"({unsigned/max(len(inferred),1):.1%}) -> s_consistency = 0.5")
    print(f"    triples where derivations DISAGREE: {disagree:.1%}")
    print(f"    s_consistency: mean={cons_vals.mean():.3f} "
          f"sd={cons_vals.std():.3f} unique={len(np.unique(cons_vals))}")
    if cons_vals.std() < 1e-9:
        print("    !! s_consistency is CONSTANT -- the term is dead again.")
    print()
    print(f"  FEATURE MATRIX  {X.shape}  ({len(names)} features)")
    nzv = [n for n, v in zip(names, X.std(axis=0)) if v < 1e-12]
    print(f"    zero-variance features: {nzv if nzv else 'none'}")
    print(f"\n  written to ./{args.outdir}/")
    print("    rule_quality.csv  closure_reference.csv  mined_rules.csv")
    print("    rule_features.npy  rule_feature_keys.csv  FEATURE_NAMES.json")


if __name__ == "__main__":
    main()
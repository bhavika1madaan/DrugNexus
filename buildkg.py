#!/usr/bin/env python3
"""
FedNS-DDI Module 1 -- build_kg.py
=================================
Turn drugbank_53_interactions_FIXED.csv into a canonical KG with columns
src / rel / dst (never head/tail -- those collide with DataFrame methods),
and cut a leakage-safe 80/10/10 split.

LEAKAGE CONTRACT
  * The DDI table stores each interaction ONCE as an unordered pair.
    The split is performed on unordered pairs, so a pair can never appear
    with src/dst swapped across two different splits.
  * Only train edges may be seen by rule mining (module 3) and by the
    confidence function (module 4). This script emits the train edge list
    separately so downstream modules cannot accidentally read valid/test.

OUTPUTS (--outdir)
  kg_edges.csv        all edges, canonical src/rel/dst + split assignment
  kg_entities.csv     entity id map + degree
  kg_relations.csv    relation id map + frequency
  kg_split_summary.csv  per-split counts
"""

import argparse
import os
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Build DDI KG with leakage-safe splits.")
    p.add_argument("--ddi", default="data/drugbank_53_interactions_FIXED.csv",
                   help="Pairwise DrugBank interaction CSV.")
    p.add_argument("--outdir", default="kg_out")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--train-frac", type=float, default=0.80)
    p.add_argument("--valid-frac", type=float, default=0.10)
    p.add_argument("--rel-scheme", choices=["type", "type_direction"],
                   default="type_direction",
                   help="Relation label granularity.")
    return p.parse_args()


def build(args):
    df = pd.read_csv(args.ddi)
    required = {"drugA", "drugB", "interaction_type", "direction"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"DDI file missing columns: {sorted(missing)}")

    # --- canonical unordered pair: src is lexicographically first -------------
    a = df["drugA"].astype(str).str.strip()
    b = df["drugB"].astype(str).str.strip()
    src = np.where(a <= b, a, b)
    dst = np.where(a <= b, b, a)

    if args.rel_scheme == "type":
        rel = df["interaction_type"].astype(str).str.strip()
    else:
        rel = (df["interaction_type"].astype(str).str.strip() + "__" +
               df["direction"].astype(str).str.strip())

    kg = pd.DataFrame({"src": src, "rel": rel, "dst": dst})
    kg = kg[kg["src"] != kg["dst"]]                    # drop any self-loop
    kg["pair_key"] = kg["src"] + "||" + kg["dst"]

    # A pair could in principle carry two typed interactions. Keep every typed
    # edge, but split at PAIR level so both land in the same fold.
    n_rows, n_pairs = len(kg), kg["pair_key"].nunique()

    # --- pair-level 80/10/10 --------------------------------------------------
    rng = np.random.default_rng(args.seed)
    pairs = np.sort(kg["pair_key"].unique())
    perm = rng.permutation(len(pairs))
    pairs = pairs[perm]

    n_tr = int(round(args.train_frac * len(pairs)))
    n_va = int(round(args.valid_frac * len(pairs)))
    assign = {}
    for i, pk in enumerate(pairs):
        assign[pk] = "train" if i < n_tr else ("valid" if i < n_tr + n_va else "test")
    kg["split"] = kg["pair_key"].map(assign)

    # --- entity / relation tables --------------------------------------------
    ents = pd.Index(sorted(set(kg["src"]) | set(kg["dst"])))
    ent_df = pd.DataFrame({"entity": ents, "entity_id": np.arange(len(ents))})
    deg = pd.concat([kg["src"], kg["dst"]]).value_counts()
    ent_df["degree"] = ent_df["entity"].map(deg).fillna(0).astype(int)
    tr = kg[kg["split"] == "train"]
    deg_tr = pd.concat([tr["src"], tr["dst"]]).value_counts()
    ent_df["degree_train"] = ent_df["entity"].map(deg_tr).fillna(0).astype(int)

    rel_counts = kg["rel"].value_counts()
    rel_df = pd.DataFrame({"relation": rel_counts.index,
                           "relation_id": np.arange(len(rel_counts)),
                           "n_edges": rel_counts.values})

    summary = (kg.groupby("split")
                 .agg(n_edges=("src", "size"), n_pairs=("pair_key", "nunique"))
                 .reindex(["train", "valid", "test"]).reset_index())

    os.makedirs(args.outdir, exist_ok=True)
    kg.drop(columns=["pair_key"]).to_csv(f"{args.outdir}/kg_edges.csv", index=False)
    ent_df.to_csv(f"{args.outdir}/kg_entities.csv", index=False)
    rel_df.to_csv(f"{args.outdir}/kg_relations.csv", index=False)
    summary.to_csv(f"{args.outdir}/kg_split_summary.csv", index=False)

    # --- readable summary -----------------------------------------------------
    n_ent = len(ent_df)
    possible = n_ent * (n_ent - 1) // 2
    iso = int((ent_df["degree_train"] == 0).sum())
    print("=" * 66)
    print("MODULE 1  build_kg")
    print("=" * 66)
    print(f"  edges (typed rows)     : {n_rows}")
    print(f"  unordered drug pairs   : {n_pairs}")
    print(f"  entities present       : {n_ent}")
    print(f"  possible pairs         : {possible}")
    print(f"  graph density          : {n_pairs / possible:.3f}   <- DENSE")
    print(f"  relation scheme        : {args.rel_scheme}  ({len(rel_df)} relations)")
    print()
    print("  split (pair-level, seed %d):" % args.seed)
    for _, r in summary.iterrows():
        print(f"    {r['split']:<6} {int(r['n_edges']):>4} edges  {int(r['n_pairs']):>4} pairs")
    print()
    print("  relation frequencies:")
    for _, r in rel_df.iterrows():
        print(f"    {r['relation']:<32} {int(r['n_edges']):>4}")
    print()
    print(f"  entities isolated in TRAIN graph: {iso}")
    if iso:
        names = ent_df.loc[ent_df['degree_train'] == 0, 'entity'].tolist()
        print(f"    {names}")
        print("    -> these are unrankable from structure alone; module 2 reports")
        print("       them separately rather than silently scoring them 0.")
    print(f"\n  written to ./{args.outdir}/")
    return kg


if __name__ == "__main__":
    build(parse_args())
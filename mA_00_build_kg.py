#!/usr/bin/env python3
"""
FedNS-DDI  mA_00_build_kg.py
============================
Fuse the two frozen artefacts -- decision_points_nsclc.csv (registry side) and
drugbank_53_interactions_FIXED.csv (pharmacology side) -- into ONE knowledge
graph, and freeze it.

ENTITY TYPES
  Drug       DrugBank IDs (DBnnnnn). Agents with no DrugBank interaction row
             have no ID available in the artefacts; they are minted as
             UNMAPPED__<slug> and reported explicitly rather than dropped
             silently, because they are real prescribed agents.
  Patient    P<patient_id>
  Treatment  T<patient_id>_L<decision_line>
  Attribute  Stage_*, Hist_*, EGFR_*, ALK_*, Smoke_*, Sex_*, Class_*, Resp_*,
             Line_*, DClass_*

RELATION ROLES
  target   ddi_* -- the link-prediction task. Held out downstream.
  context  everything else -- ALWAYS in training, never held out.

DIRECTION IS NOT A RELATION
  Collapsing direction into the relation label would double the target relation
  count and make "increase" and "decrease" separate prediction targets. It is
  kept in ddi_edges.csv keyed by (src, rel, dst) for the rule engine.

DERIVED RELATIONS
  co_prescribed(A,B)  drugs co-occurring in >= --min-copresc real regimens
  has_drug_class(D,K) D's modal candidate_regimen_class, >= --min-class-support
                      supporting treatments

FEDERATED SPLIT
  Patients (not decision points) are assigned to hospitals. Stage-based non-IID
  skew: each stage has a home hospital receiving ~--home-frac of its patients,
  the rest spread uniformly at random. Seeded and reproducible.

LEAKAGE NOTE
  has_response encodes the outcome of the treatment node. That is harmless while
  the target is DDI link prediction, but any downstream model predicting
  label_objective_response MUST drop has_response and Resp_* from its view.
  The role column does not protect against this; kg_stats.txt restates it.
"""

import argparse
import os
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


# --------------------------------------------------------------------- CLI --
def parse_args():
    p = argparse.ArgumentParser(
        description="Build and freeze the unified FedNS-DDI knowledge graph.")
    p.add_argument("--decision-points", default="data/decision_points_nsclc.csv")
    p.add_argument("--ddi", default="data/drugbank_53_interactions_FIXED.csv")
    p.add_argument("--outdir", default="kg_frozen")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--min-relation-edges", type=int, default=8,
                   help="Drop any TARGET relation with fewer edges than this.")
    p.add_argument("--min-copresc", type=int, default=2,
                   help="Min real regimens for co_prescribed(A,B).")
    p.add_argument("--min-class-support", type=int, default=2,
                   help="Min treatments supporting has_drug_class(D,K).")
    p.add_argument("--clients", type=int, nargs="+", default=[2, 3, 5])
    p.add_argument("--home-frac", type=float, default=0.70,
                   help="Fraction of a stage's patients sent to its home hospital.")
    return p.parse_args()


# ----------------------------------------------------------------- helpers --
def slug(s):
    """Stable, filesystem- and CSV-safe token for an attribute value."""
    s = str(s).strip()
    s = re.sub(r"[^A-Za-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")


TYPE_TO_REL = {
    "metabolism": "ddi_metabolism",
    "serum_concentration": "ddi_serum_concentration",
    "excretion": "ddi_excretion",
    "absorption": "ddi_absorption",
    "other/unknown": "ddi_other",
}
ALL_TARGET_RELS = ["ddi_metabolism", "ddi_serum_concentration", "ddi_excretion",
                   "ddi_absorption", "ddi_other"]


# -------------------------------------------------------------- drug index --
def build_drug_index(ddi, dp_drugs):
    """name -> DrugBank ID, using the DDI table as the authority.
    Agents absent from it get an explicit UNMAPPED__ id."""
    name2id = {}
    for a, ia, b, ib in zip(ddi["drugA"], ddi["drugbank_id_A"],
                            ddi["drugB"], ddi["drugbank_id_B"]):
        name2id.setdefault(str(a).strip(), str(ia).strip())
        name2id.setdefault(str(b).strip(), str(ib).strip())
    unmapped = []
    for d in dp_drugs:
        if d not in name2id:
            name2id[d] = f"UNMAPPED__{slug(d)}"
            unmapped.append(d)
    return name2id, sorted(unmapped)


# ----------------------------------------------------------------- KG build --
def build(args):
    rng = np.random.default_rng(args.seed)
    dp = pd.read_csv(args.decision_points)
    ddi = pd.read_csv(args.ddi)

    drug_cols = [c for c in dp.columns if c.startswith("cand_drug__")]
    dp_drugs = [c[len("cand_drug__"):] for c in drug_cols]
    name2id, unmapped = build_drug_index(ddi, dp_drugs)

    triples = []          # (src, rel, dst, role)
    ent_type = {}         # entity -> entity_type

    def ent(e, t):
        ent_type.setdefault(e, t)
        return e

    def ctx(s, r, d):
        triples.append((s, r, d, "context"))

    # ---------------------------------------------------- target: DDI edges --
    ddi = ddi.copy()
    ddi["rel"] = ddi["interaction_type"].map(TYPE_TO_REL).fillna("ddi_other")
    ddi["src"] = ddi["drugbank_id_A"].astype(str).str.strip()
    ddi["dst"] = ddi["drugbank_id_B"].astype(str).str.strip()
    # canonicalise unordered pair so src/dst never flip across runs
    flip = ddi["src"] > ddi["dst"]
    ddi.loc[flip, ["src", "dst", "drugA", "drugB"]] = \
        ddi.loc[flip, ["dst", "src", "drugB", "drugA"]].values

    rel_counts = Counter(ddi["rel"])
    dropped = {r: rel_counts.get(r, 0) for r in ALL_TARGET_RELS
               if rel_counts.get(r, 0) < args.min_relation_edges}
    kept_rels = [r for r in ALL_TARGET_RELS if rel_counts.get(r, 0) >= args.min_relation_edges]
    ddi_kept = ddi[ddi["rel"].isin(kept_rels)].copy()

    for s, r, d in zip(ddi_kept["src"], ddi_kept["rel"], ddi_kept["dst"]):
        ent(s, "Drug"); ent(d, "Drug")
        triples.append((s, r, d, "target"))

    # side table: direction keyed by (src, rel, dst) -- NOT folded into rel
    ddi_edges = ddi_kept[["src", "rel", "dst", "interaction_type",
                          "direction", "drugA", "drugB"]].copy()

    # ------------------------------------------------- context: registry side --
    ATTR = [("stage_initial", "Stage_", "has_stage"),
            ("histology", "Hist_", "has_hist"),
            ("egfr_status", "EGFR_", "has_egfr"),
            ("alk_status", "ALK_", "has_alk"),
            ("smoking", "Smoke_", "has_smoking"),
            ("gender", "Sex_", "has_sex")]

    # patient-level attributes: taken once per patient (first decision point);
    # these are baseline fields and are constant within patient by construction
    pat_first = dp.sort_values("decision_line").groupby("patient_id").first()
    for pid, row in pat_first.iterrows():
        p = ent(f"P{pid}", "Patient")
        for col, prefix, rel in ATTR:
            v = row.get(col)
            if pd.isna(v):
                continue
            a = ent(prefix + slug(v), "Attribute")
            ctx(p, rel, a)

    n_treat = 0
    for _, row in dp.iterrows():
        pid, line = row["patient_id"], int(row["decision_line"])
        p = ent(f"P{pid}", "Patient")
        t = ent(f"T{pid}_L{line}", "Treatment")
        n_treat += 1

        ctx(p, "has_treatment", t)
        ctx(t, "at_line", ent(f"Line_{line}", "Attribute"))

        cls = row.get("candidate_regimen_class")
        if pd.notna(cls):
            ctx(t, "of_class", ent("Class_" + slug(cls), "Attribute"))

        rc = row.get("resp_code")
        if pd.notna(rc):
            ctx(t, "has_response", ent("Resp_" + slug(rc), "Attribute"))

        for c, dname in zip(drug_cols, dp_drugs):
            if row[c] == 1:
                ctx(t, "includes_drug", ent(name2id[dname], "Drug"))

    # ------------------------------------------------ derived: co_prescribed --
    pair_regimens = Counter()
    for _, row in dp.iterrows():
        present = [name2id[dn] for c, dn in zip(drug_cols, dp_drugs) if row[c] == 1]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                a, b = sorted((present[i], present[j]))
                pair_regimens[(a, b)] += 1
    n_copresc = 0
    for (a, b), n in sorted(pair_regimens.items()):
        if n >= args.min_copresc:
            ctx(ent(a, "Drug"), "co_prescribed", ent(b, "Drug"))
            n_copresc += 1

    # ----------------------------------------------- derived: has_drug_class --
    drug_class_counts = defaultdict(Counter)
    for _, row in dp.iterrows():
        cls = row.get("candidate_regimen_class")
        if pd.isna(cls):
            continue
        for c, dn in zip(drug_cols, dp_drugs):
            if row[c] == 1:
                drug_class_counts[name2id[dn]][cls] += 1
    n_dclass = 0
    dclass_rows = []
    for did, ctr in sorted(drug_class_counts.items()):
        cls, n = ctr.most_common(1)[0]
        if n >= args.min_class_support:
            ctx(ent(did, "Drug"), "has_drug_class",
                ent("DClass_" + slug(cls), "Attribute"))
            n_dclass += 1
            dclass_rows.append((did, cls, n, sum(ctr.values())))

    # ------------------------------------------------------ federated split --
    patients = sorted(dp["patient_id"].unique())
    pstage = pat_first["stage_initial"].to_dict()
    stages = sorted({s for s in pstage.values() if pd.notna(s)})
    client_rows = []
    stage_sizes = Counter(s for s in pstage.values() if pd.notna(s))
    for K in args.clients:
        # Home hospital per stage. Cyclic assignment is size-blind and can put a
        # majority of patients on one client purely by stage ordering, which is
        # site-size imbalance masquerading as non-IID skew. Assign greedily:
        # largest stage first, to the currently least-loaded hospital. This keeps
        # the label/stage skew while keeping site sizes comparable.
        sub_rng = np.random.default_rng(args.seed + K)
        order = sorted(stages, key=lambda s: (-stage_sizes[s], s))
        load = np.zeros(K, dtype=float)
        home = {}
        for s in order:
            c = int(np.argmin(load))
            home[s] = c
            load[c] += args.home_frac * stage_sizes[s]
        for pid in patients:
            s = pstage.get(pid)
            if pd.isna(s) or s not in home:
                c = int(sub_rng.integers(0, K))
            elif sub_rng.random() < args.home_frac:
                c = home[s]
            else:
                others = [k for k in range(K) if k != home[s]] or [home[s]]
                c = int(others[sub_rng.integers(0, len(others))])
            client_rows.append(dict(K=K, patient_id=pid, client=f"hosp{c}"))
    cmap = pd.DataFrame(client_rows)

    # ------------------------------------------------------------- outputs --
    os.makedirs(args.outdir, exist_ok=True)
    tri = pd.DataFrame(triples, columns=["src", "rel", "dst", "role"])
    tri = tri.drop_duplicates().reset_index(drop=True)
    tri.to_csv(f"{args.outdir}/kg_triples.csv", index=False)
    ddi_edges.to_csv(f"{args.outdir}/ddi_edges.csv", index=False)
    et = pd.DataFrame(sorted(ent_type.items()), columns=["entity", "entity_type"])
    et.to_csv(f"{args.outdir}/entity_types.csv", index=False)
    cmap.to_csv(f"{args.outdir}/patient_client_map.csv", index=False)

    # -------------------------------------------------------- kg_stats.txt --
    L = []
    L.append("=" * 70)
    L.append("FedNS-DDI  FROZEN KNOWLEDGE GRAPH")
    L.append("=" * 70)
    L.append(f"seed={args.seed}  min_relation_edges={args.min_relation_edges}  "
             f"min_copresc={args.min_copresc}  min_class_support={args.min_class_support}")
    L.append("")
    L.append(f"triples total        : {len(tri)}")
    L.append(f"  role=target        : {int((tri['role'] == 'target').sum())}")
    L.append(f"  role=context       : {int((tri['role'] == 'context').sum())}")
    L.append(f"entities total       : {len(et)}")
    for t, n in et["entity_type"].value_counts().items():
        L.append(f"  {t:<18} : {n}")
    L.append("")
    L.append("TARGET RELATIONS")
    for r in ALL_TARGET_RELS:
        n = rel_counts.get(r, 0)
        mark = "KEPT   " if r in kept_rels else "DROPPED"
        L.append(f"  {mark} {r:<28} {n:>4} edges")
    if dropped:
        L.append("")
        L.append(f"  DROPPED for support < {args.min_relation_edges}:")
        for r, n in dropped.items():
            L.append(f"    {r} ({n} edges)")
        if dropped.get("ddi_absorption", None) == 0:
            L.append("    ddi_absorption has ZERO rows in the artefact even though")
            L.append("    'absorption' is in the interaction_type vocabulary. The")
            L.append("    5-way target is therefore a 4-way target in practice.")
    L.append("")
    L.append("CONTEXT RELATIONS")
    ctx_counts = tri[tri["role"] == "context"]["rel"].value_counts()
    for r, n in ctx_counts.items():
        L.append(f"  {r:<28} {n:>5}")
    L.append("")
    L.append("DERIVED RELATIONS")
    L.append(f"  co_prescribed   : {n_copresc} edges "
             f"(from {len(pair_regimens)} co-occurring pairs, "
             f"threshold >= {args.min_copresc} regimens)")
    L.append(f"  has_drug_class  : {n_dclass} edges "
             f"(of {len(drug_class_counts)} drugs seen in regimens, "
             f"threshold >= {args.min_class_support} treatments)")
    L.append("")
    L.append("DRUG ID COVERAGE")
    n_ddi_drugs = len(set(ddi['src']) | set(ddi['dst']))
    L.append(f"  drugs with DrugBank IDs (from DDI table) : {n_ddi_drugs}")
    L.append(f"  regimen agents with NO DrugBank row      : {len(unmapped)}")
    for d in unmapped:
        L.append(f"    UNMAPPED__{slug(d)}   <- {d}")
    L.append("  These are real prescribed agents with zero DrugBank interactions.")
    L.append("  They participate in context relations but can never be a target")
    L.append("  head or tail, so they are unrankable in DDI link prediction.")
    L.append("")
    L.append("FEDERATED CLIENT ASSIGNMENT (patient-level, stage-skewed non-IID)")
    L.append(f"  home_frac={args.home_frac}")
    for K in args.clients:
        sub = cmap[cmap["K"] == K]
        counts = sub["client"].value_counts().sort_index()
        L.append(f"  K={K}: " + "  ".join(f"{c}={n}" for c, n in counts.items()))
        pm = dp[["patient_id", "stage_initial"]].drop_duplicates().merge(
            sub, on="patient_id")
        top = (pm.groupby("stage_initial")["client"]
                 .agg(lambda s: s.value_counts(normalize=True).iloc[0]))
        L.append(f"       modal-stage concentration: "
                 f"min={top.min():.2f} median={top.median():.2f} max={top.max():.2f}")
    L.append("")
    L.append("LEAKAGE WARNING")
    L.append("  has_response / Resp_* encode the treatment outcome. Safe while the")
    L.append("  target is DDI link prediction. Any model predicting")
    L.append("  label_objective_response must drop them from its view.")
    stats = "\n".join(L)
    with open(f"{args.outdir}/kg_stats.txt", "w") as f:
        f.write(stats + "\n")

    print(stats)
    print(f"\nwritten to ./{args.outdir}/")
    print("  kg_triples.csv  ddi_edges.csv  entity_types.csv")
    print("  patient_client_map.csv  kg_stats.txt")


if __name__ == "__main__":
    build(parse_args())

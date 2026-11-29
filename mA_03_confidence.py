#!/usr/bin/env python3
"""
FedNS-DDI  mA_03_confidence.py
==============================
A learned, differentiable per-triple confidence alpha in (0,1) for rule-inferred
DDI edges, replacing the hand-crafted weighted sum.

WHY LEARNED
  The hand-crafted score (s_paths + s_length + s_consistency)/3 is not merely
  suboptimal on this graph, it is partly degenerate:
    * s_length is CONSTANT (all forward-chained derivations have length 2)
    * s_consistency does not predict held-out edges (point-biserial r = -0.012,
      p = 0.54, shuffled-control |r| 95th pct = 0.036)
  So two of its three terms contribute no target signal, and a fixed 1/3 weight
  cannot discover that. A learned gate can, and can drive alpha toward zero to
  SUPPRESS an inferred edge rather than merely down-weight it.

SOFT HISTOGRAM
  Hard binning has zero gradient almost everywhere: an infinitesimal change in
  alpha does not move a hard bin count, so any distribution-alignment term is
  cut off from the head parameters. soft_histogram uses an RBF kernel over bin
  centres, normalised to a strictly positive simplex, so d(hist)/d(alpha) is
  non-zero everywhere and KL flows back into the MLP.

TRAINING SIGNALS
  1. anchor            MSE(alpha, alpha_handcrafted). Keeps the head in the
                       neighbourhood of the interpretable formula and makes the
                       learned-vs-hand-crafted contrast a NESTED comparison.
  2. meta-supervision  Leak-free. A meta-validation split is carved from TRAIN
                       edges only; rules are re-run on the meta-train remainder;
                       an inferred triple is labelled 1 if it reappears in
                       meta-val, 0 if inferred but never recovered, -1 ignored.
                       BCE over labelled entries, averaged over >= 3 splits.
                       Held-out test edges are never involved.

SUPPRESSION
  The output bias is initialised negative so alpha starts small and the
  augmented graph begins numerically close to the un-augmented baseline;
  augmentation must then earn its weight by gradient. An optional L1 penalty on
  alpha makes suppression the default state.
"""

import argparse
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import mA_01_eval_baselines as EV
import mA_02_rules as RL


# ============================================================================
# Model
# ============================================================================

class ConfidenceHead(nn.Module):
    """alpha = sigmoid(MLP(phi)), one hidden Tanh layer.

    Tanh (not ReLU) because the head must be able to represent a smooth,
    monotone-ish function of bounded features, and because a dead ReLU unit on a
    ~1.6k-row dataset is a real risk.
    """

    def __init__(self, n_features, hidden=16, init_bias=-2.0):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(hidden, 1)
        # negative output bias -> alpha starts near sigmoid(-2) ~ 0.12, so the
        # augmented graph begins close to the un-augmented baseline.
        nn.init.zeros_(self.fc2.bias)
        with torch.no_grad():
            self.fc2.bias.fill_(init_bias)

    def forward(self, phi):
        return torch.sigmoid(self.fc2(self.act(self.fc1(phi)))).squeeze(-1)


def soft_histogram(alpha, n_bins=10, tau=None):
    """Differentiable histogram of alpha over [0,1] via an RBF kernel.

    Returns a strictly positive, normalised vector of length n_bins.
    tau defaults to 1/(2*n_bins): wide enough that every bin receives non-zero
    mass from every sample (so no gradient is exactly zero), narrow enough that
    the histogram still resolves the distribution's shape.
    """
    if tau is None:
        tau = 1.0 / (2.0 * n_bins)
    centres = torch.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins,
                             dtype=alpha.dtype, device=alpha.device)
    d = alpha.unsqueeze(-1) - centres.unsqueeze(0)          # (N, n_bins)
    w = torch.exp(-0.5 * (d / tau) ** 2)
    h = w.sum(dim=0)
    return h / h.sum()


def kl_div(q, p, eps=1e-12):
    """KL(q || p) with p detached -- p is a target, not a thing to optimise."""
    p = p.detach()
    q = q + eps
    p = p + eps
    q = q / q.sum()
    p = p / p.sum()
    return torch.sum(q * (torch.log(q) - torch.log(p)))


# ============================================================================
# Leak-free meta-supervision
# ============================================================================

def _chain_and_featurise(edge_df, class_map, corx, corx_set, drug_ids, rels,
                         min_paths, amie_min_support, amie_quantile):
    """Run AMIE mining + forward chaining on one edge set and featurise it.

    Returns (X, canonical_keys, feature_names). Features and the graph they are
    derived from always come from the SAME pass -- see make_meta_dataset.
    """
    tuples = list(zip(edge_df["src"], edge_df["rel"], edge_df["dst"],
                      edge_df["direction"]))
    sym = EV.symmetrize([(a, r, b) for a, r, b, _ in tuples])
    mined, _, _ = EV.mine_amie_rules(sym, drug_ids, rels, None,
                                     min_support=amie_min_support)
    comp = [m for m in mined if m["kind"] == "comp"]
    thr = (float(np.quantile([m["std_conf"] for m in comp], amie_quantile))
           if comp else 1.0)
    kept = [m for m in comp if m["std_conf"] >= thr]
    amie_lookup = {}
    for m in mined:
        a, b = amie_lookup.get(m["head"], (0.0, 0.0))
        amie_lookup[m["head"]] = (max(a, m["std_conf"]), max(b, m["pca_conf"]))

    inferred, adj, _ = RL.forward_chain(tuples, class_map, corx,
                                        min_paths=min_paths, mined_rules=kept)
    X, keys, names = RL.build_features(inferred, adj, class_map, corx_set,
                                       amie_lookup, rels, ["R1", "R2", "R3", "R4"])
    # collapse both orientations of each undirected pair to one row
    seen, keep, ckeys = set(), [], []
    for i, (a, r, c) in enumerate(keys):
        k = (min(a, c), r, max(a, c))
        if k not in seen:
            seen.add(k)
            keep.append(i)
            ckeys.append(k)
    return X[keep], ckeys, names


def make_meta_dataset(train_edges, class_map, corx, corx_set, drug_ids, rels,
                      n_splits=3, meta_frac=0.2, min_paths=2, seed=0,
                      amie_min_support=3, amie_quantile=0.75):
    """Leak-free meta-supervision: features and labels from the SAME pass.

    THE TRAP THIS AVOIDS
      Labelling inferred triples against the FULL train graph's feature matrix
      yields ZERO usable positives. Forward chaining drops triples already known
      in train, so every meta-val edge -- which is by definition a train edge --
      is absent from that matrix. Positives and scored rows end up disjoint sets
      and the BCE term degenerates to an all-negative target, which drives the
      head to output ~0 everywhere and makes alpha ANTI-correlated with truth.

    So for each meta-split we re-run the engine on the meta-train remainder and
    featurise THAT pass, where meta-val edges are genuinely inferred-but-unknown
    and can carry label 1.

      label 1  inferred on meta-train and present in meta-val
      label 0  inferred and not in meta-val
      label -1 not inferred at all (absent from the matrix, never scored)

    Returns (X, y, feature_names). Test edges are never touched.
    """
    Xs, ys, names = [], [], None
    n_folds = int(round(1.0 / meta_frac))
    for s in range(n_splits):
        folds = EV.make_folds(train_edges[["src", "rel", "dst"]],
                              n_folds=n_folds, seed=seed + 100 + s)
        mtrain = train_edges[folds != 0]
        mval = train_edges[folds == 0]
        X, keys, names = _chain_and_featurise(
            mtrain, class_map, corx, corx_set, drug_ids, rels,
            min_paths, amie_min_support, amie_quantile)
        mval_set = {(min(a, b), r, max(a, b))
                    for a, r, b in zip(mval["src"], mval["rel"], mval["dst"])}
        y = np.array([1.0 if k in mval_set else 0.0 for k in keys])
        Xs.append(X)
        ys.append(y)
    return np.vstack(Xs), np.concatenate(ys), names


# ============================================================================
# Training
# ============================================================================

def train_head(phi, alpha_hand, meta_y, n_features, hidden=16,
               lambda_anchor=1.0, lambda_meta=1.0, lambda_l1=0.0,
               lambda_kl=0.0, target_hist=None, epochs=300, lr=0.01,
               seed=0, verbose=False):
    torch.manual_seed(seed)
    head = ConfidenceHead(n_features, hidden=hidden)
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    labelled = meta_y >= 0
    bce = nn.BCELoss(reduction="mean")

    hist_log = []
    for ep in range(epochs):
        opt.zero_grad()
        alpha = head(phi)
        loss = lambda_anchor * ((alpha - alpha_hand) ** 2).mean()
        if lambda_meta > 0 and labelled.any():
            loss = loss + lambda_meta * bce(alpha[labelled].clamp(1e-6, 1 - 1e-6),
                                            meta_y[labelled])
        if lambda_l1 > 0:
            loss = loss + lambda_l1 * alpha.mean()
        if lambda_kl > 0 and target_hist is not None:
            loss = loss + lambda_kl * kl_div(soft_histogram(alpha), target_hist)
        loss.backward()
        opt.step()
        if verbose and ep % 50 == 0:
            hist_log.append((ep, float(loss)))
    return head, hist_log


# ============================================================================
# Unit tests
# ============================================================================

def test_gradient_flows_through_soft_histogram():
    """A KL term on the soft histogram must reach the head parameters."""
    torch.manual_seed(0)
    head = ConfidenceHead(6, hidden=8)
    phi = torch.randn(64, 6)
    target = torch.ones(10) / 10
    alpha = head(phi)
    loss = kl_div(soft_histogram(alpha, n_bins=10), target)
    loss.backward()
    grads = {n: p.grad for n, p in head.named_parameters()}
    assert all(g is not None for g in grads.values()), "some parameters got no grad"
    norms = {n: float(g.norm()) for n, g in grads.items()}
    assert all(v > 0 for v in norms.values()), f"zero gradient somewhere: {norms}"

    # contrast: hard binning kills the path entirely
    head2 = ConfidenceHead(6, hidden=8)
    a2 = head2(phi)
    hard = torch.histc(a2.detach(), bins=10, min=0, max=1)
    hard = hard / hard.sum()
    # hard is detached from the graph by construction -> no grad_fn
    assert hard.grad_fn is None, "hard histogram unexpectedly differentiable"
    return norms


def test_head_can_represent_handcrafted(n=1500, epochs=1200, tol=1e-3):
    """The head must be able to FIT the hand-crafted formula.

    Without this, 'learned beats hand-crafted' could just mean the hand-crafted
    function lies outside the hypothesis class -- an unfair, non-nested contrast.
    """
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    phi = torch.rand(n, 3, generator=g)
    target = phi.mean(dim=1)                       # (s_paths+s_length+s_cons)/3
    head = ConfidenceHead(3, hidden=16, init_bias=0.0)
    opt = torch.optim.Adam(head.parameters(), lr=0.02)
    for _ in range(epochs):
        opt.zero_grad()
        mse = ((head(phi) - target) ** 2).mean()
        mse.backward()
        opt.step()
    with torch.no_grad():
        final = float(((head(phi) - target) ** 2).mean())
    assert final < tol, f"head cannot represent hand-crafted formula: MSE={final:.5f}"
    return final


def test_alpha_can_suppress(threshold=0.05):
    """alpha must be able to reach < 0.05 on low-support triples.

    This is the suppression mechanism: fixed-weight augmentation performs BELOW
    the un-augmented baseline, so the confidence function must be able to switch
    an inferred edge off, not merely shrink it.
    """
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)
    n = 800
    support = torch.rand(n, 1, generator=g)
    phi = torch.cat([support, torch.rand(n, 3, generator=g)], dim=1)
    y = (support.squeeze(-1) > 0.5).float()        # low support -> should be off
    head = ConfidenceHead(4, hidden=16)
    opt = torch.optim.Adam(head.parameters(), lr=0.02)
    bce = nn.BCELoss()
    for _ in range(800):
        opt.zero_grad()
        loss = bce(head(phi).clamp(1e-6, 1 - 1e-6), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        a = head(phi)
    low = a[support.squeeze(-1) < 0.2]
    assert low.min() < threshold, f"min alpha on low support = {low.min():.4f}"
    return float(low.min()), float(low.mean()), float(a.max())


def run_tests():
    print("=" * 74)
    print("mA_03  UNIT TESTS")
    print("=" * 74)
    norms = test_gradient_flows_through_soft_histogram()
    print("  [PASS] gradients flow: KL -> soft_histogram -> head parameters")
    for k, v in norms.items():
        print(f"           grad norm {k:<12} = {v:.3e}")
    print("           hard histogram has grad_fn None (the path it would cut)")
    mse = test_head_can_represent_handcrafted()
    print(f"  [PASS] head represents hand-crafted formula: MSE = {mse:.2e}")
    print("           -> learned-vs-hand-crafted is a NESTED comparison")
    lo, mean_lo, mx = test_alpha_can_suppress()
    print(f"  [PASS] suppression reachable: min alpha = {lo:.4f} "
          f"(mean on low-support {mean_lo:.4f}, max overall {mx:.4f})")
    print()


# ============================================================================
# Driver
# ============================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Learned differentiable rule confidence.")
    p.add_argument("--kg", default="kg_frozen/kg_triples.csv")
    p.add_argument("--ddi-edges", default="kg_frozen/ddi_edges.csv")
    p.add_argument("--entity-types", default="kg_frozen/entity_types.csv")
    p.add_argument("--features", default="rules_engine/rule_features.npy")
    p.add_argument("--feature-keys", default="rules_engine/rule_feature_keys.csv")
    p.add_argument("--feature-names", default="rules_engine/FEATURE_NAMES.json")
    p.add_argument("--outdir", default="conf_out")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split-seed", type=int, default=0,
                   help="fixed seed used only to define the outer train/test folds")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--lambda-anchor", type=float, default=1.0)
    p.add_argument("--lambda-meta", type=float, default=1.0)
    p.add_argument("--lambda-l1", type=float, default=0.0)
    p.add_argument("--meta-splits", type=int, default=3)
    p.add_argument("--min-paths", type=int, default=2)
    p.add_argument("--canonicalise", action="store_true", default=True,
                   help="Collapse both orientations of a pair to one row.")
    p.add_argument("--tests-only", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    run_tests()
    if args.tests_only:
        return

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    kg = pd.read_csv(args.kg)
    et = pd.read_csv(args.entity_types)
    edges = pd.read_csv(args.ddi_edges)
    drug_ids = sorted(et.loc[et["entity_type"] == "Drug", "entity"])
    rels = sorted(edges["rel"].unique())
    class_map = dict(kg.loc[kg["rel"] == "has_drug_class", ["src", "dst"]].values)
    corx = [tuple(x) for x in kg.loc[kg["rel"] == "co_prescribed",
                                     ["src", "dst"]].values]

    X = np.load(args.features)
    keys = pd.read_csv(args.feature_keys)
    names = json.load(open(args.feature_names))

    # ---- canonicalise both orientations to one row ------------------------
    canon_key = [(min(a, b), r, max(a, b))
                 for a, r, b in keys[["src", "rel", "dst"]].values]
    if args.canonicalise:
        seen, idx_keep, ckeys = set(), [], []
        for i, k in enumerate(canon_key):
            if k not in seen:
                seen.add(k)
                idx_keep.append(i)
                ckeys.append(k)
        X = X[idx_keep]
        canon_key = ckeys

    # ---- drop dead features -----------------------------------------------
    sd = X.std(axis=0)
    dead = [n for n, s in zip(names, sd) if s < 1e-12]
    keep_cols = [i for i, s in enumerate(sd) if s >= 1e-12]
    Xk = X[:, keep_cols]
    kept_names = [names[i] for i in keep_cols]

    # standardise (fit on this matrix only; it is train-derived)
    mu, sg = Xk.mean(0), Xk.std(0) + 1e-9
    phi = torch.tensor((Xk - mu) / sg, dtype=torch.float32)

    # ---- hand-crafted alpha, on the ORIGINAL unstandardised columns -------
    i_p, i_l, i_c = (names.index("s_paths"), names.index("s_length"),
                     names.index("s_consistency"))
    alpha_hand_np = (X[:, i_p] + X[:, i_l] + X[:, i_c]) / 3.0
    alpha_hand = torch.tensor(alpha_hand_np, dtype=torch.float32)

    # ---- meta dataset from TRAIN edges only -------------------------------
    corx_set = {tuple(sorted(c)) for c in corx}
    folds = EV.make_folds(edges[["src", "rel", "dst"]], n_folds=args.n_folds,
                          seed=args.split_seed)
    train_edges = edges[folds != args.fold]
    Xm, ym, meta_names = make_meta_dataset(
        train_edges, class_map, corx, corx_set, drug_ids, rels,
        n_splits=args.meta_splits, min_paths=args.min_paths, seed=args.seed)

    # the meta matrix must be reduced and standardised exactly like phi
    Xm_k = Xm[:, keep_cols]
    phi_m = torch.tensor((Xm_k - mu) / sg, dtype=torch.float32)
    meta_y = torch.tensor(ym, dtype=torch.float32)
    alpha_hand_m = torch.tensor(
        (Xm[:, i_p] + Xm[:, i_l] + Xm[:, i_c]) / 3.0, dtype=torch.float32)

    n_pos = int((meta_y == 1).sum())
    n_neg = int((meta_y == 0).sum())
    n_ign = 0

    # ---- train on the meta dataset, then apply to the full-train matrix ---
    head, _ = train_head(phi_m, alpha_hand_m, meta_y, phi_m.shape[1],
                         hidden=args.hidden, lambda_anchor=args.lambda_anchor,
                         lambda_meta=args.lambda_meta, lambda_l1=args.lambda_l1,
                         epochs=args.epochs, lr=args.lr, seed=args.seed)
    with torch.no_grad():
        alpha = head(phi).numpy()

    # ---- falsification trio: learned vs constant vs shuffled --------------
    held = {(min(a, b), r, max(a, b))
            for a, r, b in edges[folds == args.fold][["src", "rel", "dst"]].values}
    y_true = np.array([k in held for k in canon_key], dtype=float)
    import scipy.stats as st

    def pb(v):
        if np.std(v) < 1e-12:
            return 0.0, 1.0
        r, p = st.pointbiserialr(y_true, v)
        return float(r), float(p)

    rng = np.random.default_rng(args.seed)
    r_learn, p_learn = pb(alpha)
    r_hand, p_hand = pb(alpha_hand_np)
    shuf = [abs(pb(rng.permutation(alpha))[0]) for _ in range(200)]
    shuf95 = float(np.percentile(shuf, 95))

    os.makedirs(args.outdir, exist_ok=True)
    out = pd.DataFrame({"src": [k[0] for k in canon_key],
                        "rel": [k[1] for k in canon_key],
                        "dst": [k[2] for k in canon_key],
                        "alpha_learned": alpha,
                        "alpha_handcrafted": alpha_hand_np,
                        "held_out_true": y_true})
    out.to_csv(f"{args.outdir}/alpha.csv", index=False)
    pd.DataFrame([dict(arm="learned", r=r_learn, p=p_learn),
                  dict(arm="handcrafted", r=r_hand, p=p_hand),
                  dict(arm="shuffled_95pct_abs_r", r=shuf95, p=np.nan)]).to_csv(
        f"{args.outdir}/falsification.csv", index=False)

    print("=" * 74)
    print(f"mA_03  CONFIDENCE HEAD   (seed={args.seed} fold={args.fold})")
    print("=" * 74)
    print(f"  inferred triples        : {len(canon_key)}"
          f"{'  (canonicalised)' if args.canonicalise else ''}")
    print(f"  features used           : {len(kept_names)} of {len(names)}")
    print(f"  dropped (zero variance) : {dead if dead else 'none'}")
    print()
    print(f"  META-SUPERVISION ({args.meta_splits} splits, TRAIN edges only)")
    print(f"    meta rows (features+labels from SAME pass) : {len(meta_y)}")
    print(f"    label 1 (recovered in meta-val)           : {n_pos} "
          f"({n_pos/max(len(meta_y),1):.1%})")
    print(f"    label 0 (inferred, not recovered)         : {n_neg}")
    print()
    print("  ALPHA DISTRIBUTION")
    for nm, v in (("learned", alpha), ("hand-crafted", alpha_hand_np)):
        print(f"    {nm:<14} min={v.min():.4f} q25={np.percentile(v,25):.4f} "
              f"med={np.median(v):.4f} q75={np.percentile(v,75):.4f} "
              f"max={v.max():.4f} sd={v.std():.4f}")
    print(f"    learned alpha < 0.05  : {(alpha < 0.05).mean():.1%} of triples "
          f"(suppression actually exercised)")
    print()
    print("  FALSIFICATION TRIO vs held-out edges (point-biserial r)")
    print(f"    learned      r={r_learn:+.4f}  p={p_learn:.4g}")
    print(f"    hand-crafted r={r_hand:+.4f}  p={p_hand:.4g}")
    print(f"    shuffled     |r| 95th pct = {shuf95:.4f}")
    verdict = ("SEPARABLE from shuffled" if abs(r_learn) > shuf95
               else "NOT separable from shuffled -- do not claim it works")
    print(f"    verdict: learned is {verdict}")
    print(f"\n  written to ./{args.outdir}/alpha.csv, falsification.csv")


if __name__ == "__main__":
    main()
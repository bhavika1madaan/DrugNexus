#!/usr/bin/env python3
"""mA_06_experiment_v2.py -- GPU, bug-fixed paired experiment driver for FedNS-DDI.

Same arms, same shared outer folds (split_seed=0), same seeds (17,29,41), same
filtered ranking over all drug entities and same patient-cluster bootstrap as
mA_06_experiment.py. Differences (all applied identically to every arm, so the
paired comparisons stay paired):

BUG FIXES
  1. Federated confidence head (F2/F3) is now part of the global state: it is
     loaded by every client each round, trained locally and FedAvg-aggregated
     (weighted by each client's inferred-edge count), as in mA_05. Previously a
     fresh ConfidenceHead() was created inside every client every round.
  2. Hand-crafted alpha is computed PER FOLD from that fold's training graph,
     using mA_02's formula alpha = (s_paths + s_length + s_consistency)/3, with
     s_consistency from DrugBank increase/decrease signs. Previously every fold
     looked alpha up in fold-0's conf_out/alpha.csv. Federated F1 uses the same
     formula on each client's own training subgraph.

TRAINING FIXES (under-training was the main reason C0/F* sat at/below random)
  * device = cuda when available; fully vectorised batches (no Python loops
    over pairs); mini-batches (default 256) instead of one 2048 full batch.
  * reciprocal training triples (b, r, a) for every (a, r, b): DDI relations are
    symmetric and the evaluation ranks BOTH directions, but the old code only
    ever trained one.
  * larger dim / more negatives / more epochs / more federated rounds (CLI).

REFERENCE ARMS (evaluated with the SAME filtered protocol over all drugs)
  RND  random scores, AA  Adamic-Adar on the fold's training DDI graph.
  (mA_01's 0.121 / 0.580 use a different candidate set, so they are not
  directly comparable to mA_06 numbers.)

The query drug itself is removed from its own candidate list (no self-DDIs exist;
the old evaluator left it in, which mostly hurts AA, whose self-score is maximal).
Ranking uses the mean-rank tie convention (1 + #greater + 0.5 * #ties) for all
arms so that tie-heavy scorers like AA are not flattered.
"""
from __future__ import annotations
import argparse, json, math, os, random, time
from collections import defaultdict, Counter
from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))
DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ models
class RotatE(nn.Module):
    def __init__(self, n_ent, n_rel, dim, gamma):
        super().__init__(); self.dim = dim; self.gamma = gamma
        self.ent = nn.Parameter(torch.empty(n_ent, 2 * dim))
        self.rel_phase = nn.Parameter(torch.empty(n_rel, dim))
        r = (gamma + 2.0) / dim
        nn.init.uniform_(self.ent, -r, r); nn.init.uniform_(self.rel_phase, -np.pi, np.pi)

    def score(self, h, r, t):
        he = self.ent[h]; te = self.ent[t]; ph = self.rel_phase[r]
        hr, hi = he[..., :self.dim], he[..., self.dim:]
        tr, ti = te[..., :self.dim], te[..., self.dim:]
        rc, rs = torch.cos(ph), torch.sin(ph)
        rr = hr * rc - hi * rs; ri = hr * rs + hi * rc
        return self.gamma - torch.sqrt((rr - tr).pow(2) + (ri - ti).pow(2) + 1e-9).sum(-1)

    def score_all(self, h, r, cand):
        """h,r: [Q]; cand: [C] -> [Q, C]"""
        he = self.ent[h]; ph = self.rel_phase[r]; te = self.ent[cand]
        hr, hi = he[:, :self.dim], he[:, self.dim:]
        rc, rs = torch.cos(ph), torch.sin(ph)
        rr = (hr * rc - hi * rs)[:, None, :]; ri = (hr * rs + hi * rc)[:, None, :]
        tr, ti = te[None, :, :self.dim], te[None, :, self.dim:]
        return self.gamma - torch.sqrt((rr - tr).pow(2) + (ri - ti).pow(2) + 1e-9).sum(-1)


class ConfidenceHead(nn.Module):
    def __init__(self, hidden=16):
        super().__init__(); self.net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.constant_(self.net[-1].bias, -1.5)
    def forward(self, x): return torch.sigmoid(self.net(x)).squeeze(-1)


class ScalarGate(nn.Module):
    def __init__(self, g0=.5):
        super().__init__(); self.logit = nn.Parameter(torch.tensor(math.log(g0 / (1 - g0)), dtype=torch.float32))
    def forward(self): return torch.sigmoid(self.logit)


# ------------------------------------------------------------- structural
class Structural:
    def __init__(self, drug_ids, edges):
        self.idx = {d: i for i, d in enumerate(drug_ids)}; n = len(drug_ids)
        A = np.zeros((n, n), dtype=np.float32)
        for a, _, b in edges:
            if a in self.idx and b in self.idx and a != b:
                i, j = self.idx[a], self.idx[b]; A[i, j] = A[j, i] = 1.0
        self.A = A; self.deg = A.sum(1); self.CN = A @ A
        w = np.zeros(n, np.float32); z = self.deg > 0; w[z] = 1 / np.log1p(self.deg[z])
        self.AA = (A * w[None, :]) @ A.T
        self.AA_t = torch.tensor(self.AA, device=DEV)

    def feats(self, a, b):
        i, j = self.idx[a], self.idx[b]
        return float(self.AA[i, j]), float(self.CN[i, j]), float(self.deg[i] + self.deg[j])


def feature_frame(edges, structural):
    if len(edges) == 0: return np.zeros((0, 3), np.float32)
    return np.asarray([structural.feats(a, b) for a, _, b in edges.itertuples(index=False, name=None)], np.float32)


def hand_alpha_struct(phi):
    """Old structural proxy (kept only for the inner learned-head anchor)."""
    if len(phi) == 0: return np.empty(0, np.float32)
    out = [(phi[:, j] - phi[:, j].min()) / (phi[:, j].max() - phi[:, j].min() + 1e-9) for j in range(phi.shape[1])]
    return np.mean(np.vstack(out), 0).astype(np.float32)


# --------------------------------------------------------------- rules
def load_signs(root):
    e = pd.read_csv(os.path.join(root, 'ddi_edges.csv'))
    sgn = {}
    for r in e.itertuples(index=False):
        s = 1 if str(r.direction).lower() == 'increase' else (-1 if str(r.direction).lower() == 'decrease' else 0)
        sgn[(min(r.src, r.dst), r.rel, max(r.src, r.dst))] = s
    return sgn


def infer_rules(ddi_train, min_paths=2, signs=None):
    """Identical candidate generation to mA_06.infer_rules, plus per-edge
    derivation statistics for the per-fold hand-crafted alpha (bug fix 2).
    Returns (inferred_df, hand_alpha array aligned to rows)."""
    edges = list(ddi_train.itertuples(index=False, name=None)); by = defaultdict(list)
    for a, r, b in edges: by[a].append((r, b)); by[b].append((r, a))
    cnt = defaultdict(int); sign_paths = defaultdict(Counter)
    sg = signs or {}
    for mid, outs in by.items():
        for r1, a in outs:
            for r2, b in outs:
                if a != b:
                    cnt[(a, r1, r2, b)] += 1
                    s = sg.get((min(a, mid), r1, max(a, mid)), 0) * sg.get((min(mid, b), r2, max(mid, b)), 0)
                    sign_paths[(a, r1, b)][s] += 1
    observed = {(min(a, b), r, max(a, b)) for a, r, b in edges}; out = []; seen = set()
    for (a, r1, r2, b), c in cnt.items():
        if c < min_paths: continue
        k = (min(a, b), r1, max(a, b))
        if k not in observed and k not in seen:
            seen.add(k); out.append((a, r1, b))
    df = pd.DataFrame(out, columns=['src', 'rel', 'dst']) if out else pd.DataFrame(columns=['src', 'rel', 'dst'])
    if not out: return df, np.empty(0, np.float32)
    npaths = np.array([sum(sign_paths[t].values()) for t in out], float)
    mx = npaths.max()
    s_paths = np.log1p(npaths) / np.log1p(mx) if mx > 0 else np.zeros_like(npaths)
    s_len = np.full(len(out), 0.5)                      # every derivation is 2-hop
    s_cons = []
    for t in out:
        c = sign_paths[t]; tot = c.get(1, 0) + c.get(-1, 0)
        s_cons.append(0.5 if tot == 0 else max(c.get(1, 0), c.get(-1, 0)) / tot)
    alpha = ((s_paths + s_len + np.array(s_cons)) / 3.0).astype(np.float32)
    return df, alpha


def make_folds(ddi, n_folds, seed):
    keys = [tuple(sorted((a, b))) for a, b in zip(ddi.src, ddi.dst)]
    uniq = sorted(set(keys)); rng = np.random.default_rng(seed); perm = rng.permutation(len(uniq))
    fmap = {uniq[p]: i % n_folds for i, p in enumerate(perm)}
    return np.array([fmap[k] for k in keys])


def train_learned_head(train_ddi, outer_inferred, seed, structural, min_paths, head_epochs, signs):
    """Unchanged cross-fitting logic from mA_06 (inner split of the training fold)."""
    if len(outer_inferred) == 0: return np.empty(0, np.float32)
    if len(train_ddi) < 6: return np.full(len(outer_inferred), .5, np.float32)
    inner = make_folds(train_ddi, 5, seed + 991)
    a = train_ddi[inner != 0].copy(); b = train_ddi[inner == 0].copy()
    inner_s = Structural(list(structural.idx.keys()), list(a.itertuples(index=False, name=None)))
    inf, _ = infer_rules(a, min_paths, signs)
    if len(inf) == 0: return np.full(len(outer_inferred), .5, np.float32)
    X = feature_frame(inf, inner_s); mu = X.mean(0); sd = X.std(0) + 1e-6; Xs = (X - mu) / sd
    held = {(min(x, y), r, max(x, y)) for x, r, y in b.itertuples(index=False, name=None)}
    y = np.array([1.0 if (min(a0, b0), r, max(a0, b0)) in held else 0.0 for a0, r, b0 in inf.itertuples(index=False, name=None)], np.float32)
    torch.manual_seed(seed)
    head = ConfidenceHead(16); opt = torch.optim.Adam(head.parameters(), lr=0.02)
    xt = torch.tensor(Xs); yt = torch.tensor(y); hand_inner = torch.tensor(hand_alpha_struct(X))
    for _ in range(head_epochs):
        p = head(xt); loss = F.binary_cross_entropy(p, yt) + 0.25 * ((p - hand_inner) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    Xo = (feature_frame(outer_inferred, structural) - mu) / sd
    with torch.no_grad(): al = head(torch.tensor(Xo, dtype=torch.float32)).numpy()
    return np.clip(al, 0, 1).astype(np.float32)


# ------------------------------------------------------------- training
class Index:
    def __init__(self, entities, rels, drug_ids):
        self.e2i = {e: i for i, e in enumerate(entities)}; self.r2i = {r: i for i, r in enumerate(rels)}
        self.drugs = list(drug_ids); self.didx = {d: i for i, d in enumerate(self.drugs)}
        self.cand = torch.tensor([self.e2i[d] for d in self.drugs], device=DEV)
        st = torch.full((len(entities),), -1, dtype=torch.long)
        for d, i in self.didx.items(): st[self.e2i[d]] = i
        self.to_struct = st.to(DEV)


def triples_tensor(triples, w, ix, feats, reciprocal):
    s = [ix.e2i[a] for a, _, _ in triples]; r = [ix.r2i[x] for _, x, _ in triples]; t = [ix.e2i[b] for _, _, b in triples]
    w = list(w); f = list(feats); m = list(range(len(triples)))
    if reciprocal:
        s, t = s + t, t + s; r = r + r; w = w + w; f = f + f; m = m + m
    return (torch.tensor(s, device=DEV), torch.tensor(r, device=DEV), torch.tensor(t, device=DEV),
            torch.tensor(w, dtype=torch.float32, device=DEV), torch.tensor(np.asarray(f, np.float32).reshape(-1, 3), device=DEV),
            torch.tensor(m, device=DEV))


def sample_neg(dst, cand, n_neg, gen):
    idx = torch.randint(0, len(cand), (len(dst), n_neg), generator=gen, device='cpu').to(DEV)
    neg = cand[idx]; mask = neg.eq(dst[:, None])
    while mask.any():
        neg[mask] = cand[torch.randint(0, len(cand), (int(mask.sum()),), generator=gen, device='cpu').to(DEV)]; mask = neg.eq(dst[:, None])
    return neg


def row_norm(x, eps=1e-8):
    mn = x.min(-1, keepdim=True).values; mx = x.max(-1, keepdim=True).values
    return (x - mn) / (mx - mn).clamp_min(eps)


def batch_loss(model, gate, structural, ix, s, r, t, neg, w, adv_temp, fusion):
    ps = model.score(s, r, t); ns = model.score(s[:, None], r[:, None], neg)
    if fusion:
        si = ix.to_struct[s]; aa_p = structural.AA_t[si, ix.to_struct[t]]; aa_n = structural.AA_t[si[:, None], ix.to_struct[neg]]
        g = gate(); all_s = g * row_norm(torch.cat([ps[:, None], ns], 1)) + (1 - g) * row_norm(torch.cat([aa_p[:, None], aa_n], 1))
    else:
        all_s = torch.cat([ps[:, None], ns], 1)
    pos, negs = all_s[:, 0], all_s[:, 1:]
    aw = F.softmax(adv_temp * negs.detach(), 1)
    per = F.softplus(-pos) + (aw * F.softplus(negs)).sum(1)
    return (w * per).sum() / w.sum().clamp_min(1e-8)


def train_central(train_ddi, inferred, alpha_vals, ix, n_ent, n_rel, structural, args, seed, fusion=False):
    trip = list(train_ddi.itertuples(index=False, name=None)) + list(inferred.itertuples(index=False, name=None))
    w = [1.0] * len(train_ddi) + [float(x) for x in alpha_vals]
    s, r, t, w, _, _ = triples_tensor(trip, w, ix, np.zeros((len(trip), 3)), args.reciprocal)
    model = RotatE(n_ent, n_rel, args.dim, args.gamma).to(DEV); gate = ScalarGate(args.init_g).to(DEV)
    pars = list(model.parameters()) + list(gate.parameters())
    opt = torch.optim.Adam(pars, lr=args.lr); gen = torch.Generator().manual_seed(seed + 7001)
    n = len(s); bs = min(args.batch, n)
    for ep in range(args.epochs):
        perm = torch.randperm(n, generator=gen).to(DEV)
        for st in range(0, n, bs):
            b = perm[st:st + bs]
            neg = sample_neg(t[b], ix.cand, args.n_neg, gen)
            loss = batch_loss(model, gate, structural, ix, s[b], r[b], t[b], neg, w[b], args.adv_temp, fusion)
            if fusion: loss = loss + args.gate_reg * (gate() - 0.5).pow(2)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pars, 2.0); opt.step()
    return model, gate


# ------------------------------------------------------------- evaluation
def filter_sets(all_ddi):
    filt = defaultdict(set)
    for a, r, b in all_ddi.itertuples(index=False, name=None): filt[(a, r)].add(b); filt[(b, r)].add(a)
    return filt


def evaluate_scores(score_fn, test_ddi, all_ddi, ix):
    """score_fn(query_entities:list, rels:list) -> np.ndarray [Q, n_drugs]."""
    filt = filter_sets(all_ddi); qs, rs, tg, keys = [], [], [], []
    for s, r, t in test_ddi.itertuples(index=False, name=None):
        if s not in ix.didx or t not in ix.didx: continue
        for q, tgt in ((s, t), (t, s)):
            qs.append(q); rs.append(r); tg.append(tgt); keys.append((s, r, t, q, tgt))
    if not qs: return metrics_from_ranks(np.array([])), [], np.array([])
    S = score_fn(qs, rs); ranks = np.empty(len(qs))
    for i, (q, r, tgt) in enumerate(zip(qs, rs, tg)):
        mask = np.ones(len(ix.drugs), bool)
        for o in filt.get((q, r), ()):
            if o != tgt and o in ix.didx: mask[ix.didx[o]] = False
        mask[ix.didx[tgt]] = False
        if q in ix.didx: mask[ix.didx[q]] = False          # a drug is never its own interaction partner
        ts = S[i, ix.didx[tgt]]; row = S[i, mask]
        ranks[i] = 1 + np.sum(row > ts) + 0.5 * np.sum(row == ts)
    return metrics_from_ranks(ranks), keys, ranks


def rotate_score_fn(model, ix, gate=None, fusion=False, structural=None):
    def fn(qs, rs):
        with torch.no_grad():
            h = torch.tensor([ix.e2i[q] for q in qs], device=DEV); r = torch.tensor([ix.r2i[x] for x in rs], device=DEV)
            sc = model.score_all(h, r, ix.cand)
            if fusion:
                aa = structural.AA_t[ix.to_struct[h]]
                g = gate(); sc = g * row_norm(sc) + (1 - g) * row_norm(aa)
            return sc.float().cpu().numpy()
    return fn


def aa_score_fn(structural, ix):
    return lambda qs, rs: np.stack([structural.AA[structural.idx[q]] for q in qs])


def random_score_fn(ix, seed):
    rng = np.random.default_rng(seed)
    return lambda qs, rs: rng.random((len(qs), len(ix.drugs)))


def metrics_from_ranks(r):
    if len(r) == 0: return {'MRR': np.nan, 'Hits@1': np.nan, 'Hits@3': np.nan, 'Hits@10': np.nan}
    return {'MRR': float(np.mean(1 / r)), 'Hits@1': float(np.mean(r <= 1)), 'Hits@3': float(np.mean(r <= 3)), 'Hits@10': float(np.mean(r <= 10))}


def patient_drug_sets(kg):
    tr = kg[kg.rel.eq('has_treatment')][['src', 'dst']]; inc = kg[kg.rel.eq('includes_drug')][['src', 'dst']]
    t2d = defaultdict(set)
    for t, d in inc.itertuples(index=False): t2d[t].add(d)
    p2d = defaultdict(set)
    for p, t in tr.itertuples(index=False): p2d[p].update(t2d[t])
    return p2d


def patient_values(metric, ranks, keys, p2d):
    by = defaultdict(list)
    for i, (s, r, t, q, tgt) in enumerate(keys):
        for p, ds in p2d.items():
            if q in ds and tgt in ds: by[p].append(ranks[i])
    k = None if metric == 'MRR' else int(metric.split('@')[1])
    return {p: float(np.mean(1 / np.array(v))) if k is None else float(np.mean(np.array(v) <= k)) for p, v in by.items()}


# --------------------------------------------------------------- federated
@dataclass
class Client:
    name: str; drugs: List[str]; train_ddi: pd.DataFrame; rules: pd.DataFrame; hand: np.ndarray


def assignments(kg, pm, k):
    pp = pm[pm.K.eq(k)].copy(); t2d = defaultdict(set)
    for t, d in kg[kg.rel.eq('includes_drug')][['src', 'dst']].itertuples(index=False): t2d[t].add(d)
    out = {}
    for c in sorted(pp.client.unique()):
        pats = [f'P{int(x)}' for x in pp.loc[pp.client.eq(c), 'patient_id']]
        drugs = set()
        for t in kg[kg.rel.eq('has_treatment') & kg.src.isin(pats)].dst: drugs.update(t2d[t])
        out[c] = sorted(drugs)
    return out


def soft_hist(v, B=10, sigma=.06):
    if v.numel() == 0: return torch.ones(B, device=v.device) / B
    c = torch.linspace(0, 1, B, device=v.device); q = torch.exp(-(v[:, None] - c[None, :]).pow(2) / (2 * sigma * sigma)).mean(0)
    return q / q.sum().clamp_min(1e-8)


def local_client_train(g, client, ix, n_ent, n_rel, structural, args, seed, mode, target_hist):
    model = RotatE(n_ent, n_rel, args.dim, args.gamma).to(DEV)
    model.load_state_dict({'ent': g['ent'], 'rel_phase': g['rel_phase']})
    head = None
    if mode in ('learned', 'learned_kl'):
        head = ConfidenceHead().to(DEV); head.load_state_dict(g['conf'])        # BUG FIX 1: persisted head
    inf = client.rules
    trip = list(client.train_ddi.itertuples(index=False, name=None)) + list(inf.itertuples(index=False, name=None))
    if not trip: return None
    feats = np.vstack([feature_frame(client.train_ddi, structural), feature_frame(inf, structural)])
    mu = feats.mean(0); sd = feats.std(0) + 1e-6; feats = (feats - mu) / sd
    base_w = [1.0] * len(client.train_ddi) + ([float(x) for x in client.hand] if mode == 'hand' else [1.0] * len(inf))
    s, r, t, w, ft, m = triples_tensor(trip, base_w, ix, feats, args.reciprocal)
    is_inf = m >= len(client.train_ddi)
    cand = torch.tensor([ix.e2i[d] for d in client.drugs], device=DEV) if client.drugs else ix.cand
    pars = list(model.parameters()) + (list(head.parameters()) if head else [])
    opt = torch.optim.Adam(pars, lr=args.lr); gen = torch.Generator().manual_seed(seed)
    n = len(s); bs = min(args.batch, n)
    inf_feats = torch.tensor(feats[len(client.train_ddi):], dtype=torch.float32, device=DEV)
    p_ref = torch.tensor(target_hist, dtype=torch.float32, device=DEV) if target_hist is not None else None
    for _ in range(args.local_epochs):
        perm = torch.randperm(n, generator=gen).to(DEV)
        for st in range(0, n, bs):
            b = perm[st:st + bs]; ww = w[b]
            if head is not None: ww = torch.where(is_inf[b], head(ft[b]), torch.ones_like(ww))
            neg = sample_neg(t[b], cand, args.n_neg, gen)
            ps = model.score(s[b], r[b], t[b]); ns = model.score(s[b, None], r[b, None], neg)
            adv = F.softmax(args.adv_temp * ns.detach(), 1); per = F.softplus(-ps) + (adv * F.softplus(ns)).sum(1)
            loss = (ww * per).sum() / ww.sum().clamp_min(1e-8)
            if mode == 'learned_kl' and p_ref is not None and len(inf):
                q = soft_hist(head(inf_feats)); loss = loss + args.fed_kl * (q * (q.clamp_min(1e-8).log() - p_ref.clamp_min(1e-8).log())).sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pars, 2.0); opt.step()
    touch = torch.zeros(n_ent, device=DEV); touch.index_add_(0, s, torch.ones_like(s, dtype=torch.float32)); touch.index_add_(0, t, torch.ones_like(t, dtype=torch.float32))
    rc = torch.bincount(r, minlength=n_rel).float()
    with torch.no_grad():
        if head is not None and len(inf):
            a = head(inf_feats); hist = soft_hist(a).cpu().numpy(); fin = a.cpu().numpy()
        else:
            hist = np.ones(10) / 10; fin = client.hand.copy() if mode == 'hand' else np.empty(0, np.float32)
    return dict(ent=model.ent.detach().clone(), rel=model.rel_phase.detach().clone(), touch=touch, rc=rc,
                conf={k: v.detach().clone() for k, v in head.state_dict().items()} if head else None,
                hist=hist, n_inf=len(inf), alpha=fin)


def fed_aggregate(g, states):
    E = g['ent'].clone(); num = torch.zeros_like(E); den = torch.zeros(E.shape[0], device=DEV)
    for st in states: num += st['ent'] * st['touch'][:, None]; den += st['touch']
    mk = den > 0; E[mk] = num[mk] / den[mk, None]
    R = g['rel_phase'].clone(); rn = torch.zeros_like(R); rd = torch.zeros(R.shape[0], device=DEV)
    for st in states: rn += st['rel'] * st['rc'][:, None]; rd += st['rc']
    mr = rd > 0; R[mr] = rn[mr] / rd[mr, None]
    new = {'ent': E, 'rel_phase': R, 'conf': g['conf']}
    hs = [st for st in states if st['conf'] is not None]
    if hs:                                                               # BUG FIX 1: FedAvg of the head
        wts = np.array([max(1, st['n_inf']) for st in hs], float); wts /= wts.sum()
        new['conf'] = {k: sum(float(wi) * st['conf'][k] for wi, st in zip(wts, hs)) for k in hs[0]['conf']}
    return new


def run_federated(train_ddi, k, mode, kg, pm, ix, n_ent, n_rel, structural, args, seed, signs):
    clients = []
    for c, drugs in assignments(kg, pm, k).items():
        td = train_ddi[train_ddi.src.isin(drugs) & train_ddi.dst.isin(drugs)].copy()
        if mode == 'baseline': rules, hand = pd.DataFrame(columns=['src', 'rel', 'dst']), np.empty(0, np.float32)
        else: rules, hand = infer_rules(td, args.min_paths, signs)          # BUG FIX 2: client-local per-fold alpha
        clients.append(Client(c, drugs, td, rules, hand))
    base = RotatE(n_ent, n_rel, args.dim, args.gamma).to(DEV)
    g = {'ent': base.ent.detach().clone(), 'rel_phase': base.rel_phase.detach().clone(),
         'conf': {k_: v.to(DEV) for k_, v in ConfidenceHead().state_dict().items()}}
    target = None; states = []
    for rnd in range(args.rounds):
        states = [x for x in (local_client_train(g, c, ix, n_ent, n_rel, structural, args, seed + 10000 * rnd + i, mode, target)
                              for i, c in enumerate(clients)) if x is not None]
        if mode == 'learned_kl':
            ev = np.array([max(1, x['n_inf']) for x in states], float); qs = np.array([x['hist'] for x in states]); target = (ev[:, None] * qs).sum(0) / ev.sum()
        g = fed_aggregate(g, states)
    model = RotatE(n_ent, n_rel, args.dim, args.gamma).to(DEV); model.load_state_dict({'ent': g['ent'], 'rel_phase': g['rel_phase']})
    al = [x['alpha'] for x in states if len(x['alpha'])]
    return model, (np.concatenate(al) if al else np.empty(0, np.float32))


# ------------------------------------------------------------ stats
def summarize_bootstrap(raw, outdir, reps, seed):
    rows = []
    for (arm, K), g in raw.groupby(['arm', 'K'], dropna=False):
        for metric in ['MRR', 'Hits@1', 'Hits@3', 'Hits@10']:
            maps = [json.loads(x) for x in g[f'{metric}_patients'].dropna()]
            pats = sorted(set().union(*[set(m) for m in maps])) if maps else []
            # same statistic as mA_06: mean over runs of (mean over that run's patients in the sample)
            M = np.array([[m.get(p, np.nan) for m in maps] for p in pats], float) if pats else np.zeros((0, 0))
            V = np.nan_to_num(M); C = (~np.isnan(M)).astype(float)
            def stat(idx):
                s = V[idx].sum(0); c = C[idx].sum(0); ok = c > 0
                return float((s[ok] / c[ok]).mean()) if ok.any() else np.nan
            if pats:
                mean = stat(np.arange(len(pats))); rng = np.random.default_rng(seed + sum((i + 1) * ord(ch) for i, ch in enumerate(f'{arm}|{K}|{metric}')) % 100000)
                boots = [stat(rng.integers(0, len(pats), len(pats))) for _ in range(reps)]
                lo, hi = np.nanpercentile(boots, [2.5, 97.5])
            else:
                mean = float(g[metric].mean()); lo = hi = np.nan
            rows.append({'arm': arm, 'K': K, 'metric': metric, 'mean': mean, 'query_mean': float(g[metric].mean()),
                         'bootstrap_ci_lo': float(lo), 'bootstrap_ci_hi': float(hi), 'n_runs': len(g), 'bootstrap_unit': 'patient'})
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'summary.csv'), index=False)


def comparison_table(raw, outdir):
    rows = []; arms = sorted(raw.arm.unique())
    central = [a for a in arms if not a.startswith('F')]
    fams = [(central, 0)] + [([a for a in arms if a.startswith('F')] + ['RND', 'AA'], K) for K in (2, 3, 5)]
    for fam, K in fams:
        for A in fam:
            for B in fam:
                if A >= B: continue
                a = raw[(raw.arm == A) & ((raw.K == K) | (A in ('RND', 'AA') and K != 0) & (raw.K == 0))]
                b = raw[(raw.arm == B) & ((raw.K == K) | (B in ('RND', 'AA') and K != 0) & (raw.K == 0))]
                for m in ['MRR', 'Hits@1', 'Hits@3', 'Hits@10']:
                    aa = a.set_index(['seed', 'fold'])[m]; bb = b.set_index(['seed', 'fold'])[m]; ix = aa.index.intersection(bb.index)
                    d = (aa.loc[ix] - bb.loc[ix]).to_numpy(float); d = d[np.isfinite(d)]
                    if len(d) >= 2:
                        try: p = stats.wilcoxon(d).pvalue
                        except Exception: p = np.nan
                        sd = float(np.std(d, ddof=1)); n = len(d); ci = stats.t.ppf(.975, n - 1) * sd / math.sqrt(n)
                        rows.append(dict(A=A, B=B, K=K, metric=m, delta_A_minus_B=float(d.mean()), CI_lo=float(d.mean() - ci), CI_hi=float(d.mean() + ci), p=p, wins=int((d > 0).sum()), n=n))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, 'comparisons.csv'), index=False)


# -------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=ROOT); ap.add_argument('--outdir', default=os.path.join(ROOT, 'mA_06_v2_out'))
    ap.add_argument('--seeds', default='17,29,41'); ap.add_argument('--folds', type=int, default=5); ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--arms', default='RND,AA,C0,C1,C2,C3,C4,C5,C6,F0,F1,F2,F3'); ap.add_argument('--ks', default='2,3,5')
    ap.add_argument('--only-fold', type=int, default=None); ap.add_argument('--only-seed', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=200); ap.add_argument('--local-epochs', type=int, default=5); ap.add_argument('--rounds', type=int, default=25)
    ap.add_argument('--dim', type=int, default=128); ap.add_argument('--n-neg', type=int, default=64); ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--gamma', type=float, default=6.0); ap.add_argument('--adv-temp', type=float, default=1.0)
    ap.add_argument('--no-reciprocal', dest='reciprocal', action='store_false')
    ap.add_argument('--init-g', type=float, default=.5); ap.add_argument('--gate-reg', type=float, default=.05); ap.add_argument('--fed-kl', type=float, default=.5)
    ap.add_argument('--min-paths', type=int, default=2); ap.add_argument('--head-epochs', type=int, default=60); ap.add_argument('--bootstrap-reps', type=int, default=500)
    ap.add_argument('--tune', action='store_true', help='evaluate on an INNER split of each training fold (no outer test edges touched)')
    ap.add_argument('--no-summary', action='store_true')
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True); seeds = [int(x) for x in args.seeds.split(',')]
    arms = args.arms.split(','); Ks = [int(k) for k in args.ks.split(',')]
    kg = pd.read_csv(os.path.join(args.root, 'kg_frozen', 'kg_triples.csv')); ent = pd.read_csv(os.path.join(args.root, 'kg_frozen', 'entity_types.csv'))
    pm = pd.read_csv(os.path.join(args.root, 'kg_frozen', 'patient_client_map.csv'))
    ddi = kg[kg.role.eq('target')][['src', 'rel', 'dst']].drop_duplicates().reset_index(drop=True)
    entities = ent.entity.tolist(); rels = sorted(set(kg.rel) | set(ddi.rel)); drug_ids = ent.loc[ent.entity_type.eq('Drug'), 'entity'].tolist()
    ix = Index(entities, rels, drug_ids); signs = load_signs(args.root); p2d = patient_drug_sets(kg)
    raw_path = os.path.join(args.outdir, 'raw_results.csv')
    cols = ['arm', 'fold', 'seed', 'K', 'MRR', 'Hits@1', 'Hits@3', 'Hits@10', 'n_test_queries', 'seconds', 'alpha_n', 'alpha_mean', 'alpha_std',
            'MRR_patients', 'Hits@1_patients', 'Hits@3_patients', 'Hits@10_patients']
    if not os.path.exists(raw_path): pd.DataFrame(columns=cols).to_csv(raw_path, index=False)
    raw = pd.read_csv(raw_path); done = set(map(tuple, raw[['arm', 'fold', 'seed', 'K']].astype(str).values.tolist()))
    folds = make_folds(ddi, args.folds, args.split_seed)
    print(f'device={DEV} | DDI edges={len(ddi)} drugs={len(drug_ids)} | args={vars(args)}', flush=True)
    t0 = time.time()
    for seed in seeds:
        if args.only_seed is not None and seed != args.only_seed: continue
        for fold in range(args.folds):
            if args.only_fold is not None and fold != args.only_fold: continue
            train = ddi[folds != fold].copy(); test = ddi[folds == fold].copy(); eval_all = ddi
            if args.tune:                                       # inner validation inside the training fold
                inner = make_folds(train, 5, 1000 + fold); test = train[inner == 0].copy(); train = train[inner != 0].copy(); eval_all = pd.concat([train, test])
            structural = Structural(drug_ids, list(train.itertuples(index=False, name=None)))
            inferred, hand = infer_rules(train, args.min_paths, signs)
            const = float(hand.mean()) if len(hand) else 1.0
            shuf = np.random.default_rng(seed + fold * 101).permutation(hand) if len(hand) else hand
            learned = None
            specs = {'C1': np.ones(len(inferred), np.float32), 'C2': np.full(len(inferred), const, np.float32), 'C3': shuf, 'C4': hand}
            for arm in arms:
                fed = arm.startswith('F'); klist = Ks if fed else [0]
                for K in klist:
                    key = (arm, str(fold), str(seed), str(K))
                    if key in done: continue
                    t1 = time.time(); alpha = np.empty(0)
                    if arm == 'RND': fn = random_score_fn(ix, seed * 1000 + fold)
                    elif arm == 'AA': fn = aa_score_fn(structural, ix)
                    elif not fed:
                        if arm in ('C5', 'C6'):
                            if learned is None: learned = train_learned_head(train, inferred, seed + fold, structural, args.min_paths, args.head_epochs, signs)
                            alpha = learned
                        elif arm == 'C0': alpha = np.empty(0)
                        else: alpha = specs[arm]
                        inf = inferred if arm != 'C0' else inferred.iloc[:0]
                        seed_all(seed * 100000 + fold)
                        model, gate = train_central(train, inf, alpha, ix, len(entities), len(rels), structural, args, seed + fold, fusion=(arm == 'C6'))
                        fn = rotate_score_fn(model, ix, gate, arm == 'C6', structural)
                    else:
                        mode = {'F0': 'baseline', 'F1': 'hand', 'F2': 'learned', 'F3': 'learned_kl'}[arm]
                        seed_all(seed * 100000 + fold * 100 + K)
                        model, alpha = run_federated(train, K, mode, kg, pm, ix, len(entities), len(rels), structural, args, seed, signs)
                        fn = rotate_score_fn(model, ix)
                    met, keys, ranks = evaluate_scores(fn, test, eval_all, ix)
                    row = {'arm': arm, 'fold': fold, 'seed': seed, 'K': K, **met, 'n_test_queries': len(ranks), 'seconds': round(time.time() - t1, 2),
                           'alpha_n': len(alpha), 'alpha_mean': float(np.mean(alpha)) if len(alpha) else np.nan, 'alpha_std': float(np.std(alpha)) if len(alpha) else np.nan}
                    for m in met: row[m + '_patients'] = json.dumps(patient_values(m, ranks, keys, p2d))
                    pd.DataFrame([row], columns=cols).to_csv(raw_path, mode='a', header=False, index=False); done.add(key)
                    print(f'[{time.time()-t0:7.1f}s] seed={seed} fold={fold} {arm:>3} K={K} MRR={met["MRR"]:.4f} H@1={met["Hits@1"]:.4f} H@10={met["Hits@10"]:.4f} ({row["seconds"]}s)', flush=True)
    raw = pd.read_csv(raw_path)
    if not args.no_summary and len(raw):
        summarize_bootstrap(raw, args.outdir, args.bootstrap_reps, 1234); comparison_table(raw, args.outdir)
        print(raw.groupby(['arm', 'K'])[['MRR', 'Hits@1', 'Hits@3', 'Hits@10']].mean().round(4).to_string())
    print(f'DONE in {time.time()-t0:.1f}s -> {args.outdir}')


if __name__ == '__main__': main()

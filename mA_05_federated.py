#!/usr/bin/env python3
"""FedNS-DDI mA_05_federated.py

Federated RotatE + structural fusion with masked entity aggregation, and a
DIFFERENTIABLE confidence-histogram KL alignment term with a mandatory lambda
sweep (lambda=0 is the control arm).

--------------------------------------------------------------------------
WHAT CHANGED AND WHY
--------------------------------------------------------------------------
The previous version of this file contained no KL term at all, while
run_all.sh Step 5 is labelled "FEDERATED + KL ALIGNMENT" and passes
`--lambdas 0,0.1,0.5,1.0,2.0`. That flag was not in the argparse, so the step
exited with argparse error code 2 before training started. Under
`set -euo pipefail` the whole pipeline aborts there.

The project dossier records two objections to the original KL design. They are
answered differently, and the difference matters:

  (1) "The KL term had no gradient path: confidence came from combinatorial
      path counts and hard histogram binning, neither differentiable."

      FIXED, and the fix is real. Confidence here is already produced by
      `ConfidenceHead`, a small MLP over structural features, so alpha is
      differentiable w.r.t. its parameters. The only remaining break was the
      histogram. `soft_histogram()` below replaces hard bin assignment with a
      temperature-controlled softmax over bin centres, so d(KL)/d(alpha) is
      well defined and gradients reach the ConfidenceHead.

  (2) "Conceptually unjustified: if one client's graph is genuinely denser,
      its confidence values should be higher. Forcing histograms to match
      destroys real signal rather than correcting miscalibration."

      NOT FIXED BY MAKING IT DIFFERENTIABLE, and this file does not pretend
      otherwise. Two things reduce the damage without resolving the argument:
        - clients are aligned to the size-weighted MEAN of all client
          histograms (a moving consensus), not to a fixed external target, so
          a denser client pulls the reference toward itself in proportion to
          its own inferred-edge count;
        - lambda=0 is run as an explicit control arm in the same sweep, so
          "does alignment help?" is measured rather than assumed.

      If lambda=0 wins the sweep, the honest conclusion is that confidence
      alignment does not help on this graph. That is a reportable result, and
      given the dossier's own well-powered negative finding it is a likely one.

WIRE POLICY (changed, read this before claiming privacy properties)
  Parameter tensors are aggregated as before. In ADDITION, when lambda > 0
  each client transmits a B-bin histogram of its inferred-edge confidences so
  the server can form the consensus reference. That is an aggregate summary of
  alphas, not raw alphas and not triples or rules, but it is strictly more
  than parameters. The earlier blanket claim "no alphas are transmitted" is
  false for lambda > 0 and has been corrected in the printed policy line.
  At lambda = 0 no histogram is sent and the old claim holds exactly.

SELECTION WARNING
  The sweep evaluates every lambda on the same held-out fold. Picking the best
  lambda by that number and then reporting that number is selection on the
  test fold. `--select-lambda` therefore defaults to the control (0.0). Choose
  a different value only from a validation split, or report the whole sweep.
"""
from __future__ import annotations
import argparse, copy, os, random, sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

EV = None
KL_EPS = 1e-8


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class RotatE(nn.Module):
    def __init__(self, n_ent, n_rel, dim=32, gamma=6.0):
        super().__init__(); self.n_ent=n_ent; self.n_rel=n_rel; self.dim=dim; self.gamma=gamma
        self.ent=nn.Parameter(torch.empty(n_ent,2*dim)); self.rel_phase=nn.Parameter(torch.empty(n_rel,dim))
        nn.init.uniform_(self.ent,-0.05,0.05); nn.init.uniform_(self.rel_phase,-np.pi,np.pi)

    def score(self, h, r, t):
        he=self.ent[h]; te=self.ent[t]; ph=self.rel_phase[r]
        hr,hi=he[...,:self.dim],he[...,self.dim:]; tr,ti=te[...,:self.dim],te[...,self.dim:]
        rc,rs=torch.cos(ph),torch.sin(ph)
        rr=hr*rc-hi*rs; ri=hr*rs+hi*rc
        return self.gamma-torch.sqrt((rr-tr).pow(2)+(ri-ti).pow(2)+1e-9).sum(-1)


class ConfidenceHead(nn.Module):
    def __init__(self, hidden=12):
        super().__init__(); self.net=nn.Sequential(nn.Linear(3,hidden),nn.Tanh(),nn.Linear(hidden,1))
        nn.init.constant_(self.net[-1].bias,-2.0)

    def forward(self, x): return torch.sigmoid(self.net(x)).squeeze(-1)


class ScalarGate(nn.Module):
    def __init__(self, g0=.5):
        super().__init__(); self.logit=nn.Parameter(torch.tensor(np.log(g0/(1-g0)),dtype=torch.float32))

    def forward(self): return torch.sigmoid(self.logit)


# ---------------------------------------------------------------------------
# Differentiable confidence-histogram alignment
# ---------------------------------------------------------------------------
def bin_centres(n_bins: int, device=None) -> torch.Tensor:
    """Centres of n_bins equal-width bins on (0, 1)."""
    return torch.linspace(0.5 / n_bins, 1.0 - 0.5 / n_bins, n_bins, device=device)


def soft_histogram(alpha: torch.Tensor, n_bins: int, tau: float) -> torch.Tensor:
    """Temperature-softened histogram of alpha values on (0, 1).

    THIS IS THE FIX FOR THE MISSING GRADIENT PATH.

    Hard binning (`torch.histc`, bucketize, or a Python loop over bin edges) is
    piecewise constant: moving an alpha within its bin changes nothing, and
    moving it across a boundary is a step. The derivative is zero almost
    everywhere and undefined at the edges, so no gradient ever reaches the
    ConfidenceHead and the KL term is decorative.

    Here each alpha_i is assigned to bins by a softmax over squared distance to
    the bin centres:

        w_ib = softmax_b( -(alpha_i - c_b)^2 / tau )
        p_b  = (1/N) * sum_i w_ib

    Every alpha contributes smoothly to every bin, so dp_b/dalpha_i is nonzero
    and finite. As tau -> 0 this converges to the hard histogram; tau around
    0.02-0.05 is a reasonable working range for B=10 bins.

    Returns a length-n_bins tensor summing to 1, carrying gradient to `alpha`.
    """
    if alpha.numel() == 0:
        return torch.full((n_bins,), 1.0 / n_bins, device=alpha.device)
    c = bin_centres(n_bins, device=alpha.device)
    logits = -((alpha.unsqueeze(1) - c.unsqueeze(0)) ** 2) / max(tau, 1e-6)
    w = torch.softmax(logits, dim=1)
    p = w.mean(dim=0)
    return p / p.sum().clamp_min(KL_EPS)


def kl_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """KL(p || q) for two discrete distributions over the same bins.

    p is the client's current (differentiable) histogram; q is the broadcast
    consensus reference and is treated as a constant. Both are clamped before
    the log so an empty bin cannot produce inf or nan.
    """
    p = p.clamp_min(KL_EPS); q = q.clamp_min(KL_EPS)
    p = p / p.sum(); q = q / q.sum()
    return (p * (p.log() - q.log())).sum()


class Structural:
    def __init__(self, drug_ids, edges):
        self.drug_ids=list(drug_ids); self.idx={d:i for i,d in enumerate(drug_ids)}; n=len(drug_ids)
        A=np.zeros((n,n),np.float32)
        for a,_,b in edges:
            if a in self.idx and b in self.idx and a!=b: A[self.idx[a],self.idx[b]]=A[self.idx[b],self.idx[a]]=1
        self.A=A; self.deg=A.sum(1); self.CN=A@A
        w=np.zeros(n,np.float32); z=self.deg>0; w[z]=1/np.log1p(self.deg[z]); self.AA=(A*w[None,:])@A.T

    def feats(self, a, b):
        i,j=self.idx[a],self.idx[b]; return [float(self.AA[i,j]),float(self.CN[i,j]),float(self.deg[i]+self.deg[j])]


@dataclass
class Client:
    name: str
    patients: List[str]
    treatments: List[str]
    drugs: List[str]
    train_ddi: pd.DataFrame
    rules: List[Tuple[str,str,str,str]]
    triples: List[Tuple[str,str,str]]
    n_touch: np.ndarray
    rel_count: np.ndarray


def load_data(root, k=None):
    kg=pd.read_csv(os.path.join(root,'kg_triples.csv'))
    ent=pd.read_csv(os.path.join(root,'entity_types.csv'))
    ddi=kg[kg.role.eq('target')][['src','rel','dst']].drop_duplicates().reset_index(drop=True)
    pm=pd.read_csv(os.path.join(root,'patient_client_map.csv'))
    # Honour --k instead of silently taking the largest partition. The previous
    # version always used pm.K.max(), so `--k 2` and `--k 3` were accepted and
    # then ignored; every run was really K=5.
    available=sorted(pm.K.unique())
    if k is None:
        chosen=max(available)
    elif k in available:
        chosen=k
    else:
        raise SystemExit(f'ERROR: --k {k} not present in patient_client_map.csv (available: {available})')
    pm=pm[pm.K.eq(chosen)].copy()
    return kg,ent,ddi,pm,chosen


def build_private_assignments(kg, pm):
    patient_client=dict(zip('P'+pm.patient_id.astype(str),pm.client.astype(str)))
    pt=defaultdict(set); trt_drug=defaultdict(set)
    for p,t in kg[kg.rel.eq('has_treatment')][['src','dst']].itertuples(index=False):
        if p in patient_client: pt[patient_client[p]].add((p,t))
    for t,d in kg[kg.rel.eq('includes_drug')][['src','dst']].itertuples(index=False): trt_drug[t].add(d)
    out={}
    for c in sorted(pm.client.unique()):
        pats=sorted([f'P{x}' for x in pm.loc[pm.client.eq(c),'patient_id'].astype(int)])
        trs=sorted({t for p,t in pt[c]})
        drugs=sorted({d for t in trs for d in trt_drug[t]})
        out[c]=(pats,trs,drugs)
    return out


def local_rule_inference(ddi_train, structural, min_paths=2):
    # Lightweight client-local 2-hop composition rules. The rule set is learned
    # independently from the client's DDI relations, never shared.
    edges=list(ddi_train.itertuples(index=False,name=None)); by_mid=defaultdict(list)
    for a,r,b in edges:
        by_mid[a].append((r,b)); by_mid[b].append((r,a))
    counts=defaultdict(int)
    for mid,outs in by_mid.items():
        for r1,a in outs:
            for r2,b in outs:
                if a==b: continue
                counts[(a,r1,r2,b)] += 1
    inferred=[]
    known={(min(a,b),r,max(a,b)) for a,r,b in edges}
    for (a,r1,r2,b),cnt in counts.items():
        if cnt < min_paths: continue
        k=(min(a,b),r1,max(a,b))
        if a!=b and k not in known: inferred.append((a,r1,b,'local_2hop'))
    seen=set(); out=[]
    for x in inferred:
        k=(min(x[0],x[2]),x[1],max(x[0],x[2]))
        if k not in seen: seen.add(k); out.append(x)
    return out


def make_struct_feats(triples, struct, device):
    rows=[]
    for a,r,b in triples:
        if a in struct.idx and b in struct.idx: rows.append(struct.feats(a,b))
        else: rows.append([0.,0.,0.])
    return torch.tensor(rows,dtype=torch.float32,device=device)


def local_step(global_state, client: Client, maps, structural, args, seed, lam, p_ref):
    """One client's local training round.

    `lam` is the KL alignment weight for this sweep arm; `p_ref` is the
    consensus histogram broadcast by the server (None in round 1, or whenever
    lam == 0). Returns the usual state plus this client's own histogram and
    diagnostics.
    """
    seed_all(seed)
    model=RotatE(maps['n_ent'],maps['n_rel'],args.dim,args.gamma)
    head=ConfidenceHead(); gate=ScalarGate()
    state={k:v.clone() for k,v in global_state.items() if k in model.state_dict()}
    model.load_state_dict(state,strict=False)
    if 'conf_state' in global_state: head.load_state_dict(global_state['conf_state'])
    if 'gate_state' in global_state: gate.load_state_dict(global_state['gate_state'])
    device=torch.device('cpu'); model.to(device); head.to(device); gate.to(device)

    triples=list(client.train_ddi.itertuples(index=False,name=None)) + [(a,r,b) for a,r,b,_ in client.rules]
    inferred_mask=np.array([0]*len(client.train_ddi)+[1]*len(client.rules),bool)
    src=torch.tensor([maps['e'][a] for a,_,_ in triples],dtype=torch.long)
    rel=torch.tensor([maps['r'][r] for _,r,_ in triples],dtype=torch.long)
    dst=torch.tensor([maps['e'][b] for _,_,b in triples],dtype=torch.long)
    feats=make_struct_feats(triples,structural,device)

    # Rows of `feats` belonging to rule-inferred edges. The alignment histogram
    # is computed over ALL of them every step, not over whatever happens to
    # land in the current minibatch: a histogram of a few dozen sampled alphas
    # is too noisy to align against.
    inf_rows=torch.tensor(np.flatnonzero(inferred_mask),dtype=torch.long)
    has_inferred=inf_rows.numel()>0
    use_kl=bool(lam>0.0 and has_inferred and p_ref is not None)
    q_ref=None if not use_kl else p_ref.detach().clone()

    opt=torch.optim.Adam(list(model.parameters())+list(head.parameters())+list(gate.parameters()),lr=args.lr)
    all_drug=torch.tensor([maps['e'][d] for d in maps['drugs']],dtype=torch.long)
    kl_log=[]

    for ep in range(args.epochs):
        order=torch.randperm(len(src))
        for st in range(0,len(src),args.batch):
            ix=order[st:st+args.batch]; ps=src[ix]; pr=rel[ix]; pt=dst[ix]
            pscore=model.score(ps,pr,pt)
            neg=all_drug[torch.randint(0,len(all_drug),(len(ix),args.n_neg))]
            nh=ps[:,None].expand_as(neg); nr=pr[:,None].expand_as(neg)
            nscore=model.score(nh.reshape(-1),nr.reshape(-1),neg.reshape(-1)).view(len(ix),args.n_neg)
            adv=F.softmax(args.adv_temp*nscore.detach(),dim=1)
            pos_loss=F.softplus(-pscore)
            neg_loss=(adv*F.softplus(nscore)).sum(1)
            w=torch.ones(len(ix))
            inf=inferred_mask[ix.numpy()]
            if inf.any(): w=w.clone(); w[torch.tensor(inf)]=head(feats[ix][torch.tensor(inf)])
            weighted=(w*(pos_loss+neg_loss)).sum()/w.sum().clamp_min(1e-8)

            aa=feats[:,0]; aa_n=(aa-aa.min())/(aa.max()-aa.min()+1e-8)
            rs=pscore.detach(); rs_n=(rs-rs.min())/(rs.max()-rs.min()+1e-8)
            g=gate(); fused=g*rs_n+(1-g)*aa_n[ix]
            loss=weighted+args.gate_reg*((fused-rs_n)**2).mean()

            if use_kl:
                alpha_all=head(feats[inf_rows])                 # differentiable
                p_loc=soft_histogram(alpha_all,args.kl_bins,args.kl_tau)
                kl=kl_divergence(p_loc,q_ref)
                loss=loss+lam*kl
                kl_log.append(float(kl.detach()))

            opt.zero_grad(); loss.backward(); opt.step()

    # Post-round histogram and alpha summary for this client.
    with torch.no_grad():
        if has_inferred:
            a_fin=head(feats[inf_rows])
            p_fin=soft_histogram(a_fin,args.kl_bins,args.kl_tau).detach()
            a_mean=float(a_fin.mean()); a_std=float(a_fin.std(unbiased=False)) if a_fin.numel()>1 else 0.0
            a_min=float(a_fin.min()); a_max=float(a_fin.max())
        else:
            p_fin=torch.full((args.kl_bins,),1.0/args.kl_bins)
            a_mean=a_std=a_min=a_max=float('nan')

    st={k:v.detach().cpu() for k,v in model.state_dict().items()}
    st['conf_state']={k:v.detach().cpu() for k,v in head.state_dict().items()}
    st['gate_state']={k:v.detach().cpu() for k,v in gate.state_dict().items()}
    n_touch=np.zeros(maps['n_ent'],np.float32)
    for a,_,b in triples: n_touch[maps['e'][a]]+=1; n_touch[maps['e'][b]]+=1
    rel_count=np.bincount(rel.numpy(),minlength=maps['n_rel']).astype(np.float32)
    diag=dict(hist=p_fin, n_inferred=int(inf_rows.numel()),
              alpha_mean=a_mean, alpha_std=a_std, alpha_min=a_min, alpha_max=a_max,
              kl_mean=float(np.mean(kl_log)) if kl_log else float('nan'))
    return st,n_touch,rel_count,diag


def masked_aggregate(global_state, client_states):
    new={k:v.clone() for k,v in global_state.items() if isinstance(v,torch.Tensor)}
    E=global_state['ent'].clone(); nrow=E.shape[0]; num=torch.zeros_like(E); den=torch.zeros(nrow)
    for st,touch,rel_count,_ in client_states:
        e=st['ent']; w=torch.tensor(touch,dtype=torch.float32)
        num += e*w[:,None]; den += w
    mask=den>0; E[mask]=num[mask]/den[mask,None]; new['ent']=E
    # Relation FedAvg, weighted PER RELATION by each client's triple count for that
    # relation (same as mA_06.fed_aggregate). The previous version divided by the
    # total count over ALL relations, which shrank every relation phase by its
    # share of triples each round (norm 5.2 -> 0.12 in 5 rounds) and collapsed
    # RotatE into a relation-blind similarity score. Relations no client trained
    # on keep their global value.
    R=global_state['rel_phase'].clone(); rnum=torch.zeros_like(R); rden=torch.zeros(R.shape[0])
    for st,touch,rel_count,_ in client_states:
        wc=torch.tensor(rel_count,dtype=torch.float32)
        rnum += st['rel_phase']*wc[:,None]; rden += wc
    rmask=rden>0; R[rmask]=rnum[rmask]/rden[rmask,None]; new['rel_phase']=R
    for key in ('conf_state','gate_state'):
        if client_states:
            keys=list(client_states[0][0][key].keys()); agg={}
            for p in keys: agg[p]=sum(st[key][p] for st,_,_,_ in client_states)/len(client_states)
            new[key]=agg
    return new


def consensus_histogram(client_states, n_bins):
    """Size-weighted mean of the client confidence histograms.

    Weighting by each client's inferred-edge count is the part that answers the
    dossier's "a denser client should be allowed higher confidence" objection
    as far as it can be answered: a client with more rule-inferred edges moves
    the reference more, so alignment is toward a consensus the big clients
    dominate rather than toward an arbitrary fixed shape. It does NOT make the
    objection go away -- see the module docstring.
    """
    num=torch.zeros(n_bins); den=0.0
    for _,_,_,d in client_states:
        n=float(d['n_inferred'])
        if n<=0: continue
        num += d['hist']*n; den += n
    if den<=0: return torch.full((n_bins,),1.0/n_bins)
    p=num/den
    return p/p.sum().clamp_min(KL_EPS)


def evaluate_global(model, ddi_test, drug_ids, all_ddi, structural, maps):
    """Type-constrained filtered ranking of the global fused scorer."""
    em={d:maps['e'][d] for d in drug_ids}; rid={r:maps['r'][r] for r in set(all_ddi.rel)}
    idx_t=torch.tensor([em[d] for d in drug_ids])

    def score_fn(rel):
        with torch.no_grad():
            r=torch.full((len(drug_ids),),rid[rel],dtype=torch.long); h=idx_t
            out=[]
            for ti in idx_t.split(256):
                hh=h[:,None].expand(-1,len(ti)).reshape(-1)
                rr=r[:,None].expand(-1,len(ti)).reshape(-1)
                tt=ti[None,:].expand(len(h),-1).reshape(-1)
                out.append(model.score(hh,rr,tt).view(len(h),len(ti)).numpy())
            rot=np.concatenate(out,axis=1)
        AA=structural.AA
        rn=(rot-rot.min(1,keepdims=True))/(rot.max(1,keepdims=True)-rot.min(1,keepdims=True)+1e-8)
        an=(AA-AA.min(1,keepdims=True))/(AA.max(1,keepdims=True)-AA.min(1,keepdims=True)+1e-8)
        return .5*rn+.5*an

    fs=EV.build_filter_set(list(zip(all_ddi.src,all_ddi.rel,all_ddi.dst)))
    return EV.evaluate(score_fn,list(zip(ddi_test.src,ddi_test.rel,ddi_test.dst)),drug_ids,fs,seed=17)


def run_federated(lam, clients, maps, structural, entities, rels, args):
    """Full federated run at one lambda. Returns (global_state, trace)."""
    seed_all(args.seed)
    model=RotatE(len(entities),len(rels),args.dim,args.gamma)
    global_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    global_state['conf_state']=ConfidenceHead().state_dict()
    global_state['gate_state']=ScalarGate().state_dict()
    p_ref=None
    trace=[]

    for rnd in range(1,args.rounds+1):
        states=[]
        for i,c in enumerate(clients):
            states.append(local_step(global_state,c,maps,structural,args,
                                     args.seed+1000*rnd+i,lam,p_ref))
        global_state=masked_aggregate(global_state,states)
        # Reference for the NEXT round. Round 1 runs without a KL term because
        # no consensus exists yet; this is stated rather than hidden.
        p_ref=consensus_histogram(states,args.kl_bins)
        g=float(torch.sigmoid(global_state['gate_state']['logit']))
        kls=[d['kl_mean'] for _,_,_,d in states if not np.isnan(d['kl_mean'])]
        amu=[d['alpha_mean'] for _,_,_,d in states if not np.isnan(d['alpha_mean'])]
        asd=[d['alpha_std'] for _,_,_,d in states if not np.isnan(d['alpha_std'])]
        row=dict(lam=lam,round=rnd,g=g,
                 entity_norm=float(global_state['ent'].norm()),
                 relation_norm=float(global_state['rel_phase'].norm()),
                 kl_mean=float(np.mean(kls)) if kls else float('nan'),
                 alpha_mean=float(np.mean(amu)) if amu else float('nan'),
                 alpha_std_within=float(np.mean(asd)) if asd else float('nan'),
                 alpha_spread_across=float(np.std(amu)) if len(amu)>1 else float('nan'),
                 ref_entropy=float(-(p_ref.clamp_min(KL_EPS)*p_ref.clamp_min(KL_EPS).log()).sum()))
        trace.append(row)
        print(f'  [lam={lam:g}] round {rnd}: g={g:.6f} entity_norm={row["entity_norm"]:.3f} '
              f'KL={row["kl_mean"]:.5f} alpha_mu={row["alpha_mean"]:.4f} '
              f'spread_across_clients={row["alpha_spread_across"]:.5f}')

    model.load_state_dict({k:v for k,v in global_state.items() if k in model.state_dict()})
    return global_state,model,trace


def parse_lambdas(s):
    out=[]
    for tok in str(s).split(','):
        tok=tok.strip()
        if not tok: continue
        v=float(tok)
        if v<0: raise SystemExit(f'ERROR: negative lambda {v}')
        out.append(v)
    if not out: raise SystemExit('ERROR: --lambdas parsed to an empty list')
    if 0.0 not in out:
        print('NOTE: lambda=0 was not in --lambdas; prepending it as the mandatory control arm.')
        out=[0.0]+out
    seen=set(); uniq=[x for x in out if not (x in seen or seen.add(x))]
    return uniq


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--rounds',type=int,default=5)
    ap.add_argument('--epochs',type=int,default=2)
    ap.add_argument('--dim',type=int,default=32)
    ap.add_argument('--n-neg',type=int,default=8)
    ap.add_argument('--batch',type=int,default=2048)
    ap.add_argument('--lr',type=float,default=8e-3)
    ap.add_argument('--gamma',type=float,default=6.0)
    ap.add_argument('--adv-temp',type=float,default=1.0)
    ap.add_argument('--seed',type=int,default=17)
    ap.add_argument('--k',type=int,default=5)
    ap.add_argument('--gate-reg',type=float,default=0.05)
    # --- KL alignment (previously passed by run_all.sh but never defined) ---
    ap.add_argument('--lambdas',default='0',
                    help='comma-separated KL weights to sweep; 0 is the control and is always included')
    ap.add_argument('--kl-bins',type=int,default=10,help='confidence histogram bins')
    ap.add_argument('--kl-tau',type=float,default=0.03,
                    help='soft-binning temperature; smaller is closer to a hard histogram')
    ap.add_argument('--select-lambda',default='control',
                    help="which arm to save as the global model: 'control' (lambda=0), 'best' (selects on the "
                         "evaluation fold -- only valid if that fold is a validation split), or a numeric value")
    ap.add_argument('--fold',type=int,default=0)
    ap.add_argument('--n-folds',type=int,default=5)
    ap.add_argument('--out',default='mA_05_global.pt')
    ap.add_argument('--tag',default='',help='suffix for the CSV outputs, e.g. _fixed, so a re-run does not overwrite earlier results')
    args=ap.parse_args()
    seed_all(args.seed)

    lambdas=parse_lambdas(args.lambdas)

    global EV
    if args.root not in sys.path: sys.path.insert(0,args.root)
    import mA_01_eval_baselines as EV

    kg,ent,ddi,pm,k_used=load_data(args.root,args.k)
    folds=EV.make_folds(ddi,args.n_folds,args.seed)
    train=ddi[folds!=args.fold].copy(); test=ddi[folds==args.fold].copy()
    drug_ids=ent.loc[ent.entity_type.eq('Drug'),'entity'].tolist()

    ass=build_private_assignments(kg,pm)
    local_edges={}
    for c,(pats,trs,drugs) in ass.items():
        local_edges[c]=train[train.src.isin(drugs)&train.dst.isin(drugs)].copy()

    entities=ent.entity.tolist(); rels=sorted(set(kg.rel)|set(ddi.rel))
    maps={'e':{x:i for i,x in enumerate(entities)},'r':{x:i for i,x in enumerate(rels)},
          'n_ent':len(entities),'n_rel':len(rels),'drugs':drug_ids}
    structural=Structural(drug_ids,list(train.itertuples(index=False,name=None)))

    clients=[]
    for c,(pats,trs,drugs) in ass.items():
        td=local_edges[c]; rules=local_rule_inference(td,structural)
        triples=list(td.itertuples(index=False,name=None))
        n_touch=np.zeros(len(entities),np.float32)
        for a,_,b in triples:
            n_touch[maps['e'][a]]+=1; n_touch[maps['e'][b]]+=1
        rel_count=np.bincount([maps['r'][r] for _,r,_ in triples],minlength=len(rels)).astype(np.float32)
        clients.append(Client(c,pats,trs,drugs,td,rules,triples,n_touch,rel_count))

    owner=defaultdict(set)
    for cl in clients:
        for e in cl.patients+cl.treatments: owner[e].add(cl.name)
    exactly_one=sum(len(v)==1 for v in owner.values())
    private_total=sum(1 for x in entities if x.startswith('P') or x.startswith('T'))
    frac=exactly_one/len(entities)
    print(f'PARTITION: K={k_used} ({len(clients)} clients), fold {args.fold}/{args.n_folds}')
    print(f'ENTITY ROWS HELD BY EXACTLY ONE CLIENT: {exactly_one}/{len(entities)} = {frac:.4f} ({100*frac:.2f}%)')
    print(f'PRIVATE patient+treatment rows = {private_total}/{len(entities)}; shared public drug backbone is replicated.')
    assert frac>0.85, 'expected ~90% singleton-held entity rows'
    print('MASKING JUSTIFICATION: high singleton ownership makes naive averaging of untouched random entity rows invalid.')

    sizes=pd.DataFrame([dict(client=c.name,patients=len(c.patients),treatments=len(c.treatments),
                             drugs=len(c.drugs),train_ddi=len(c.train_ddi),inferred=len(c.rules)) for c in clients])
    print('\nCLIENT-SIZE TABLE'); print(sizes.to_string(index=False))
    n_inf_total=int(sizes.inferred.sum())
    if n_inf_total==0:
        print('\nWARNING: no client produced any rule-inferred edge, so every alpha set is empty and the KL '
              'term is identically zero. The lambda sweep below cannot say anything in this configuration.')

    print(f'\nLAMBDA SWEEP: {lambdas}  (lambda=0 is the control)')
    all_traces=[]; rows=[]; saved={}
    for lam in lambdas:
        print(f'\n--- lambda = {lam:g} ---')
        gstate,model,trace=run_federated(lam,clients,maps,structural,entities,rels,args)
        all_traces.extend(trace)
        met=evaluate_global(model,test,drug_ids,ddi,structural,maps)
        final=trace[-1]
        rows.append(dict(lam=lam,**{k:met[k] for k in ('MRR','Hits@1','Hits@3','Hits@10','n_queries')},
                         final_g=final['g'],final_kl=final['kl_mean'],
                         alpha_mean=final['alpha_mean'],
                         alpha_std_within=final['alpha_std_within'],
                         alpha_spread_across=final['alpha_spread_across']))
        saved[lam]=(gstate,trace)
        print(f'  [lam={lam:g}] MRR={met["MRR"]:.4f} Hits@10={met["Hits@10"]:.4f} (n={met["n_queries"]})')

    sweep=pd.DataFrame(rows)
    print('\nLAMBDA SWEEP RESULT'); print(sweep.to_string(index=False))

    base=sweep.loc[sweep.lam.eq(0.0)].iloc[0]
    best=sweep.loc[sweep.MRR.idxmax()]
    print(f'\nControl (lambda=0): MRR={base.MRR:.4f}  Hits@10={base["Hits@10"]:.4f}')
    print(f'Best arm (lambda={best.lam:g}): MRR={best.MRR:.4f}  Hits@10={best["Hits@10"]:.4f}')
    print(f'Delta MRR vs control: {best.MRR-base.MRR:+.4f}')
    if best.lam==0.0:
        print('VERDICT: no KL weight beat the control. On this graph, confidence-histogram alignment '
              'does not help, which is the outcome the project dossier predicted.')
    else:
        print('VERDICT: a nonzero KL weight leads on this fold. Treat as provisional: one fold, one seed, '
              'and no confidence interval. Run mA_06_experiment.py across seeds/folds before claiming it.')
    print('NOTE: a single fold cannot separate a real effect from fold noise. These numbers select a model '
          'to save; they are not the result.')

    if args.select_lambda=='control': sel=0.0
    elif args.select_lambda=='best':
        sel=float(best.lam)
        print('WARNING: --select-lambda best picks the arm using the same fold it is scored on. '
              'That is selection on the evaluation fold; report the full sweep, not this arm alone.')
    else: sel=float(args.select_lambda)
    if sel not in saved: raise SystemExit(f'ERROR: --select-lambda {sel} was not in the sweep {lambdas}')
    gstate,trace=saved[sel]

    model=RotatE(len(entities),len(rels),args.dim,args.gamma)
    torch.save({'model_state':{k:v.clone() for k,v in gstate.items() if k in model.state_dict()},
                'conf_state':gstate['conf_state'],'gate_state':gstate['gate_state'],
                'entity_names':entities,'relation_names':rels,'drug_ids':drug_ids,
                'round_trace':trace,'selected_lambda':sel,'kl_bins':args.kl_bins,'kl_tau':args.kl_tau,
                'K':k_used,'fold':args.fold},
               os.path.join(args.root,args.out))
    pd.DataFrame(all_traces).to_csv(os.path.join(args.root,f'mA_05_round_trace{args.tag}.csv'),index=False)
    sizes.to_csv(os.path.join(args.root,f'mA_05_client_sizes{args.tag}.csv'),index=False)
    sweep.to_csv(os.path.join(args.root,f'mA_05_lambda_sweep{args.tag}.csv'),index=False)

    print('\nOUTPUTS')
    print('global model      :',os.path.join(args.root,args.out),f'(lambda={sel:g})')
    print('per-round trace   :',os.path.join(args.root,f'mA_05_round_trace{args.tag}.csv'))
    print('client-size table :',os.path.join(args.root,f'mA_05_client_sizes{args.tag}.csv'))
    print('lambda sweep      :',os.path.join(args.root,f'mA_05_lambda_sweep{args.tag}.csv'))
    if max(lambdas)>0:
        print('\nWIRE POLICY: parameter tensors are aggregated, and for lambda > 0 each client additionally '
              f'sends a {args.kl_bins}-bin histogram of its inferred-edge confidences so the server can form '
              'the consensus reference. No triples, no rules and no per-edge alphas are transmitted, but the '
              'histogram is an aggregate over alphas, so the stronger claim "no alphas are transmitted" holds '
              'only at lambda = 0.')
    else:
        print('\nWIRE POLICY: only parameter tensors are aggregated; no triples, rules, alphas or histograms '
              'are transmitted (lambda = 0 throughout).')


if __name__=='__main__': main()
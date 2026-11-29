#!/usr/bin/env python3
"""mA_06_experiment.py -- paired experiment driver for FedNS-DDI.

ARMS
  Centralised: C0 baseline | C1 flat alpha=1 | C2 constant alpha=mean(hand)
              | C3 shuffled hand-crafted | C4 hand-crafted
              | C5 learned head | C6 learned head + fusion
  Federated K=2,3,5: F0 masked-FedAvg | F1 + hand-crafted
                    | F2 + learned head | F3 + learned head + KL alignment

Protocol: 3 seeds x 5 folds, shared folds across every arm. Every completed
(arm, fold, seed, K) is checkpointed immediately in raw_results.csv.

Only training edges are used to construct structural features and inferred edges.
Observed triples are pinned at weight 1.0. Inferred triples are weighted by fixed alpha controls or cross-fitted learned
confidence values. Federated learned heads are client-local. Losses are weighted MEANS.
"""
from __future__ import annotations
import argparse, copy, json, math, os, random, sys, time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

ROOT = os.path.dirname(os.path.abspath(__file__))


def seed_all(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


# --------------------------- models ---------------------------------------
class RotatE(nn.Module):
    def __init__(self, n_ent, n_rel, dim=32, gamma=6.0):
        super().__init__(); self.dim = dim; self.gamma = gamma
        self.ent = nn.Parameter(torch.empty(n_ent, 2 * dim))
        self.rel_phase = nn.Parameter(torch.empty(n_rel, dim))
        nn.init.uniform_(self.ent, -0.05, 0.05); nn.init.uniform_(self.rel_phase, -np.pi, np.pi)

    def score(self, h, r, t):
        he = self.ent[h]; te = self.ent[t]; ph = self.rel_phase[r]
        hr, hi = he[..., :self.dim], he[..., self.dim:]
        tr, ti = te[..., :self.dim], te[..., self.dim:]
        rc, rs = torch.cos(ph), torch.sin(ph)
        rr = hr * rc - hi * rs; ri = hr * rs + hi * rc
        return self.gamma - torch.sqrt((rr-tr).pow(2) + (ri-ti).pow(2) + 1e-9).sum(-1)


class ConfidenceHead(nn.Module):
    def __init__(self, hidden=16):
        super().__init__(); self.net = nn.Sequential(nn.Linear(3, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        nn.init.constant_(self.net[-1].bias, -1.5)
    def forward(self, x): return torch.sigmoid(self.net(x)).squeeze(-1)


class ScalarGate(nn.Module):
    def __init__(self, g0=.5):
        super().__init__(); self.logit = nn.Parameter(torch.tensor(math.log(g0/(1-g0)), dtype=torch.float32))
    def forward(self): return torch.sigmoid(self.logit)


# --------------------------- structural ----------------------------------
class Structural:
    def __init__(self, drug_ids: Sequence[str], edges: Sequence[Tuple[str,str,str]]):
        self.idx = {d:i for i,d in enumerate(drug_ids)}; n = len(drug_ids)
        A = np.zeros((n,n), dtype=np.float32)
        for a,_,b in edges:
            if a in self.idx and b in self.idx and a != b:
                i,j=self.idx[a],self.idx[b]; A[i,j]=A[j,i]=1.0
        self.A=A; self.deg=A.sum(1); self.CN=A@A
        w=np.zeros(n,np.float32); z=self.deg>0; w[z]=1/np.log1p(self.deg[z])
        self.AA=(A*w[None,:])@A.T

    def feats(self, a, b):
        i,j=self.idx[a],self.idx[b]
        return float(self.AA[i,j]), float(self.CN[i,j]), float(self.deg[i]+self.deg[j])


def row_norm(x, eps=1e-8):
    mn=x.min(dim=-1,keepdim=True).values; mx=x.max(dim=-1,keepdim=True).values
    return (x-mn)/(mx-mn).clamp_min(eps)


def sample_neg(dst, candidate_ids, n_neg, gen):
    idx=torch.randint(0,len(candidate_ids),(len(dst),n_neg),generator=gen)
    neg=candidate_ids[idx]; mask=neg.eq(dst[:,None])
    while mask.any():
        neg[mask]=candidate_ids[torch.randint(0,len(candidate_ids),(int(mask.sum()),),generator=gen)]; mask=neg.eq(dst[:,None])
    return neg


def score_loss(model, gate, structural, src, rel, dst, neg, struct_pos, struct_neg, weights, adv_temp, fusion=False):
    ps=model.score(src,rel,dst); ns=model.score(src[:,None],rel[:,None],neg)
    if fusion:
        aa_p=torch.tensor(structural.AA[struct_pos[:,0],struct_pos[:,1]],dtype=torch.float32).to(ps.device)
        aa_n=torch.tensor(structural.AA[struct_neg[:,:,0],struct_neg[:,:,1]],dtype=torch.float32).to(ps.device)
        rot=row_norm(torch.cat([ps[:,None],ns],1)); aa=row_norm(torch.cat([aa_p[:,None],aa_n],1))
        all_s=gate()*rot+(1-gate())*aa
    else:
        all_s=torch.cat([ps[:,None],ns],1)
    pos=all_s[:,0]; negs=all_s[:,1:]
    aw=F.softmax(adv_temp*negs.detach(),1)
    per=F.softplus(-pos)+(aw*F.softplus(negs)).sum(1)
    return (weights*per).sum()/weights.sum().clamp_min(1e-8)


# --------------------------- data / rules --------------------------------
def load_data(root):
    # Match the outputs produced by mA_00_build_kg.py and mA_03_confidence.py.
    kg_dir=os.path.join(root,'kg_frozen')
    conf_dir=os.path.join(root,'conf_out')
    paths={
        'kg_triples':os.path.join(kg_dir,'kg_triples.csv'),
        'entity_types':os.path.join(kg_dir,'entity_types.csv'),
        'patient_client_map':os.path.join(kg_dir,'patient_client_map.csv'),
        'alpha':os.path.join(conf_dir,'alpha.csv'),
    }
    missing=[f'{k}: {v}' for k,v in paths.items() if not os.path.isfile(v)]
    if missing:
        raise FileNotFoundError('Required pipeline files were not found:\n'+'\n'.join(missing))
    kg=pd.read_csv(paths['kg_triples'])
    ent=pd.read_csv(paths['entity_types'])
    ddi=kg[kg.role.eq('target')][['src','rel','dst']].drop_duplicates().reset_index(drop=True)
    alpha=pd.read_csv(paths['alpha'])
    pm=pd.read_csv(paths['patient_client_map'])
    required={'src','rel','dst'}
    if not required.issubset(ddi.columns): raise ValueError('DDI table must contain src, rel, dst.')
    if 'alpha_handcrafted' not in alpha.columns: raise ValueError('conf_out/alpha.csv must contain alpha_handcrafted.')
    if not {'patient_id','client','K'}.issubset(pm.columns): raise ValueError('patient_client_map.csv must contain patient_id, client, K.')
    return kg,ent,ddi,alpha,pm


def make_folds(ddi,n_folds,seed):
    keys=[tuple(sorted((a,b))) for a,b in zip(ddi.src,ddi.dst)]
    uniq=sorted(set(keys)); rng=np.random.default_rng(seed); perm=rng.permutation(len(uniq))
    fmap={uniq[p]:i%n_folds for i,p in enumerate(perm)}
    return np.array([fmap[k] for k in keys])


def infer_rules(ddi_train, min_paths=2):
    # Lightweight client/fold-local 2-hop composition. No held-out edges are used.
    edges=list(ddi_train.itertuples(index=False,name=None)); by=defaultdict(list)
    for a,r,b in edges: by[a].append((r,b)); by[b].append((r,a))
    cnt=defaultdict(int)
    for mid, outs in by.items():
        for r1,a in outs:
            for r2,b in outs:
                if a!=b: cnt[(a,r1,r2,b)] += 1
    observed={(min(a,b),r,max(a,b)) for a,r,b in edges}; out=[]; seen=set()
    for (a,r1,r2,b),c in cnt.items():
        if c<min_paths: continue
        k=(min(a,b),r1,max(a,b))
        if k not in observed and k not in seen:
            seen.add(k); out.append((a,r1,b))
    return pd.DataFrame(out,columns=['src','rel','dst']) if out else pd.DataFrame(columns=['src','rel','dst'])


def feature_frame(edges, structural):
    rows=[]
    for a,_,b in edges.itertuples(index=False,name=None):
        rows.append(structural.feats(a,b))
    return np.asarray(rows,dtype=np.float32)


def hand_alpha(phi):
    if len(phi)==0: return np.empty(0,dtype=np.float32)
    # Monotone, bounded [0,1] handcrafted proxy using AA/CN/degree ranks.
    out=[]
    for j in range(phi.shape[1]):
        x=phi[:,j]; lo=x.min(); hi=x.max(); out.append((x-lo)/(hi-lo+1e-9))
    return np.mean(np.vstack(out),axis=0).astype(np.float32)


def align_alpha_table(alpha, inferred, structural):
    lookup={(r.src,r.rel,r.dst):float(r.alpha_handcrafted) for r in alpha.itertuples()}
    fallback=hand_alpha(feature_frame(inferred,structural)) if len(inferred) else np.empty(0,dtype=np.float32)
    vals=[]
    for i,(a,r,b) in enumerate(inferred.itertuples(index=False,name=None)):
        vals.append(lookup.get((a,r,b), float(fallback[i]) if len(fallback) else 0.5))
    return np.asarray(vals,dtype=np.float32)


def train_learned_head(train_ddi, outer_inferred, seed, structural, min_paths=2, head_epochs=60):
    """Cross-fit a confidence head without exposing inner-validation edges.

    The inner structural graph is built ONLY from the inner-training edges.
    The fitted head is then applied to outer_inferred using the outer-training
    structural graph, which is legitimate because outer_inferred itself was
    generated only from the outer-training graph.
    """
    if len(outer_inferred)==0:
        return np.empty(0,dtype=np.float32), ConfidenceHead()
    if len(train_ddi)<6:
        return np.full(len(outer_inferred),0.5,dtype=np.float32), ConfidenceHead()
    inner_folds=make_folds(train_ddi,5,seed+991)
    a=train_ddi[inner_folds!=0].copy(); b=train_ddi[inner_folds==0].copy()
    if len(a)==0 or len(b)==0:
        return np.full(len(outer_inferred),0.5,dtype=np.float32), ConfidenceHead()
    inner_structural=Structural(list(structural.idx.keys()),list(a.itertuples(index=False,name=None)))
    inf=infer_rules(a,min_paths)
    if len(inf)==0:
        return np.full(len(outer_inferred),0.5,dtype=np.float32), ConfidenceHead()
    X=feature_frame(inf,inner_structural)
    mu=X.mean(0); sd=X.std(0)+1e-6; Xs=(X-mu)/sd
    held={(min(x,y),r,max(x,y)) for x,r,y in b.itertuples(index=False,name=None)}
    y=np.array([1.0 if (min(a0,b0),r,max(a0,b0)) in held else 0.0
                for a0,r,b0 in inf.itertuples(index=False,name=None)],dtype=np.float32)
    head=ConfidenceHead(hidden=16)
    opt=torch.optim.Adam(head.parameters(),lr=0.02)
    xt=torch.tensor(Xs,dtype=torch.float32); yt=torch.tensor(y,dtype=torch.float32)
    hand_inner=torch.tensor(hand_alpha(X),dtype=torch.float32)
    for _ in range(head_epochs):
        pred=head(xt)
        loss=F.binary_cross_entropy(pred,yt)+0.25*((pred-hand_inner)**2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    Xo=feature_frame(outer_inferred,structural)
    Xos=(Xo-mu)/sd
    with torch.no_grad():
        al=head(torch.tensor(Xos,dtype=torch.float32)).numpy().astype(np.float32)
    return np.clip(al,0.0,1.0),head


# --------------------------- central -------------------------------------
def build_bundle(train_ddi, inferred, structural, alpha_mode, alpha_values, entity_to_id, rel_to_id):
    triples=[]; weights=[]; feats=[]; inferred_mask=[]
    for a,r,b in train_ddi.itertuples(index=False,name=None):
        triples.append((a,r,b)); weights.append(1.0); feats.append(structural.feats(a,b)); inferred_mask.append(False)
    for i,(a,r,b) in enumerate(inferred.itertuples(index=False,name=None)):
        triples.append((a,r,b)); weights.append(float(alpha_values[i])); feats.append(structural.feats(a,b)); inferred_mask.append(True)
    src=torch.tensor([entity_to_id[a] for a,_,_ in triples],dtype=torch.long)
    rel=torch.tensor([rel_to_id[r] for _,r,_ in triples],dtype=torch.long)
    dst=torch.tensor([entity_to_id[b] for _,_,b in triples],dtype=torch.long)
    f=np.asarray(feats,dtype=np.float32)
    if len(f):
        mu=f.mean(0); sd=f.std(0)+1e-6; f=(f-mu)/sd
    return src,rel,dst,torch.tensor(weights,dtype=torch.float32),torch.tensor(inferred_mask),torch.tensor(f,dtype=torch.float32)


def train_central(train_ddi, inferred, alpha_mode, alpha_vals, entities, rels, drug_ids, structural, args, seed, fusion=False):
    e2i={e:i for i,e in enumerate(entities)}; r2i={r:i for i,r in enumerate(rels)}
    src,rel,dst,base_w,inf_mask,feat=build_bundle(train_ddi,inferred,structural,alpha_mode,alpha_vals,e2i,r2i)
    model=RotatE(len(entities),len(rels),args.dim,args.gamma); gate=ScalarGate(args.init_g)
    # All alpha arms, including C5/C6, use their explicitly supplied fixed
    # cross-fitted weights. This avoids silently discarding learned alpha_vals.
    pars=list(model.parameters())+list(gate.parameters())
    opt=torch.optim.Adam(pars,lr=args.lr); gen=torch.Generator().manual_seed(seed+7001)
    cand=torch.tensor([e2i[d] for d in drug_ids],dtype=torch.long)
    # map structural ids for candidate tails
    all_to_struct=torch.full((len(entities),),-1,dtype=torch.long)
    for d,i in structural.idx.items(): all_to_struct[e2i[d]]=i
    for ep in range(args.epochs):
        perm=torch.randperm(len(src),generator=gen); batch=min(args.batch,len(src))
        for st in range(0,len(src),batch):
            ix=perm[st:st+batch]; w=base_w[ix]
            neg=sample_neg(dst[ix],cand,args.n_neg,gen); ps=src[ix]; pr=rel[ix]; pt=dst[ix]
            sp=torch.tensor([[structural.idx.get(train_ddi.iloc[0].src,0),0]]*len(ix)) if False else None
            # structural index pairs for positives and negatives
            pos_s=[]; neg_s=[]
            for a_i,b_i in zip([entities[x] for x in ps.tolist()],[entities[x] for x in pt.tolist()]): pos_s.append(structural.idx[a_i]); pos_s[-1:]
            pos_pairs=torch.tensor([[structural.idx[entities[a]],structural.idx[entities[b]]] for a,b in zip(ps.tolist(),pt.tolist())],dtype=torch.long)
            neg_pairs=torch.tensor([[[all_to_struct[t].item(),all_to_struct[t2].item()] for t2 in row] for t,row in zip(ps.tolist(),neg.tolist())],dtype=torch.long)
            loss=score_loss(model,gate,structural,ps,pr,pt,neg,pos_pairs,neg_pairs,w,args.adv_temp,fusion)
            if fusion: loss += args.gate_reg*(gate()-0.5).pow(2)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pars,2.0); opt.step()
    return model,gate,None


def evaluate(model, gate, fusion, test_ddi, all_ddi, drug_ids, structural, entities, rels):
    e2i={e:i for i,e in enumerate(entities)}; r2i={r:i for i,r in enumerate(rels)}
    drugs=list(drug_ids); didx={d:i for i,d in enumerate(drugs)}; n=len(drugs)
    all_t=list(all_ddi.itertuples(index=False,name=None)); filt=defaultdict(set)
    for a,r,b in all_t: filt[(a,r)].add(b); filt[(b,r)].add(a)
    ranks=[]; keys=[]
    with torch.no_grad():
        for s,r,t in test_ddi.itertuples(index=False,name=None):
            if s not in didx or t not in didx: continue
            # score all candidates for tail and head
            h=torch.full((n,),e2i[s],dtype=torch.long); rr=torch.full((n,),r2i[r],dtype=torch.long); cand=torch.tensor([e2i[d] for d in drugs])
            sc=model.score(h,rr,cand).numpy()
            if fusion:
                aa=np.array([structural.AA[structural.idx[s],structural.idx[d]] for d in drugs])
                rn=(sc-sc.min())/(sc.max()-sc.min()+1e-8); an=(aa-aa.min())/(aa.max()-aa.min()+1e-8); sc=(gate().item()*rn+(1-gate().item())*an)
            for query,target,scorev in [(s,t,sc),(t,s,None)]:
                if scorev is None:
                    h2=torch.full((n,),e2i[t],dtype=torch.long); rr2=torch.full((n,),r2i[r],dtype=torch.long); cand2=torch.tensor([e2i[d] for d in drugs])
                    scorev=model.score(h2,rr2,cand2).numpy()
                    if fusion:
                        aa=np.array([structural.AA[structural.idx[t],structural.idx[d]] for d in drugs]); rn=(scorev-scorev.min())/(scorev.max()-scorev.min()+1e-8); an=(aa-aa.min())/(aa.max()-aa.min()+1e-8); scorev=gate().item()*rn+(1-gate().item())*an
                mask=np.ones(n,dtype=bool)
                for other in filt.get((query,r),set()):
                    if other!=target and other in didx: mask[didx[other]]=False
                target_score=scorev[didx[target]]
                rank=1+int(np.sum(scorev[mask]>target_score))
                ranks.append(rank); keys.append((s,r,t,query,target))
    ranks=np.asarray(ranks,dtype=float)
    return metrics_from_ranks(ranks), keys, ranks


def metrics_from_ranks(r):
    return {'MRR':float(np.mean(1/np.maximum(r,1))) if len(r) else np.nan,
            'Hits@1':float(np.mean(r<=1)) if len(r) else np.nan,
            'Hits@3':float(np.mean(r<=3)) if len(r) else np.nan,
            'Hits@10':float(np.mean(r<=10)) if len(r) else np.nan}


# --------------------------- patient cluster bootstrap -------------------
def patient_drug_sets(kg):
    tr=kg[kg.rel.eq('has_treatment')][['src','dst']]; inc=kg[kg.rel.eq('includes_drug')][['src','dst']]
    t2d=defaultdict(set)
    for t,d in inc.itertuples(index=False): t2d[t].add(d)
    p2d=defaultdict(set)
    for p,t in tr.itertuples(index=False): p2d[p].update(t2d[t])
    return p2d


def edge_patient_map(test_ddi, p2d):
    out={}
    for idx,row in enumerate(test_ddi.itertuples(index=False,name=None)):
        a,_,b=row; pts=[p for p,ds in p2d.items() if a in ds and b in ds]
        out[idx]=pts
    return out


def patient_values(metric, ranks, keys, p2d):
    by=defaultdict(list)
    for i,(s,r,t,q,target) in enumerate(keys):
        # cluster on the query/target pair; both orientations map to same patients
        pts=[p for p,ds in p2d.items() if q in ds and target in ds]
        for p in pts: by[p].append(ranks[i])
    vals={p: float(np.mean(1/np.maximum(v,1))) if metric=='MRR' else float(np.mean(np.array(v)<=int(metric.split('@')[1]))) for p,v in by.items()}
    return vals


def bootstrap_ci(patient_vals, reps, seed):
    vals=np.asarray(list(patient_vals.values()),dtype=float)
    if len(vals)==0: return (np.nan,np.nan)
    rng=np.random.default_rng(seed); n=len(vals); boots=np.empty(reps)
    for i in range(reps): boots[i]=vals[rng.integers(0,n,n)].mean()
    return float(np.percentile(boots,2.5)), float(np.percentile(boots,97.5))


# --------------------------- federated -----------------------------------
@dataclass
class Client:
    name:str; patients:List[str]; drugs:List[str]; train_ddi:pd.DataFrame; rules:pd.DataFrame


def assignments(kg,pm,k):
    pp=pm[pm.K.eq(k)].copy(); p2c={f'P{int(r.patient_id)}':str(r.client) for r in pp.itertuples()}
    t2d=defaultdict(set)
    for t,d in kg[kg.rel.eq('includes_drug')][['src','dst']].itertuples(index=False): t2d[t].add(d)
    cdata={}
    for c in sorted(pp.client.unique()):
        pats=[f'P{int(x)}' for x in pp.loc[pp.client.eq(c),'patient_id']]
        drugs=set(); trs=kg[kg.rel.eq('has_treatment') & kg.src.isin(pats)].dst
        for t in trs: drugs.update(t2d[t])
        cdata[c]=(pats,sorted(drugs))
    return cdata


def local_client_train(global_state, client, entities, rels, structural, args, seed, mode, target_hist=None):
    e2i={e:i for i,e in enumerate(entities)}; r2i={r:i for i,r in enumerate(rels)}
    model=RotatE(len(entities),len(rels),args.dim,args.gamma); model.load_state_dict(global_state)
    head=ConfidenceHead() if mode in ('learned','learned_kl') else None
    gate=None
    pars=list(model.parameters())+(list(head.parameters()) if head else [])
    opt=torch.optim.Adam(pars,lr=args.lr); gen=torch.Generator().manual_seed(seed)
    inf=client.rules
    phat=None
    triples=list(client.train_ddi.itertuples(index=False,name=None))+list(inf.itertuples(index=False,name=None))
    if not triples: return model.state_dict(),np.zeros(len(entities)),np.zeros(len(rels)),np.ones(10)/10,0,np.empty(0,dtype=np.float32)
    w_hand=hand_alpha(feature_frame(inf,structural)) if len(inf) else np.empty(0)
    src=torch.tensor([e2i[a] for a,_,_ in triples]); rel=torch.tensor([r2i[r] for _,r,_ in triples]); dst=torch.tensor([e2i[b] for _,_,b in triples])
    f=np.asarray([structural.feats(a,b) for a,_,b in triples],dtype=np.float32); mu=f.mean(0); sd=f.std(0)+1e-6; ft=torch.tensor((f-mu)/sd)
    mask=torch.tensor([False]*len(client.train_ddi)+[True]*len(inf)); base=torch.tensor([1.0]*len(client.train_ddi)+list(w_hand),dtype=torch.float32)
    cand=torch.tensor([e2i[d] for d in client.drugs],dtype=torch.long)
    if len(cand)==0: cand=torch.tensor([e2i[d] for d in structural.idx],dtype=torch.long)
    for _ in range(args.local_epochs):
        for st in range(0,len(src),min(args.batch,len(src))):
            ix=torch.arange(st,min(st+args.batch,len(src))); ww=base[ix]
            if head: ww=torch.where(mask[ix],head(ft[ix]),torch.ones_like(ww))
            neg=sample_neg(dst[ix],cand,args.n_neg,gen)
            # RotatE-only local objective.
            ps=model.score(src[ix],rel[ix],dst[ix]); ns=model.score(src[ix,None],rel[ix,None],neg)
            adv=F.softmax(args.adv_temp*ns.detach(),1); per=F.softplus(-ps)+(adv*F.softplus(ns)).sum(1)
            loss=(ww*per).sum()/ww.sum().clamp_min(1e-8)
            if mode=='learned_kl' and target_hist is not None and len(inf):
                q=soft_hist(head(ft[-len(inf):])); p=torch.tensor(target_hist,dtype=torch.float32); loss=loss+args.fed_kl*(q*(q.clamp_min(1e-8).log()-p.clamp_min(1e-8).log())).sum()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(pars,2.0); opt.step()
    touch=np.zeros(len(entities),np.float32)
    for a,_,b in triples: touch[e2i[a]]+=1; touch[e2i[b]]+=1
    rc=np.bincount(rel.numpy(),minlength=len(rels)).astype(np.float32)
    with torch.no_grad(): q=soft_hist(head(ft[-len(inf):])).numpy() if head and len(inf) else np.ones(10)/10
    
    with torch.no_grad(): final_alpha=head(ft[-len(inf):]).numpy().astype(np.float32) if head and len(inf) else (w_hand.copy() if mode=='hand' and len(inf) else np.empty(0,dtype=np.float32))
    return {k:v.detach().clone() for k,v in model.state_dict().items()},touch,rc,q,len(inf),final_alpha


def soft_hist(values,B=10,sigma=.06):
    if values.numel()==0: return torch.ones(B)/B
    c=torch.linspace(0,1,B); d=(values[:,None]-c[None,:]).pow(2); q=torch.exp(-d/(2*sigma*sigma)).mean(0); return q/q.sum().clamp_min(1e-8)


def fed_aggregate(gstate, states):
    # Entity rows: weighted average only where a client actually touched a row.
    E=gstate['ent'].clone(); num=torch.zeros_like(E); den=torch.zeros(E.shape[0])
    for st,touch,_,_,_,_ in states:
        tw=torch.as_tensor(touch,dtype=torch.float32)
        num+=st['ent']*tw[:,None]; den+=tw
    m=den>0; E[m]=num[m]/den[m,None]
    # Relation rows: aggregate each relation with its own observation count.
    R=gstate['rel_phase'].clone(); rn=torch.zeros_like(R); rd=torch.zeros(R.shape[0])
    for st,_,rc,_,_,_ in states:
        rw=torch.as_tensor(rc,dtype=torch.float32)
        rn+=st['rel_phase']*rw[:,None]; rd+=rw
    mr=rd>0; R[mr]=rn[mr]/rd[mr,None]
    return {'ent':E,'rel_phase':R}


def run_federated(train_ddi, fold, seed, k, mode, kg, pm, entities, rels, drug_ids, structural, args):
    ass=assignments(kg,pm,k); clients=[]
    for c,(pats,drugs) in ass.items():
        td=train_ddi[train_ddi.src.isin(drugs)&train_ddi.dst.isin(drugs)].copy()
        rules=infer_rules(td,args.min_paths) if mode!='baseline' else pd.DataFrame(columns=['src','rel','dst'])
        clients.append(Client(c,pats,drugs,td,rules))
    base=RotatE(len(entities),len(rels),args.dim,args.gamma); g={k:v.detach().clone() for k,v in base.state_dict().items()}
    target=None
    for rnd in range(args.rounds):
        states=[]
        for i,c in enumerate(clients):
            states.append(local_client_train(g,c,entities,rels,structural,args,seed+10000*rnd+i,mode,target))
        if mode=='learned_kl':
            ev=np.array([max(1,x[4]) for x in states],float); qs=np.array([x[3] for x in states]); target=(ev[:,None]*qs).sum(0)/ev.sum()
        g=fed_aggregate(g,states)
    model=RotatE(len(entities),len(rels),args.dim,args.gamma); model.load_state_dict(g)
    alpha_vals=np.concatenate([x[5] for x in states if len(x[5])]) if any(len(x[5]) for x in states) else np.empty(0,dtype=np.float32)
    return model, alpha_vals


# --------------------------- stats/checkpoint ----------------------------
def ensure_csv(path, cols):
    if not os.path.exists(path): pd.DataFrame(columns=cols).to_csv(path,index=False)


def done_set(df): return set(tuple(x) for x in df[['arm','fold','seed','K']].itertuples(index=False,name=None)) if len(df) else set()


def summarize_bootstrap(raw, outdir, reps, seed):
    """Per-arm point estimate + patient-cluster bootstrap CI.

    BUG FIX: the previous version computed `mean` as the plain average of the
    per-run query-level metric column (g[metric] -- each run's own mean over
    that run's ~198 test queries), while the CI was built by resampling
    PATIENTS and averaging each run's per-patient values within the resample.
    Those are two different statistics whenever patients have unequal numbers
    of associated test queries (they do -- patients differ in how many drugs/
    treatments they have), so `mean` had no guaranteed relationship to the CI
    it was reported next to. Empirically this made the reported mean fall
    outside its own CI in the large majority of rows.

    Fix: define a single patient-level statistic -- for a given set of
    patients, average each run's per-patient values restricted to that set,
    then average those per-run values across runs -- and use it for BOTH the
    point estimate (evaluated on the full, unsampled patient set) and every
    bootstrap replicate (evaluated on a resample of that same set). The point
    estimate is now the reps=1, no-resampling case of the exact same
    computation the CI is built from, so it is guaranteed to be a legitimate
    center of that bootstrap distribution -- consistent with the
    bootstrap_unit='patient' label already being written out.

    If a run has no patients we cannot compute a clustered statistic at all;
    in that case (and only that case) we fall back to the plain query-level
    mean and leave the CI as NaN, which is the previously-existing behavior
    for the no-patient branch.
    """
    rows=[]
    for (arm,K),g in raw.groupby(['arm','K'],dropna=False):
        for metric in ['MRR','Hits@1','Hits@3','Hits@10']:
            run_maps=[json.loads(x) for x in g[f'{metric}_patients'].dropna()]
            patients=sorted(set().union(*[set(m) for m in run_maps])) if run_maps else []

            def patient_level_stat(pat_subset):
                contrib=[]
                for m in run_maps:
                    vals=[m[p] for p in pat_subset if p in m]
                    if vals: contrib.append(float(np.mean(vals)))
                return float(np.mean(contrib)) if contrib else np.nan

            if patients:
                mean=patient_level_stat(patients)  # full-sample value of the SAME statistic the CI bootstraps
                stable_key=sum((i+1)*ord(ch) for i,ch in enumerate(f'{arm}|{K}|{metric}'))
                rng=np.random.default_rng(seed+stable_key%100000)
                boots=np.empty(reps,dtype=float)
                for i in range(reps):
                    sampled=rng.choice(patients,size=len(patients),replace=True)
                    boots[i]=patient_level_stat(sampled)
                lo,hi=np.nanpercentile(boots,[2.5,97.5])
            else:
                mean=float(g[metric].mean())  # no patient data available for this (arm,K,metric) -- fallback only
                lo=hi=np.nan
            rows.append({'arm':arm,'K':K,'metric':metric,'mean':mean,'bootstrap_ci_lo':float(lo),'bootstrap_ci_hi':float(hi),'n_runs':len(g),'bootstrap_unit':'patient'})
    pd.DataFrame(rows).to_csv(os.path.join(outdir,'summary.csv'),index=False)


def comparison_table(raw,outdir,alpha=0.05):
    rows=[]
    families=[]
    central=[a for a in raw.arm.unique() if str(a).startswith('C')]; fed=[a for a in raw.arm.unique() if str(a).startswith('F')]
    families.append((central,'central',None))
    for K in sorted([x for x in raw.K.dropna().unique() if str(x)!='nan']): families.append(([a for a in fed if a in raw[raw.K.eq(K)].arm.unique()], 'fed', K))
    for arms,_,K in families:
        if len(arms)<2: continue
        sub=raw[raw.arm.isin(arms)];
        if K is not None: sub=sub[sub.K.eq(K)]
        metrics=['MRR','Hits@1','Hits@3','Hits@10']
        for A in arms:
            for B in arms:
                if A>=B: continue
                a=sub[sub.arm.eq(A)].sort_values(['seed','fold']); b=sub[sub.arm.eq(B)].sort_values(['seed','fold'])
                for m in metrics:
                    key_cols=['seed','fold']; aa=a.set_index(key_cols)[m]; bb=b.set_index(key_cols)[m]; ix=aa.index.intersection(bb.index)
                    d=(aa.loc[ix]-bb.loc[ix]).to_numpy(dtype=float); d=d[np.isfinite(d)]
                    if len(d)>=2:
                        try: p=stats.wilcoxon(d,zero_method='wilcox',alternative='two-sided',method='auto').pvalue
                        except Exception: p=np.nan
                        wins=int((d>0).sum()); n=len(d); delta=float(d.mean());
                        tcrit=stats.t.ppf(0.975,n-1); sdd=float(np.std(d,ddof=1)); ci=tcrit*sdd/math.sqrt(n); mde=float((stats.t.ppf(.975,n-1)+stats.t.ppf(.8,n-1))*sdd/math.sqrt(n))
                    else: p=delta=ci=np.nan; wins=0; n=len(d); mde=np.nan
                    rows.append({'A':A,'B':B,'K':K,'metric':m,'delta_A_minus_B':delta,'CI_lo':delta-ci if np.isfinite(ci) else np.nan,'CI_hi':delta+ci if np.isfinite(ci) else np.nan,'p':p,'wins':wins,'n':n,'MDE_80pct':mde})
    pd.DataFrame(rows).to_csv(os.path.join(outdir,'comparisons.csv'),index=False)


def alpha_table(rows,outdir):
    path=os.path.join(outdir,'alpha_stats.csv')
    cols=['arm','fold','seed','K','n','min','max','mean','std']
    old=pd.read_csv(path) if os.path.isfile(path) else pd.DataFrame(columns=cols)
    new=pd.DataFrame(rows,columns=cols)
    if len(new):
        combined=pd.concat([old,new],ignore_index=True).drop_duplicates(['arm','fold','seed','K'],keep='last')
        combined.to_csv(path,index=False)
    elif not os.path.isfile(path):
        old.to_csv(path,index=False)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default=ROOT)
    ap.add_argument('--outdir',default=os.path.join(os.path.dirname(os.path.abspath(__file__)),'mA_06_out'))
    ap.add_argument('--seeds',default='17,29,41'); ap.add_argument('--folds',type=int,default=5); ap.add_argument('--split-seed',type=int,default=0); ap.add_argument('--budget',type=float,default=3600.0)
    ap.add_argument('--epochs',type=int,default=12); ap.add_argument('--local-epochs',type=int,default=3); ap.add_argument('--rounds',type=int,default=5)
    ap.add_argument('--dim',type=int,default=32); ap.add_argument('--n-neg',type=int,default=8); ap.add_argument('--batch',type=int,default=2048); ap.add_argument('--lr',type=float,default=8e-3); ap.add_argument('--gamma',type=float,default=6.0); ap.add_argument('--adv-temp',type=float,default=1.0); ap.add_argument('--init-g',type=float,default=.5); ap.add_argument('--gate-reg',type=float,default=.05); ap.add_argument('--fed-kl',type=float,default=.5); ap.add_argument('--min-paths',type=int,default=2); ap.add_argument('--head-epochs',type=int,default=60); ap.add_argument('--bootstrap-reps',type=int,default=500); ap.add_argument('--dry-run',action='store_true'); args=ap.parse_args()
    os.makedirs(args.outdir,exist_ok=True); seeds=[int(x) for x in args.seeds.split(',')]
    raw_path=os.path.join(args.outdir,'raw_results.csv'); cols=['arm','fold','seed','K','MRR','Hits@1','Hits@3','Hits@10','n_test_queries','MRR_patients','Hits@1_patients','Hits@3_patients','Hits@10_patients']
    ensure_csv(raw_path,cols); raw=pd.read_csv(raw_path) if os.path.exists(raw_path) else pd.DataFrame(columns=cols); done=done_set(raw)
    alpha_rows=[]
    kg,ent,ddi,alpha,pm=load_data(args.root); entities=ent.entity.tolist(); rels=sorted(set(kg.rel)|set(ddi.rel)); drug_ids=ent.loc[ent.entity_type.eq('Drug'),'entity'].tolist()
    if args.folds < 2: raise ValueError('--folds must be at least 2.')
    if not seeds: raise ValueError('At least one seed is required.')
    if len(ddi) < args.folds: raise ValueError(f'Only {len(ddi)} DDI edges; cannot make {args.folds} folds.')
    if args.dry_run:
        print('DRY RUN: input validation passed; no model training performed.')
        print(f'Project root: {args.root}')
        print(f'KG triples: {len(kg):,} | entities: {len(ent):,} | DDI edges: {len(ddi):,} | drugs: {len(drug_ids)}')
        print(f'Patient assignments: {len(pm):,} | seeds: {seeds} | folds: {args.folds} | K: 2,3,5')
        print(f'Expected combinations: {7*len(seeds)*args.folds + 4*len(seeds)*args.folds*3}')
        print(f'Output directory: {args.outdir}')
        return
    # Fixed shared folds: fold assignment depends only on seed, reused by every arm.
    # Fixed outer folds are shared across all seeds/arms; seed controls only model randomness.
    shared_folds=make_folds(ddi,args.folds,args.split_seed)
    fold_map={seed:shared_folds.copy() for seed in seeds}; p2d=patient_drug_sets(kg)
    central_arms=['C0','C1','C2','C3','C4','C5','C6']; fed_arms=['F0','F1','F2','F3']
    total=sum(len(seeds)*args.folds for _ in central_arms)+sum(len(seeds)*args.folds*3 for _ in fed_arms)
    completed=len(done); start=time.time()
    for seed in seeds:
        for fold in range(args.folds):
            train=ddi[fold_map[seed]!=fold].copy(); test=ddi[fold_map[seed]==fold].copy(); structural=Structural(drug_ids,list(train.itertuples(index=False,name=None))); inferred=infer_rules(train,args.min_paths)
            hand=align_alpha_table(alpha,inferred,structural); const=float(hand.mean()) if len(hand) else 1.0; shuf=np.random.default_rng(seed+fold*101).permutation(hand) if len(hand) else hand
            learned=np.empty(0,dtype=np.float32)
            if len(inferred): learned,_=train_learned_head(train,inferred,seed+fold,structural,args.min_paths,args.head_epochs)
            arm_specs={'C0':('none',np.empty(0)), 'C1':('constant',np.ones(len(inferred),np.float32)), 'C2':('constant',np.full(len(inferred),const,np.float32)), 'C3':('shuffled',shuf), 'C4':('handcrafted',hand), 'C5':('learned',learned if len(learned) else np.zeros(len(inferred),np.float32)), 'C6':('learned',learned if len(learned) else np.zeros(len(inferred),np.float32))}
            for arm in central_arms:
                key=(arm,fold,seed,0)
                if key in done: continue
                if time.time()-start>=args.budget: break
                mode,vals=arm_specs[arm]; inf=inferred
                if arm=='C0': inf=pd.DataFrame(columns=['src','rel','dst']); vals=np.empty(0)
                # Reset RNG for paired initialization and negative sampling across central arms.
                seed_all(seed*100000+fold)
                model,gate,_=train_central(train,inf,mode,vals,entities,rels,drug_ids,structural,args,seed+fold, fusion=(arm=='C6'))
                metrics,keys,ranks=evaluate(model,gate,arm=='C6',test,ddi,drug_ids,structural,entities,rels); pvals={m:patient_values(m,ranks,keys,p2d) for m in metrics}
                row={'arm':arm,'fold':fold,'seed':seed,'K':0,**metrics,'n_test_queries':len(ranks)}
                for m in metrics: row[m+'_patients']=json.dumps(pvals[m]);
                pd.DataFrame([row],columns=cols).to_csv(raw_path,mode='a',header=False,index=False); done.add((arm,fold,seed,0)); completed+=1
                aa=vals[np.isfinite(vals)] if len(vals) else np.empty(0); alpha_rows.append({'arm':arm,'fold':fold,'seed':seed,'K':0,'n':len(aa),'min':float(aa.min()) if len(aa) else np.nan,'max':float(aa.max()) if len(aa) else np.nan,'mean':float(aa.mean()) if len(aa) else np.nan,'std':float(aa.std()) if len(aa) else np.nan})
            if time.time()-start>=args.budget: break
            for K in (2,3,5):
                for arm in fed_arms:
                    if time.time()-start>=args.budget: break
                    if (arm,fold,seed,K) in done: continue
                    mode={'F0':'baseline','F1':'hand','F2':'learned','F3':'learned_kl'}[arm]
                    # Reuse public structural backbone; client-local DDI subgraphs determine local rules.
                    # Matched RNG initialization across federated arms at the same K/fold/seed.
                    seed_all(seed*100000+fold*100+K)
                    model, fed_alpha=run_federated(train,fold,seed,K,mode,kg,pm,entities,rels,drug_ids,structural,args)
                    gate=ScalarGate(.5)
                    metrics,keys,ranks=evaluate(model,gate,False,test,ddi,drug_ids,structural,entities,rels); pvals={m:patient_values(m,ranks,keys,p2d) for m in metrics}
                    row={'arm':arm,'fold':fold,'seed':seed,'K':K,**metrics,'n_test_queries':len(ranks)}
                    for m in metrics: row[m+'_patients']=json.dumps(pvals[m]);
                    pd.DataFrame([row],columns=cols).to_csv(raw_path,mode='a',header=False,index=False); done.add((arm,fold,seed,K)); completed+=1
                    aa=np.asarray(fed_alpha if arm in ('F2','F3') else fed_alpha, dtype=np.float32)
                    alpha_rows.append({'arm':arm,'fold':fold,'seed':seed,'K':K,'n':len(aa),'min':float(aa.min()) if len(aa) else np.nan,'max':float(aa.max()) if len(aa) else np.nan,'mean':float(aa.mean()) if len(aa) else np.nan,'std':float(aa.std()) if len(aa) else np.nan})
                if time.time()-start>=args.budget: break
            if time.time()-start>=args.budget: break
        if time.time()-start>=args.budget: break
    raw=pd.read_csv(raw_path)
    alpha_table(alpha_rows,args.outdir)
    summarize_bootstrap(raw,args.outdir,args.bootstrap_reps,1234)
    comparison_table(raw,args.outdir)
    print(f'CHECKPOINT: {completed}/{total} combinations completed')
    print(f'RAW: {raw_path}')
    print(f'ELAPSED: {time.time()-start:.2f}s / budget {args.budget:.2f}s')
    if completed<total: print('BUDGET EXPIRED: exited cleanly; rerun to resume from raw_results.csv.')
    if args.dry_run: print('DRY RUN requested; no special data mutation performed.')


if __name__=='__main__': main()
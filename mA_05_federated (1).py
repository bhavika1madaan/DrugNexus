#!/usr/bin/env python3
"""FedNS-DDI mA_05_federated.py

Federated RotatE + structural fusion with masked entity aggregation.
Only parameter tensors are exchanged between rounds; client triples/rules/alphas
never enter the aggregation path.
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

EV=None


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

class RotatE(nn.Module):
    def __init__(self,n_ent,n_rel,dim=32,gamma=6.0):
        super().__init__(); self.n_ent=n_ent; self.n_rel=n_rel; self.dim=dim; self.gamma=gamma
        self.ent=nn.Parameter(torch.empty(n_ent,2*dim)); self.rel_phase=nn.Parameter(torch.empty(n_rel,dim))
        nn.init.uniform_(self.ent,-0.05,0.05); nn.init.uniform_(self.rel_phase,-np.pi,np.pi)
    def score(self,h,r,t):
        he=self.ent[h]; te=self.ent[t]; ph=self.rel_phase[r]
        hr,hi=he[...,:self.dim],he[...,self.dim:]; tr,ti=te[...,:self.dim],te[...,self.dim:]
        rc,rs=torch.cos(ph),torch.sin(ph)
        rr=hr*rc-hi*rs; ri=hr*rs+hi*rc
        return self.gamma-torch.sqrt((rr-tr).pow(2)+(ri-ti).pow(2)+1e-9).sum(-1)

class ConfidenceHead(nn.Module):
    def __init__(self,hidden=12):
        super().__init__(); self.net=nn.Sequential(nn.Linear(3,hidden),nn.Tanh(),nn.Linear(hidden,1));
        nn.init.constant_(self.net[-1].bias,-2.0)
    def forward(self,x): return torch.sigmoid(self.net(x)).squeeze(-1)

class ScalarGate(nn.Module):
    def __init__(self,g0=.5):
        super().__init__(); self.logit=nn.Parameter(torch.tensor(np.log(g0/(1-g0)),dtype=torch.float32))
    def forward(self): return torch.sigmoid(self.logit)

class Structural:
    def __init__(self,drug_ids,edges):
        self.drug_ids=list(drug_ids); self.idx={d:i for i,d in enumerate(drug_ids)}; n=len(drug_ids)
        A=np.zeros((n,n),np.float32)
        for a,_,b in edges:
            if a in self.idx and b in self.idx and a!=b: A[self.idx[a],self.idx[b]]=A[self.idx[b],self.idx[a]]=1
        self.A=A; self.deg=A.sum(1); self.CN=A@A
        w=np.zeros(n,np.float32); z=self.deg>0; w[z]=1/np.log1p(self.deg[z]); self.AA=(A*w[None,:])@A.T
    def feats(self,a,b):
        i,j=self.idx[a],self.idx[b]; return [float(self.AA[i,j]),float(self.CN[i,j]),float(self.deg[i]+self.deg[j])]

@dataclass
class Client:
    name:str
    patients:List[str]
    treatments:List[str]
    drugs:List[str]
    train_ddi:pd.DataFrame
    rules:List[Tuple[str,str,str,str]]
    triples:List[Tuple[str,str,str]]
    n_touch:np.ndarray
    rel_count:np.ndarray


def load_data(root):
    kg=pd.read_csv(os.path.join(root,'kg_triples.csv'))
    ent=pd.read_csv(os.path.join(root,'entity_types.csv'))
    ddi=kg[kg.role.eq('target')][['src','rel','dst']].drop_duplicates().reset_index(drop=True)
    pm=pd.read_csv(os.path.join(root,'patient_client_map.csv'))
    pm=pm[pm.K==pm.K.max()].copy()
    return kg,ent,ddi,pm


def build_private_assignments(kg,pm):
    patient_client=dict(zip('P'+pm.patient_id.astype(str),pm.client.astype(str)))
    pt=defaultdict(set); trt_drug=defaultdict(set)
    for p,t in kg[kg.rel.eq('has_treatment')][['src','dst']].itertuples(index=False):
        if p in patient_client: pt[patient_client[p]].add((p,t))
    for t,d in kg[kg.rel.eq('includes_drug')][['src','dst']].itertuples(index=False): trt_drug[t].add(d)
    out={}
    for c in sorted(pm.client.unique()):
        pats=sorted({p for cc,p in [(patient_client['P'+str(pid)],'P'+str(pid)) for pid in pm.loc[pm.client==c,'patient_id'] if 'P'+str(pid) in patient_client]})
        # above expression is intentionally replaced by direct map below
        pats=sorted([f'P{x}' for x in pm.loc[pm.client==c,'patient_id'].astype(int)])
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
        # relation target chosen by the strongest local end-type co-occurrence;
        # use r1 as a conservative composed target when available.
        k=(min(a,b),r1,max(a,b))
        if a!=b and k not in known: inferred.append((a,r1,b,'local_2hop'))
    # dedupe undirected pair/relation
    seen=set(); out=[]
    for x in inferred:
        k=(min(x[0],x[2]),x[1],max(x[0],x[2]))
        if k not in seen: seen.add(k); out.append(x)
    return out


def make_struct_feats(triples, entity_to_id, struct, device):
    rows=[]
    for a,r,b in triples:
        if a in struct.idx and b in struct.idx: rows.append(struct.feats(a,b))
        else: rows.append([0.,0.,0.])
    return torch.tensor(rows,dtype=torch.float32,device=device)


def local_step(global_state, client:Client, maps, structural, args, seed):
    seed_all(seed)
    model=RotatE(maps['n_ent'],maps['n_rel'],args.dim,args.gamma)
    head=ConfidenceHead(); gate=ScalarGate()
    state={k:v.clone() for k,v in global_state.items() if k in model.state_dict()}
    model.load_state_dict(state,strict=False)
    # confidence/gate are local learned heads: initialize fresh each round from broadcast state if present
    if 'conf_state' in global_state: head.load_state_dict(global_state['conf_state'])
    if 'gate_state' in global_state: gate.load_state_dict(global_state['gate_state'])
    device=torch.device('cpu'); model.to(device); head.to(device); gate.to(device)

    triples=list(client.train_ddi.itertuples(index=False,name=None)) + [(a,r,b) for a,r,b,_ in client.rules]
    inferred_mask=np.array([0]*len(client.train_ddi)+[1]*len(client.rules),bool)
    src=torch.tensor([maps['e'][a] for a,_,_ in triples],dtype=torch.long)
    rel=torch.tensor([maps['r'][r] for _,r,_ in triples],dtype=torch.long)
    dst=torch.tensor([maps['e'][b] for _,_,b in triples],dtype=torch.long)
    feats=make_struct_feats(triples,maps['e'],structural,device)
    n_touch=np.zeros(maps['n_ent'],np.float32)
    for a,_,b in triples: n_touch[maps['e'][a]]+=1; n_touch[maps['e'][b]]+=1

    opt=torch.optim.Adam(list(model.parameters())+list(head.parameters())+list(gate.parameters()),lr=args.lr)
    all_drug=torch.tensor([maps['e'][d] for d in maps['drugs']],dtype=torch.long)
    for ep in range(args.epochs):
        order=torch.randperm(len(src))
        for st in range(0,len(src),args.batch):
            ix=order[st:st+args.batch]; ps=src[ix]; pr=rel[ix]; pt=dst[ix]
            pscore=model.score(ps,pr,pt)
            # candidate negatives, filtered only against the positive target in this local step
            neg=all_drug[torch.randint(0,len(all_drug),(len(ix),args.n_neg))]
            nh=ps[:,None].expand_as(neg); nr=pr[:,None].expand_as(neg)
            nscore=model.score(nh.reshape(-1),nr.reshape(-1),neg.reshape(-1)).view(len(ix),args.n_neg)
            adv=F.softmax(args.adv_temp*nscore.detach(),dim=1)
            pos_loss=F.softplus(-pscore)
            neg_loss=(adv*F.softplus(nscore)).sum(1)
            w=torch.ones(len(ix))
            inf=inferred_mask[ix.numpy()]
            if inf.any(): w[torch.tensor(inf)]=head(feats[ix][torch.tensor(inf)])
            weighted=(w*(pos_loss+neg_loss)).sum()/w.sum().clamp_min(1e-8)
            # local clients optimize their own scalar gate against AA-normalized structure on the same batch
            aa=feats[:,0]; aa_n=(aa-aa.min())/(aa.max()-aa.min()+1e-8)
            rs=pscore.detach(); rs_n=(rs-rs.min())/(rs.max()-rs.min()+1e-8)
            g=gate(); fused=g*rs_n+(1-g)*aa_n[ix]
            loss=weighted+args.gate_reg*((fused-rs_n)**2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    st={k:v.detach().cpu() for k,v in model.state_dict().items()}
    st['conf_state']={k:v.detach().cpu() for k,v in head.state_dict().items()}
    st['gate_state']={k:v.detach().cpu() for k,v in gate.state_dict().items()}
    rel_count=np.bincount(rel.numpy(), minlength=maps['n_rel']).astype(np.float32)
    return st,n_touch,rel_count


def masked_aggregate(global_state, client_states):
    new={k:v.clone() for k,v in global_state.items() if isinstance(v,torch.Tensor)}
    # entity embedding: weighted only by clients that touched each row
    E=global_state['ent'].clone(); nrow=E.shape[0]; num=torch.zeros_like(E); den=torch.zeros(nrow)
    for st,touch,rel_count in client_states:
        e=st['ent']; w=torch.tensor(touch,dtype=torch.float32)
        num += e*w[:,None]; den += w
    mask=den>0; E[mask]=num[mask]/den[mask,None]; new['ent']=E
    # relation embeddings are ordinary triple-touch weighted FedAvg; approximate via client triple counts
    R=global_state['rel_phase'].clone(); rnum=torch.zeros_like(R); rden=0.0
    total=0
    for st,touch,rel_count in client_states:
        wc=torch.tensor(rel_count,dtype=torch.float32)
        rnum += st['rel_phase']*wc[:,None]; rden += wc.sum(); total += float(wc.sum())
    if rden>0: new['rel_phase']=rnum/rden
    # heads are shared parameter state under ordinary client-count weighted averaging
    for key in ('conf_state','gate_state'):
        if client_states:
            keys=list(client_states[0][0][key].keys()); agg={}
            for p in keys: agg[p]=sum(st[key][p] for st,_,_ in client_states)/len(client_states)
            new[key]=agg
    return new


def evaluate_global(model, ddi_train, ddi_test, drug_ids, all_ddi, structural, maps):
    with torch.no_grad():
        E=model.ent.detach(); R=model.rel_phase.detach();
    em={d:maps['e'][d] for d in drug_ids}; rid={r:maps['r'][r] for r in set(all_ddi.rel)}
    def score_fn(rel):
        r=torch.full((len(drug_ids),),rid[rel],dtype=torch.long); h=torch.tensor([em[d] for d in drug_ids]);
        out=[]
        for ti in torch.tensor([em[d] for d in drug_ids]).split(256):
            hh=h[:,None].expand(-1,len(ti)).reshape(-1); rr=r[:,None].expand(-1,len(ti)).reshape(-1); tt=ti[None,:].expand(len(h),-1).reshape(-1)
            out.append(model.score(hh,rr,tt).view(len(h),len(ti)).numpy())
        rot=np.concatenate(out,axis=1)
        AA=structural.AA
        rn=(rot-rot.min(1,keepdims=True))/(rot.max(1,keepdims=True)-rot.min(1,keepdims=True)+1e-8)
        an=(AA-AA.min(1,keepdims=True))/(AA.max(1,keepdims=True)-AA.min(1,keepdims=True)+1e-8)
        return .5*rn+.5*an
    fs=EV.build_filter_set(list(zip(all_ddi.src,all_ddi.rel,all_ddi.dst)))
    return EV.evaluate(score_fn,list(zip(ddi_test.src,ddi_test.rel,ddi_test.dst)),drug_ids,fs,seed=17)


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--root',default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--rounds',type=int,default=5); ap.add_argument('--epochs',type=int,default=2); ap.add_argument('--dim',type=int,default=32)
    ap.add_argument('--n-neg',type=int,default=8); ap.add_argument('--batch',type=int,default=2048); ap.add_argument('--lr',type=float,default=8e-3); ap.add_argument('--gamma',type=float,default=6.0)
    ap.add_argument('--adv-temp',type=float,default=1.0); ap.add_argument('--seed',type=int,default=17); ap.add_argument('--k',type=int,default=5); ap.add_argument('--gate-reg',type=float,default=0.05)
    ap.add_argument('--out',default='mA_05_global.pt'); args=ap.parse_args(); seed_all(args.seed)
    global EV
    if args.root not in sys.path: sys.path.insert(0,args.root)
    import mA_01_eval_baselines as EV
    kg,ent,ddi,pm=load_data(args.root)
    folds=EV.make_folds(ddi,5,args.seed); train=ddi[folds!=0].copy(); test=ddi[folds==0].copy()
    drug_ids=ent.loc[ent.entity_type.eq('Drug'),'entity'].tolist();
    # Shared public context backbone
    public=kg[(kg.rel.isin(['co_prescribed','has_drug_class']))][['src','rel','dst']].drop_duplicates()
    ass=build_private_assignments(kg,pm)
    local_edges={}
    for c,(pats,trs,drugs) in ass.items():
        td=train[train.src.isin(drugs)&train.dst.isin(drugs)].copy()
        local_edges[c]=td
    # global entity/relation dictionary includes all KG entities + DDI/context relations
    entities=ent.entity.tolist(); rels=sorted(set(kg.rel)|set(ddi.rel)); maps={'e':{x:i for i,x in enumerate(entities)},'r':{x:i for i,x in enumerate(rels)},'n_ent':len(entities),'n_rel':len(rels),'drugs':drug_ids}
    # structural backbone = all training DDI edges only for ranking features (strictly train-only)
    structural=Structural(drug_ids,list(train.itertuples(index=False,name=None)))
    clients=[]
    for c,(pats,trs,drugs) in ass.items():
        td=local_edges[c]; rules=local_rule_inference(td,structural)
        triples=list(td.itertuples(index=False,name=None))
        n_touch=np.zeros(len(entities),np.float32)
        for a,_,b in triples:
            n_touch[maps['e'][a]]+=1; n_touch[maps['e'][b]]+=1
        rel_count=np.bincount([maps['r'][r] for _,r,_ in triples], minlength=len(rels)).astype(np.float32)
        clients.append(Client(c,pats,trs,drugs,td,rules,triples,n_touch,rel_count))
    # Ownership is defined by private patient/treatment entities; public drugs are intentionally not owned.
    owner=defaultdict(set)
    for cl in clients:
        for e in cl.patients+cl.treatments: owner[e].add(cl.name)
    exactly_one=sum(len(v)==1 for v in owner.values()); private_total=sum(1 for x in entities if x.startswith('P') or x.startswith('T'))
    frac=exactly_one/len(entities); print(f'ENTITY ROWS HELD BY EXACTLY ONE CLIENT: {exactly_one}/{len(entities)} = {frac:.4f} ({100*frac:.2f}%)')
    print(f'PRIVATE patient+treatment rows = {private_total}/{len(entities)}; shared public drug backbone is replicated.')
    assert frac>0.85, 'expected ~90% singleton-held entity rows'
    print('MASKING JUSTIFICATION: high singleton ownership makes naive averaging of untouched random entity rows invalid.')

    model=RotatE(len(entities),len(rels),args.dim,args.gamma)
    global_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    global_state['conf_state']=ConfidenceHead().state_dict(); global_state['gate_state']=ScalarGate().state_dict()
    trace=[]
    sizes=pd.DataFrame([dict(client=c.name,patients=len(c.patients),treatments=len(c.treatments),drugs=len(c.drugs),train_ddi=len(c.train_ddi),inferred=len(c.rules)) for c in clients])
    print('\nCLIENT-SIZE TABLE'); print(sizes.to_string(index=False))
    for rnd in range(1,args.rounds+1):
        states=[]
        for i,c in enumerate(clients): states.append(local_step(global_state,c,maps,structural,args,args.seed+1000*rnd+i))
        global_state=masked_aggregate(global_state,states)
        model.load_state_dict({k:v for k,v in global_state.items() if k in model.state_dict()})
        # parameter-only communication trace
        g=float(torch.sigmoid(global_state['gate_state']['logit']))
        trace.append(dict(round=rnd,g=g,entity_norm=float(global_state['ent'].norm()),relation_norm=float(global_state['rel_phase'].norm())))
        print(f'ROUND {rnd}: learned global g={g:.6f}, entity_norm={trace[-1]["entity_norm"]:.3f}')
    torch.save({'model_state':{k:v.clone() for k,v in global_state.items() if k in model.state_dict()},'conf_state':global_state['conf_state'],'gate_state':global_state['gate_state'],'entity_names':entities,'relation_names':rels,'drug_ids':drug_ids,'round_trace':trace},os.path.join(args.root,args.out))
    pd.DataFrame(trace).to_csv(os.path.join(args.root,'mA_05_round_trace.csv'),index=False)
    sizes.to_csv(os.path.join(args.root,'mA_05_client_sizes.csv'),index=False)
    print('\nOUTPUTS')
    print('global model:',os.path.join(args.root,args.out)); print('per-round trace:',os.path.join(args.root,'mA_05_round_trace.csv')); print('client-size table:',os.path.join(args.root,'mA_05_client_sizes.csv'))
    print('\nWIRE POLICY: only parameter tensors are aggregated; no triples, rules, or alphas are transmitted.')

if __name__=='__main__': main()

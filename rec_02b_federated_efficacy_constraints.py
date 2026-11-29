#!/usr/bin/env python3
"""
rec_02b_constrained_efficacy.py — differentiable symbolic constraints for the
federated efficacy model from Step R2.

The feature ladder is unchanged from rec_02_federated_efficacy.py. NO DDI,
interaction, or symbolic features are added as inputs. Clinical knowledge enters
only through differentiable output constraints evaluated on paired counterfactual
inputs built from real TRAINING-fold feature rows.

TOTAL LOCAL LOSS
    BCE(y, y_hat) + lambda_sym * sum_c mean(relu(margin - delta_c)^2)
where delta_c = p_favoured - p_disfavoured.

Constraints:
  C1 EGFR marker benefit: positive > negative for EGFR-TKI candidates.
  C2 EGFR acquired resistance: TKI-naive > prior EGFR-TKI progression.
  C3 ALK marker benefit: positive > negative for ALK-inhibitor candidates.
  C4 ALK retreatment penalty: non-reuse > reuse; optional via --include-c4.

Counterfactual pairs are constructed once per outer fold/client from TRAINING
rows, cached as index tensors, and reused across epochs. Marker flips update the
whole one-hot group and molmar_tested coherently. One-hot validity is asserted.

Federation uses ordinary sample-count-weighted FedAvg because this is a patient-
level efficacy model. The symbolic constraints are identical global knowledge
and never cross the wire.

Recalibration (Platt or isotonic) is fitted INSIDE the training fold after
constrained training. The downstream probability remains calibrated and the
risk channel is not mixed here.

Outputs:
  constrained_efficacy_predictions.csv
  lambda_sweep.csv
  violation_rates.csv
  calibration_by_lambda.csv
  client_drift.csv
"""
from __future__ import annotations
import argparse, math, os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit

DEFAULT_SEEDS=[0,1,2,3,4,42,100]
DEFAULT_KS=[2,3,5]
N_SPLITS=5
DEFAULT_LAMBDAS=[0.0,0.1,0.5,1.0,5.0]
BASE_COLS=["stage_initial","histology","gender","age_group","smoking","comorbidity","egfr_status","alk_status","molmar_tested"]
HISTORY_COLS=["n_prior_lines","prior_any_progression","prior_best_was_response","n_prior_distinct_drugs","prior_platinum_exposed","prior_io_exposed","cand_reuses_prior_drug","cand_class_seen_before","prior_egfr_tki_progressed","prior_alk_inhibitor_progressed"]


def norm(v): return "" if pd.isna(v) else str(v).strip()

def seed_all(seed):
    np.random.seed(seed); torch.manual_seed(seed)

def strat_label(df):
    y=pd.to_numeric(df["label_objective_response"],errors="coerce")
    if y.nunique(dropna=True)<2 and "label_disease_control" in df:
        y=pd.to_numeric(df["label_disease_control"],errors="coerce")
    return y.fillna(0).astype(int).to_numpy()

def fixed_folds(df, seed=17):
    y=strat_label(df); g=df.patient_id.astype(str).to_numpy(); X=np.zeros((len(df),1),np.float32)
    out=np.full(len(df),-1,int); cv=StratifiedGroupKFold(N_SPLITS,shuffle=True,random_state=seed)
    for f,(_,te) in enumerate(cv.split(X,y,g)): out[te]=f
    return out

def client_map(path,K):
    m=pd.read_csv(path); m=m[m.K.astype(int)==K].copy()
    if m.empty: raise ValueError(f"No patient_client_map rows for K={K}")
    return dict(zip(m.patient_id.astype(str),m.client.astype(str)))

class Preprocessor:
    def __init__(self,cat_cols,num_cols,drug_cols):
        self.cat_cols=cat_cols; self.num_cols=num_cols; self.drug_cols=drug_cols
        self.cat_values={}; self.medians={}; self.fitted=False
    def fit(self,df):
        for c in self.cat_cols:
            vals=df[c].map(norm).replace("","__MISSING__").astype(str)
            self.cat_values[c]=sorted(vals.unique().tolist())
        for c in self.num_cols:
            x=pd.to_numeric(df[c],errors="coerce"); self.medians[c]=float(x.median()) if x.notna().any() else 0.0
        self.fitted=True; return self
    def cat_block(self,df):
        blocks=[]
        for c in self.cat_cols:
            vals=df[c].map(norm).replace("","__MISSING__").astype(str)
            idx={v:i for i,v in enumerate(self.cat_values[c])}; arr=np.zeros((len(df),len(idx)),np.float32)
            for i,v in enumerate(vals): arr[i,idx.get(v,idx.get("__MISSING__",0))]=1.0
            blocks.append(arr)
        return np.hstack(blocks) if blocks else np.zeros((len(df),0),np.float32)
    def transform(self,df):
        if not self.fitted: raise RuntimeError("preprocessor not fitted")
        cat=self.cat_block(df)
        nums=[]
        for c in self.num_cols:
            x=pd.to_numeric(df[c],errors="coerce").fillna(self.medians[c]).to_numpy(float); nums.append(x)
        num=np.column_stack(nums).astype(np.float32) if nums else np.zeros((len(df),0),np.float32)
        drug=df[self.drug_cols].apply(pd.to_numeric,errors="coerce").fillna(0).to_numpy(np.float32)
        return np.hstack([cat,drug,num]).astype(np.float32)
    def categorical_slice(self,c):
        if c not in self.cat_cols: raise KeyError(c)
        j=self.cat_cols.index(c)
        off=sum(len(self.cat_values[x]) for x in self.cat_cols[:j])
        return slice(off,off+len(self.cat_values[c]))

class MLP(nn.Module):
    def __init__(self,d,seed=0):
        super().__init__(); torch.manual_seed(seed)
        self.net=nn.Sequential(nn.Linear(d,64),nn.ReLU(),nn.Dropout(0.10),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x): return self.net(x).squeeze(-1)

def state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
def avg_states(states):
    total=sum(n for _,n in states); out={}
    for k in states[0][0]: out[k]=sum(st[k]*float(n) for st,n in states)/float(total)
    return out

def param_vec(st): return torch.cat([v.reshape(-1).float() for v in st.values()])
def mean_pairwise_drift(states):
    if len(states)<2: return 0.0
    vec=[param_vec(s) for s,_ in states]; ds=[]
    for i in range(len(vec)):
        for j in range(i+1,len(vec)): ds.append(float(torch.linalg.vector_norm(vec[i]-vec[j]).item()))
    return float(np.mean(ds)) if ds else 0.0

def build_pairs(Xdf, pp, include_c4=True):
    """Return cached pair tensors: {C: (fav_X, dis_X)} built once from this client."""
    pairs={}
    work=Xdf.reset_index(drop=True).copy()
    def eligible(mask): return work.index[mask.to_numpy()].to_numpy(dtype=np.int64)
    # We encode real rows, then mutate encoded categorical/numeric fields.
    X=pp.transform(work)
    # one-hot validity helper
    def flip_status(Xbase, cat, value):
        Z=Xbase.copy(); sl=pp.categorical_slice(cat); cols=pp.cat_values[cat]
        if value not in cols: return None
        Z[:,sl]=0.0; Z[:,sl.start+cols.index(value)]=1.0
        # molmar_tested consistency: marker status positive/negative => tested=1; negative/positive are tested too.
        if cat in ("egfr_status","alk_status") and "molmar_tested" in pp.num_cols:
            ni=len(pp.cat_cols)*0  # no-op; actual numeric offset computed below
            # numeric block starts after categorical + drug block
            num_start=sum(len(pp.cat_values[c]) for c in pp.cat_cols)+len(pp.drug_cols)
            col=num_start+pp.num_cols.index("molmar_tested")
            Z[:,col]=1.0
        return Z
    # C1
    mask=work.candidate_regimen_class.astype(str).str.lower().str.contains("egfr-tki",regex=False,na=False)
    if mask.any():
        idx=eligible(mask); base=X[idx]
        fav=flip_status(base,"egfr_status","positive"); dis=flip_status(base,"egfr_status","negative")
        if fav is not None and dis is not None: pairs["C1"]=(idx,fav,dis)
    # C2
    mask=(work.candidate_regimen_class.astype(str).str.lower().str.contains("egfr-tki",regex=False,na=False) & work.egfr_status.astype(str).str.lower().eq("positive"))
    if mask.any():
        idx=eligible(mask); fav=X[idx].copy(); dis=X[idx].copy()
        ns=sum(len(pp.cat_values[c]) for c in pp.cat_cols)+len(pp.drug_cols); col=ns+pp.num_cols.index("prior_egfr_tki_progressed")
        fav[:,col]=0.0; dis[:,col]=1.0; pairs["C2"]=(idx,fav,dis)
    # C3/C4 analogues
    mask=work.candidate_regimen_class.astype(str).str.lower().str.contains("alk-inhibitor",regex=False,na=False)
    if mask.any():
        idx=eligible(mask); base=X[idx]
        fav=flip_status(base,"alk_status","positive"); dis=flip_status(base,"alk_status","negative")
        if fav is not None and dis is not None: pairs["C3_marker"]=(idx,fav,dis)
    mask=(work.candidate_regimen_class.astype(str).str.lower().str.contains("alk-inhibitor",regex=False,na=False) & work.alk_status.astype(str).str.lower().eq("positive"))
    if mask.any():
        idx=eligible(mask); fav=X[idx].copy(); dis=X[idx].copy(); ns=sum(len(pp.cat_values[c]) for c in pp.cat_cols)+len(pp.drug_cols); col=ns+pp.num_cols.index("prior_alk_inhibitor_progressed"); fav[:,col]=0.0; dis[:,col]=1.0
        pairs["C3_resistance"]=(idx,fav,dis)
    if include_c4:
        idx=eligible(pd.to_numeric(work.cand_reuses_prior_drug,errors="coerce").fillna(0).isin([0,1]))
        if len(idx):
            fav=X[idx].copy(); dis=X[idx].copy(); ns=sum(len(pp.cat_values[c]) for c in pp.cat_cols)+len(pp.drug_cols); col=ns+pp.num_cols.index("cand_reuses_prior_drug"); fav[:,col]=0.0; dis[:,col]=1.0; pairs["C4"]=(idx,fav,dis)
    # Validate one-hot groups on all flipped matrices.
    for cname,(_,fav,dis) in pairs.items():
        for Z in (fav,dis):
            off=0
            for cat in pp.cat_cols:
                sl=slice(off,off+len(pp.cat_values[cat])); sums=Z[:,sl].sum(axis=1)
                if not np.allclose(sums,1.0): raise AssertionError(f"Invalid one-hot after {cname} flip for {cat}")
                off=sl.stop
    return pairs

def bce_train_local(global_state,X,y,seed,epochs,lr,batch,pairs,lambda_sym,margin):
    model=MLP(X.shape[1],seed); model.load_state_dict(global_state); opt=torch.optim.Adam(model.parameters(),lr=lr); bce=nn.BCEWithLogitsLoss(); g=torch.Generator().manual_seed(seed)
    idx=torch.arange(len(y))
    for _ in range(epochs):
        idx=idx[torch.randperm(len(idx),generator=g)]
        for s in range(0,len(idx),batch):
            b=idx[s:s+batch]; xb=torch.from_numpy(X[b.numpy()]); yb=torch.from_numpy(y[b.numpy()].astype(np.float32)); opt.zero_grad(); loss=bce(model(xb),yb)
            if lambda_sym>0 and pairs:
                penalty_terms=[]
                for _,fav,dis in pairs.values():
                    pf=torch.sigmoid(model(torch.from_numpy(fav))); pd=torch.sigmoid(model(torch.from_numpy(dis))); delta=pf-pd
                    penalty_terms.append(torch.relu(torch.tensor(margin)-delta).pow(2).mean())
                loss=loss+lambda_sym*sum(penalty_terms)
            loss.backward(); opt.step()
    return state(model),len(y)

def predict_state(st,X):
    m=MLP(X.shape[1],0); m.load_state_dict(st); m.eval();
    with torch.no_grad(): return torch.sigmoid(m(torch.from_numpy(X))).numpy()

def fit_cal(prob,y,method):
    if len(np.unique(y))<2:return None
    if method=="isotonic":
        o=IsotonicRegression(out_of_bounds="clip"); o.fit(prob,y); return (method,o)
    z=np.clip(prob,1e-5,1-1e-5); lr=LogisticRegression(C=10,solver="lbfgs"); lr.fit(np.log(z/(1-z)).reshape(-1,1),y); return ("platt",lr)

def apply_cal(cal,p):
    p=np.clip(p,1e-6,1-1e-6)
    if cal is None:return p
    kind,o=cal
    if kind=="isotonic":return np.clip(o.predict(p),1e-6,1-1e-6)
    z=np.log(np.clip(p,1e-5,1-1e-5)/(1-np.clip(p,1e-5,1-1e-5))).reshape(-1,1); return o.predict_proba(z)[:,1]

def calibration_slope(y,p):
    if len(np.unique(y))<2:return np.nan
    z=np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))).reshape(-1,1)
    lr=LogisticRegression(C=1e6,solver="lbfgs").fit(z,y)
    return float(lr.coef_[0,0])

def cluster_boot_auc(df, ycol="y", pcol="p", groupcol="patient_id", B=400, seed=7):
    if df.empty:return (np.nan,np.nan,np.nan)
    groups=df[groupcol].astype(str).unique(); rng=np.random.default_rng(seed); vals=[]
    gm=df.groupby(groupcol)
    for _ in range(B):
        samp=rng.choice(groups,size=len(groups),replace=True); boot=pd.concat([gm.get_group(g) for g in samp],ignore_index=True)
        if boot[ycol].nunique()<2:continue
        vals.append(roc_auc_score(boot[ycol],boot[pcol]))
    if not vals:return (np.nan,np.nan,np.nan)
    a=float(np.mean([roc_auc_score(df[ycol],df[pcol])]))
    return a,float(np.quantile(vals,.025)),float(np.quantile(vals,.975))

def violations(st,pairs,margin):
    out={}
    for cname,(_,fav,dis) in pairs.items():
        pf=predict_state(st,fav); pd=predict_state(st,dis); d=pf-pd; out[cname]=float(np.mean(d<margin)) if len(d) else np.nan
    return out

def make_features(df):
    d=df.copy()
    if "comorbidity" not in d and "comorbidity_any" in d:d["comorbidity"]=d["comorbidity_any"]
    cat=["stage_initial","histology","gender","age_group","smoking","comorbidity","egfr_status","alk_status","candidate_regimen_class"]
    num=["molmar_tested"]+HISTORY_COLS
    drug=sorted([c for c in d.columns if c.startswith("cand_drug__")])
    req=cat+num+drug
    miss=[c for c in req if c not in d.columns]
    if miss: raise ValueError(f"Missing M5 columns: {miss}")
    forbidden=[c for c in d.columns if c == "has_response" or c.startswith("Resp_")]
    if forbidden:
        raise RuntimeError("Outcome leakage detected in efficacy features: " + str(sorted(forbidden)))
    return cat,num,drug,d

def reliability(y,p,seed,fold,K,lam,model,split,bins=10):
    rows=[]; edges=np.linspace(0,1,bins+1)
    for b in range(bins):
        m=(p>=edges[b])&(p<=edges[b+1] if b==bins-1 else p<edges[b+1]);
        rows.append(dict(seed=seed,fold=fold,K=K,lambda_sym=lam,model=model,split=split,bin=b,mean_pred=float(p[m].mean()) if m.any() else np.nan,frac_positive=float(y[m].mean()) if m.any() else np.nan,n=int(m.sum())))
    return rows

def face_checks(rows):
    # Percentile comparisons are computed externally; this helper only keeps schema.
    return rows

def main():
    ap=argparse.ArgumentParser()
    root=Path(__file__).resolve().parent
    ap.add_argument("--data",default=str(root/"decision_points_nsclc.csv")); ap.add_argument("--candidates",default=str(root/"candidates.csv")); ap.add_argument("--client-map",default=str(root/"patient_client_map.csv")); ap.add_argument("--outdir",default=str(root)); ap.add_argument("--Ks",nargs="+",type=int,default=DEFAULT_KS); ap.add_argument("--seeds",nargs="+",type=int,default=DEFAULT_SEEDS); ap.add_argument("--folds",nargs="+",type=int,default=list(range(N_SPLITS))); ap.add_argument("--lambdas",nargs="+",type=float,default=DEFAULT_LAMBDAS); ap.add_argument("--margin",type=float,default=.05); ap.add_argument("--include-c4",action=argparse.BooleanOptionalAction,default=True); ap.add_argument("--local-epochs",type=int,default=2); ap.add_argument("--fed-rounds",type=int,default=3); ap.add_argument("--local-lr",type=float,default=2e-3); ap.add_argument("--batch",type=int,default=128); ap.add_argument("--calibration",choices=["platt","isotonic"],default="platt"); ap.add_argument("--bootstrap",type=int,default=400)
    args=ap.parse_args(); out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(args.data).reset_index(drop=True)
    if "comorbidity" not in data and "comorbidity_any" in data:data["comorbidity"]=data["comorbidity_any"]
    folds=fixed_folds(data,17); data["fold"]=folds
    cand=pd.read_csv(args.candidates); cand=cand[cand.eligible.astype(int)==1].copy()
    # Canonical candidate representations from observed rows; no labels are used in features.
    drug_cols=sorted([c for c in data.columns if c.startswith("cand_drug__")])
    canonical=data.drop_duplicates("candidate_exact_regimen")[["candidate_exact_regimen","candidate_regimen_class"]+drug_cols].copy()
    cand=cand.rename(columns={"candidate_regimen":"candidate_exact_regimen"}).merge(canonical,on="candidate_exact_regimen",how="left",suffixes=("","_canon"))
    if "candidate_regimen_class_canon" in cand:cand["candidate_regimen_class"]=cand["candidate_regimen_class"].fillna(cand["candidate_regimen_class_canon"])
    for c in drug_cols:
        cc=c+"_canon" if c+"_canon" in cand else c
        if cc!=c:
            cand[c]=cand[c].fillna(cand[cc])
    cand["fold"]=cand["decision_point"].map(dict(enumerate(folds))).astype(int)
    # carry all patient/history features from the decision row
    pt=data.reset_index().rename(columns={"index":"decision_point"})
    dropcand=set(["candidate_exact_regimen","candidate_regimen_class","label_objective_response","label_disease_control","fold"]+drug_cols)
    carry=[c for c in pt.columns if c not in dropcand and c not in cand.columns]
    carry_key=["decision_point","patient_id","decision_line"]
    cand=cand.merge(pt[carry_key+carry],on=carry_key,how="left")
    if "patient_id" not in cand: raise ValueError("candidate rows need patient_id")
    all_cmp=[]; all_pred=[]; all_viol=[]; all_cal=[]; all_drift=[]
    # For each setting, train from outer training fold and evaluate observed held-out rows.
    for K in args.Ks:
        cmap=client_map(Path(args.client_map),K); data["client"]=data.patient_id.astype(str).map(cmap); cand["client"]=cand.patient_id.astype(str).map(cmap)
        for seed in args.seeds:
            for fold in args.folds:
                train=data[(data.fold!=fold)&data.label_objective_response.isin([0,1])].copy(); val=data[(data.fold==fold)&data.label_objective_response.isin([0,1])].copy()
                if train.empty or val.empty: continue
                # fold-local preprocessing
                cat,num,drug,train=make_features(train); pp=Preprocessor(cat,num,drug).fit(train); Xtr=pp.transform(train); ytr=train.label_objective_response.astype(int).to_numpy()
                Xv=pp.transform(val); yv=val.label_objective_response.astype(int).to_numpy()
                # Inner grouped calibration split
                groups=train.patient_id.astype(str).to_numpy(); y=train.label_objective_response.astype(int).to_numpy(); gi=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+1000+fold); tri,cali=next(gi.split(np.zeros((len(train),1)),y,groups)); caldf=train.iloc[cali].copy(); Xcal=pp.transform(caldf); ycal=caldf.label_objective_response.astype(int).to_numpy()
                ctest=cand[cand.fold==fold].copy(); Xcand=pp.transform(ctest) if not ctest.empty else np.zeros((0,Xtr.shape[1]),np.float32)
                # initial global state fixed per lambda/seed to make ablation paired
                init=state(MLP(Xtr.shape[1],seed))
                for lam in args.lambdas:
                    gstate=init
                    last_drift=[]
                    # cached pair tensors per client, built once for this fold/lambda run from training rows
                    pair_cache={}
                    for client,grp in train.dropna(subset=["client"]).groupby("client"):
                        pair_cache[client]=build_pairs(grp.reset_index(drop=True),pp,args.include_c4)
                    for fr in range(args.fed_rounds):
                        local_states=[]
                        for client,grp in train.dropna(subset=["client"]).groupby("client"):
                            Xc=pp.transform(grp); yc=grp.label_objective_response.astype(int).to_numpy(); ps=pair_cache.get(client,{})
                            ls=bce_train_local(gstate,Xc,yc,seed+fr*1000+abs(hash(str(client)))%1000,args.local_epochs,args.local_lr,args.batch,ps,lam,args.margin); local_states.append(ls)
                        drift=mean_pairwise_drift(local_states); last_drift.append(drift); all_drift.append(dict(K=K,seed=seed,fold=fold,lambda_sym=lam,round=fr,mean_pairwise_l2=drift,n_clients=len(local_states)))
                        gstate=avg_states(local_states)
                    # validation + calibration from constrained global model
                    raw_cal=predict_state(gstate,Xcal); calibrator=fit_cal(raw_cal,ycal,args.calibration)
                    raw_val=predict_state(gstate,Xv); prob_val=apply_cal(calibrator,raw_val)
                    raw_cand=predict_state(gstate,Xcand) if len(Xcand) else np.array([]); prob_cand=apply_cal(calibrator,raw_cand) if len(raw_cand) else raw_cand
                    # held-out observed validation metrics
                    auc,lo,hi=cluster_boot_auc(pd.DataFrame({"patient_id":val.patient_id.astype(str),"y":yv,"p":prob_val}),B=args.bootstrap,seed=seed+fold+int(lam*1000)+K*7)
                    brier=brier_score_loss(yv,prob_val); slope=calibration_slope(yv,prob_val)
                    # reliability curves for both calibration and validation
                    all_cal += reliability(ycal,apply_cal(calibrator,raw_cal),seed,fold,K,lam,"federated","calibration")
                    all_cal += reliability(yv,prob_val,seed,fold,K,lam,"federated","validation")
                    # validation constraint violation rates from real validation rows, using cloned inputs
                    vpair=build_pairs(val.reset_index(drop=True),pp,args.include_c4)
                    vviol=violations(gstate,vpair,args.margin)
                    for c,v in vviol.items(): all_viol.append(dict(K=K,seed=seed,fold=fold,lambda_sym=lam,constraint=c,violation_rate=v,n_pairs=len(vpair[c][0]) if c in vpair else 0,split="validation"))
                    # also train-local violations after training for audit (aggregated client-weighted by pairs)
                    for client,grp in train.dropna(subset=["client"]).groupby("client"):
                        ppairs=pair_cache.get(client,{})
                        vv=violations(gstate,ppairs,args.margin)
                        for c,v in vv.items(): all_viol.append(dict(K=K,seed=seed,fold=fold,lambda_sym=lam,constraint=c,violation_rate=v,n_pairs=len(ppairs[c][0]) if c in ppairs else 0,split="train_clients"))
                    # predictions for every eligible candidate in this held-out fold
                    ctest_reset=ctest.reset_index(drop=True).copy()
                    ctest_reset["prob"] = prob_cand
                    for i,row in ctest_reset.iterrows():
                        all_pred.append(dict(decision_point=int(row.decision_point),candidate=row.candidate_exact_regimen,prob=float(row.prob),fold=fold,seed=seed,K=K,lambda_sym=lam,observed_regimen=int(row.get("observed_regimen",0))))

                    # Step-R3 face-validity diagnostics on candidate-set percentiles.
                    # Percentile is computed within the SAME decision point, so comparisons are not driven by candidate-set size.
                    if not ctest_reset.empty:
                        ctest_reset["percentile"] = ctest_reset.groupby("decision_point")["prob"].rank(method="average", pct=True)
                    def _mean_pct(mask):
                        return float(ctest_reset.loc[mask,"percentile"].mean()) if mask.any() else np.nan
                    clss=ctest_reset.candidate_regimen_class.astype(str).str.lower() if not ctest_reset.empty else pd.Series([],dtype=str)
                    egfr_mask=clss.str.contains("egfr-tki",regex=False,na=False) if not ctest_reset.empty else pd.Series([],dtype=bool)
                    alk_mask=clss.str.contains("alk-inhibitor",regex=False,na=False) if not ctest_reset.empty else pd.Series([],dtype=bool)
                    egfr_pos=egfr_mask & ctest_reset.egfr_status.astype(str).str.lower().eq("positive")
                    egfr_negut=egfr_mask & ~egfr_pos
                    egfr_naive=egfr_pos & pd.to_numeric(ctest_reset.prior_egfr_tki_progressed,errors="coerce").fillna(0).eq(0)
                    egfr_prog=egfr_pos & pd.to_numeric(ctest_reset.prior_egfr_tki_progressed,errors="coerce").fillna(0).eq(1)
                    alk_pos=alk_mask & ctest_reset.alk_status.astype(str).str.lower().eq("positive")
                    alk_negut=alk_mask & ~alk_pos
                    alk_naive=alk_pos & pd.to_numeric(ctest_reset.prior_alk_inhibitor_progressed,errors="coerce").fillna(0).eq(0)
                    alk_prog=alk_pos & pd.to_numeric(ctest_reset.prior_alk_inhibitor_progressed,errors="coerce").fillna(0).eq(1)
                    f1_pos,f1_ctrl=_mean_pct(egfr_pos),_mean_pct(egfr_negut)
                    f2_naive,f2_prog=_mean_pct(egfr_naive),_mean_pct(egfr_prog)
                    f3_pos,f3_ctrl=_mean_pct(alk_pos),_mean_pct(alk_negut)
                    f3_naive,f3_prog=_mean_pct(alk_naive),_mean_pct(alk_prog)
                    f1_pass=bool(np.isfinite(f1_pos) and np.isfinite(f1_ctrl) and f1_pos>f1_ctrl)
                    f2_pass=bool(np.isfinite(f2_naive) and np.isfinite(f2_prog) and f2_naive>f2_prog)
                    f3_pass=bool(np.isfinite(f3_pos) and np.isfinite(f3_ctrl) and f3_pos>f3_ctrl and (not np.isfinite(f3_naive) or not np.isfinite(f3_prog) or f3_naive>f3_prog))

                    # Simple AUROC etc used in required lambda table; bootstrap CI is patient-level.
                    all_cmp.append(dict(K=K,seed=seed,fold=fold,lambda_sym=lam,auroc=auc,auc_ci_lo=lo,auc_ci_hi=hi,brier=brier,calibration_slope=slope,mean_client_drift=float(np.mean(last_drift)),last_round_drift=float(last_drift[-1] if last_drift else np.nan),n_validation=len(val),F1=f1_pass,F2=f2_pass,F3=f3_pass,F1_pos_pct=f1_pos,F1_neguntested_pct=f1_ctrl,F2_naive_pct=f2_naive,F2_progressed_pct=f2_prog,F3_pos_pct=f3_pos,F3_neguntested_pct=f3_ctrl,F3_naive_pct=f3_naive,F3_progressed_pct=f3_prog))
                    print(f"K={K} seed={seed} fold={fold} lambda={lam:g}: AUROC={auc:.3f} CI=({lo:.3f},{hi:.3f}) Brier={brier:.3f} drift={np.mean(last_drift):.3f}")
    cmpdf=pd.DataFrame(all_cmp); preddf=pd.DataFrame(all_pred); vdf=pd.DataFrame(all_viol); caldf=pd.DataFrame(all_cal); drift=pd.DataFrame(all_drift)
    preddf.to_csv(out/"constrained_efficacy_predictions.csv",index=False); cmpdf.to_csv(out/"lambda_sweep.csv",index=False); vdf.to_csv(out/"violation_rates.csv",index=False); caldf.to_csv(out/"calibration_by_lambda.csv",index=False); drift.to_csv(out/"client_drift.csv",index=False)
    if not cmpdf.empty:
        print("\nMANDATORY LAMBDA ABLATION")
        print(cmpdf.groupby("lambda_sym")[["auroc","brier","calibration_slope","mean_client_drift"]].mean().to_string())
        print("\nFACE-VALIDITY F1/F2/F3 (Step R3 semantics)")
        fv=cmpdf.groupby("lambda_sym")[["F1","F2","F3"]].mean()>0.5
        print(fv.replace({True:"PASS",False:"FAIL"}).to_string())
        # aggregate face-validity from validation pair deltas: F1=C1, F2=C2, F3=C3 marker + resistance.
        print("\nVALIDATION CONSTRAINT VIOLATIONS")
        vv=vdf[vdf.split=="validation"].groupby(["lambda_sym","constraint"]).violation_rate.mean().unstack(fill_value=np.nan)
        print(vv.to_string())
        # honest calibration warning vs lambda=0
        base=cmpdf[cmpdf.lambda_sym==0].brier.mean() if (cmpdf.lambda_sym==0).any() else np.nan
        for lam in sorted(cmpdf.lambda_sym.unique()):
            b=cmpdf[cmpdf.lambda_sym==lam].brier.mean()
            if lam!=0 and np.isfinite(base) and np.isfinite(b) and b>base*1.10: print(f"CALIBRATION WARNING: lambda={lam:g} Brier worsened by >10% vs lambda=0 ({base:.4f} -> {b:.4f})")
    print(f"WROTE {out/'constrained_efficacy_predictions.csv'} rows={len(preddf)}")
    print(f"WROTE {out/'lambda_sweep.csv'} rows={len(cmpdf)}")
    print(f"WROTE {out/'violation_rates.csv'} rows={len(vdf)}")
    print(f"WROTE {out/'calibration_by_lambda.csv'} rows={len(caldf)}")
    print(f"WROTE {out/'client_drift.csv'} rows={len(drift)}")

if __name__=="__main__": main()
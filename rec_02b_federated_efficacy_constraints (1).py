#!/usr/bin/env python3
"""
R2b: Federated efficacy with differentiable symbolic constraints.

Clinical knowledge enters ONLY as differentiable output constraints on paired
counterfactual feature rows. No DDI or interaction features are added.

For each local client step the objective is:
    BCE + lambda * mean_j max(0, margin - (p_good - p_bad))^2

Required orderings:
  F1 EGFR-positive > EGFR-negative for an EGFR-TKI candidate.
  F2 TKI-naive > prior EGFR-TKI progression for an EGFR-TKI candidate.
  F3 ALK-positive > ALK-negative for an ALK-inhibitor candidate.
  F4 ALK-inhibitor naive > prior ALK-inhibitor progression.

The constraints are global and identical at every hospital. Only local training
rows are used to form counterfactual pairs, and only model parameters are shared.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, brier_score_loss

# Reuse the leakage-safe preprocessing/fold utilities from R2.
import rec_02_federated_efficacy as r2


def semantic_pairs(batch: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame, str]]:
    if batch.empty:
        return []
    out = []
    cls = batch["candidate_regimen_class"].map(r2.norm).str.lower()
    egfr_tki = cls.str.contains("egfr", na=False)
    alk_inh = cls.str.contains("alk", na=False)
    egfr_pos = batch["egfr_status"].map(r2.norm).str.lower().eq("positive")
    egfr_prog = pd.to_numeric(batch["prior_egfr_tki_progressed"], errors="coerce").fillna(0).eq(1)
    alk_pos = batch["alk_status"].map(r2.norm).str.lower().eq("positive")
    alk_prog = pd.to_numeric(batch["prior_alk_inhibitor_progressed"], errors="coerce").fillna(0).eq(1)

    d = batch[egfr_tki & egfr_pos].copy()
    if len(d):
        cf = d.copy(); cf["egfr_status"] = "negative"
        out.append((d, cf, "F1_EGFR_positive_gt_negative"))
    d = batch[egfr_tki & egfr_pos].copy()
    if len(d):
        good = d.copy(); good["prior_egfr_tki_progressed"] = 0
        bad = d.copy(); bad["prior_egfr_tki_progressed"] = 1
        out.append((good, bad, "F2_EGFR_naive_gt_progressed"))
    d = batch[alk_inh & alk_pos].copy()
    if len(d):
        cf = d.copy(); cf["alk_status"] = "negative"
        out.append((d, cf, "F3_ALK_positive_gt_negative"))
    d = batch[alk_inh & alk_pos].copy()
    if len(d):
        good = d.copy(); good["prior_alk_inhibitor_progressed"] = 0
        bad = d.copy(); bad["prior_alk_inhibitor_progressed"] = 1
        out.append((good, bad, "F4_ALK_naive_gt_progressed"))
    return out


def constraint_loss(model: nn.Module, pp: r2.Preprocessor, pairs, margin: float = 0.05):
    if not pairs:
        return None, {}
    vals, counts = [], {}
    for good, bad, name in pairs:
        Xg = torch.from_numpy(pp.transform(good)).float()
        Xb = torch.from_numpy(pp.transform(bad)).float()
        pg = torch.sigmoid(model(Xg))
        pb = torch.sigmoid(model(Xb))
        h = torch.relu(torch.tensor(margin, dtype=pg.dtype) - (pg - pb))
        val = (h * h).mean()
        vals.append(val); counts[name] = int(len(good))
    return torch.stack(vals).mean(), counts


def train_local_constrained(global_state, pp, local_df, seed, lam, margin, epochs=2, lr=2e-3, batch=128):
    model = r2.MLP(pp.transform(local_df).shape[1], seed)
    model.load_state_dict(global_state)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    idx = np.arange(len(local_df))
    trace = {"constraint_loss": 0.0, "steps": 0, "F1": 0, "F2": 0, "F3": 0, "F4": 0}
    for _ in range(epochs):
        rng.shuffle(idx)
        for start in range(0, len(idx), batch):
            bi = idx[start:start + batch]
            xb = torch.from_numpy(pp.transform(local_df.iloc[bi])).float()
            yb = torch.from_numpy(local_df.iloc[bi]["label_objective_response"].astype(int).to_numpy()).float()
            opt.zero_grad()
            base = bce(model(xb), yb)
            cval, counts = constraint_loss(model, pp, semantic_pairs(local_df.iloc[bi]), margin)
            if cval is None:
                cval = torch.tensor(0.0)
            loss = base + lam * cval
            loss.backward(); opt.step()
            trace["constraint_loss"] += float(cval.detach()); trace["steps"] += 1
            for k, n in counts.items(): trace[k[:2]] += n
    trace["constraint_loss"] /= max(trace["steps"], 1)
    return r2.tensor_state(model), len(local_df), trace


def pred(state, X):
    model = r2.MLP(X.shape[1], 0); model.load_state_dict(state); model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(X))).numpy()


def audit_faces(state, pp, df):
    model = r2.MLP(pp.transform(df.iloc[:1]).shape[1], 0); model.load_state_dict(state); model.eval()
    rows=[]
    cls=df["candidate_regimen_class"].map(r2.norm).str.lower()
    def paired(name, mask, field, good_val, bad_val):
        d=df[mask].copy()
        if not len(d):
            return {"check":name,"n":0,"delta":np.nan,"pass":False}
        g=d.copy(); b=d.copy(); g[field]=good_val; b[field]=bad_val
        with torch.no_grad():
            pg=torch.sigmoid(model(torch.from_numpy(pp.transform(g)))).numpy()
            pb=torch.sigmoid(model(torch.from_numpy(pp.transform(b)))).numpy()
        delta=float(pg.mean()-pb.mean())
        return {"check":name,"n":len(d),"mean_good":float(pg.mean()),"mean_bad":float(pb.mean()),"delta":delta,"pass":bool(delta>0)}
    rows.append(paired("F1", df["egfr_status"].map(r2.norm).str.lower().eq("positive") & cls.str.contains("egfr",na=False), "egfr_status", "positive", "negative"))
    rows.append(paired("F2", df["egfr_status"].map(r2.norm).str.lower().eq("positive") & cls.str.contains("egfr",na=False), "prior_egfr_tki_progressed", 0, 1))
    rows.append(paired("F3", df["alk_status"].map(r2.norm).str.lower().eq("positive") & cls.str.contains("alk",na=False), "alk_status", "positive", "negative"))
    rows.append(paired("F4", df["alk_status"].map(r2.norm).str.lower().eq("positive") & cls.str.contains("alk",na=False), "prior_alk_inhibitor_progressed", 0, 1))
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser()
    root=Path(__file__).resolve().parent
    ap.add_argument("--data",default=str(root/"decision_points_nsclc.csv"))
    ap.add_argument("--candidates",default=str(root/"candidates.csv"))
    ap.add_argument("--client-map",default=str(root/"patient_client_map.csv"))
    ap.add_argument("--outdir",default=str(root/"rec02b_out"))
    ap.add_argument("--K",type=int,default=5)
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--fold",type=int,default=0)
    ap.add_argument("--local-epochs",type=int,default=2)
    ap.add_argument("--fed-rounds",type=int,default=3)
    ap.add_argument("--constraint-lambda",type=float,default=0.5)
    ap.add_argument("--margin",type=float,default=0.05)
    args=ap.parse_args(); out=Path(args.outdir); out.mkdir(parents=True,exist_ok=True)
    data=r2.ensure_comorbidity(pd.read_csv(args.data)).reset_index(drop=True)
    data["label_objective_response"]=pd.to_numeric(data["label_objective_response"],errors="coerce")
    data["fold"]=r2.fixed_outer_folds(data,17)
    cmap=r2.build_client_map(Path(args.client_map),args.K); data["client"]=data.patient_id.astype(str).map(cmap)
    train=data[(data.fold!=args.fold)&data.label_objective_response.isin([0,1])].copy()
    test=data[(data.fold==args.fold)&data.label_objective_response.isin([0,1])].copy()
    tr_idx,cal_idx=r2.inner_split(train,args.seed+991)
    inner=train.iloc[tr_idx].copy(); cal=train.iloc[cal_idx].copy()
    pp=r2.make_preprocessor(inner)
    X=pp.transform(inner); y=inner.label_objective_response.astype(int).to_numpy()
    init=r2.tensor_state(r2.MLP(X.shape[1],args.seed)); state=init
    traces=[]; all_client_trace=[]
    for fr in range(args.fed_rounds):
        states=[]
        for client,g in inner.dropna(subset=["client"]).groupby("client"):
            st,n,t=train_local_constrained(state,pp,g,args.seed+100*fr+abs(hash(str(client)))%10000,args.constraint_lambda,args.margin,args.local_epochs)
            states.append((st,n)); t.update({"round":fr,"client":client}); all_client_trace.append(t)
        state=r2.weighted_average(states)
        traces.append({"round":fr,"constraint_loss":float(np.mean([x[2]["constraint_loss"] for x in []])) if False else float(np.mean([t["constraint_loss"] for t in all_client_trace if t["round"]==fr]))})
    # Held-out observed efficacy evaluation.
    Xte=pp.transform(test); p=pred(state,Xte); yte=test.label_objective_response.astype(int).to_numpy()
    auc=roc_auc_score(yte,p) if len(np.unique(yte))==2 else np.nan; brier=brier_score_loss(yte,p)
    face=audit_faces(state,pp,test)
    print("R2b FEDERATED EFFICACY WITH CONSTRAINTS")
    print(f"K={args.K} seed={args.seed} fold={args.fold} lambda={args.constraint_lambda} margin={args.margin}")
    print(f"heldout AUROC={auc:.4f} Brier={brier:.4f}")
    for _,r in face.iterrows(): print(f"{r['check']}: {'PASS' if bool(r['pass']) else 'FAIL'} delta={r.get('delta',np.nan):.4f} n={int(r['n'])}")
    pred_rows=[]
    cand=pd.read_csv(args.candidates); cand=cand[cand.eligible.astype(int)==1].copy().rename(columns={"candidate_regimen":"candidate_exact_regimen"})
    cand=r2.prepare_candidates_from_decision_rows(cand,data); cand["fold"]=cand.decision_point.map(dict(enumerate(data.fold.tolist()))).astype(int)
    ctest=r2.ensure_comorbidity(cand[cand.fold==args.fold].copy()); Xc=pp.transform(ctest); pc=pred(state,Xc)
    for i,row in ctest.reset_index(drop=True).iterrows(): pred_rows.append({"decision_point":int(row.decision_point),"candidate":row.candidate_exact_regimen,"prob":float(pc[i]),"fold":args.fold,"seed":args.seed,"K":args.K})
    pd.DataFrame(pred_rows).to_csv(out/"efficacy_predictions_constraints.csv",index=False)
    face.to_csv(out/"face_validity_constraints.csv",index=False)
    pd.DataFrame(all_client_trace).to_csv(out/"constraint_trace.csv",index=False)
    pd.DataFrame([{"fold":args.fold,"seed":args.seed,"K":args.K,"lambda":args.constraint_lambda,"auroc":auc,"brier":brier}]).to_csv(out/"federated_vs_central_constraints.csv",index=False)
    print(f"WROTE {out}")

if __name__=="__main__": main()

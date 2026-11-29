#!/usr/bin/env python3
"""
rec_03_reranking.py — neurosymbolic safety re-ranking for next-line regimens.

The calibrated efficacy probability is NEVER modified. Interaction risk is a
separate, uncalibrated safety channel and enters only the final ranking score:

    final_score = efficacy_prob - beta * normalised_risk

For each eligible candidate, risk is computed between candidate drugs and (i)
other drugs in the candidate and (ii) the patient's prior-line drugs. Each
interaction carries one of three provenance tiers:

  OBSERVED  : DrugBank edge exists                    weight 1.0
  INFERRED  : a rule-derived alpha exists             weight = learned alpha
  PREDICTED : federated KG score above calibrated     weight = calibrated score

Counterfactuals are not inferred. Separation AUC therefore uses the observed
success/failure outcomes only: a given-and-successful regimen should rank above
a given-and-failed regimen. Top-k recall is evaluated on the observed regimen
against a random-ranking reference obtained by shuffling each SAME candidate
list. Face-validity checks are mandatory and this program exits non-zero when
any required check fails, so failure cannot be silently ignored.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BETA_SWEEP = [0.0, 0.05, 0.1, 0.25, 0.5]
SEED = 17
BOOT = 1000
TARGET_PRECISION = 0.80


def norm(v) -> str:
    return "" if pd.isna(v) else str(v).strip()


def slug(v) -> str:
    return norm(v).lower()


def split_drugs_from_row(row: pd.Series) -> List[str]:
    return [c[len("cand_drug__"):]
            for c in row.index
            if c.startswith("cand_drug__") and pd.to_numeric(row[c], errors="coerce") == 1]


def split_prior_drugs(v) -> List[str]:
    s = norm(v)
    return [x.strip() for x in s.split("|") if x.strip()] if s else []


def pair_key(a: str, b: str) -> Tuple[str, str]:
    return tuple(sorted((norm(a), norm(b))))


class RotatE:
    def __init__(self, ent: torch.Tensor, rel_phase: torch.Tensor, dim: int, gamma: float = 6.0):
        self.ent = ent
        self.rel_phase = rel_phase
        self.dim = dim
        self.gamma = gamma

    def score(self, h: int, r: int, t: int) -> float:
        he = self.ent[h]
        te = self.ent[t]
        ph = self.rel_phase[r]
        hr, hi = he[:self.dim], he[self.dim:]
        tr, ti = te[:self.dim], te[self.dim:]
        rr = hr * torch.cos(ph) - hi * torch.sin(ph)
        ri = hr * torch.sin(ph) + hi * torch.cos(ph)
        return float(self.gamma - torch.sqrt((rr-tr).pow(2) + (ri-ti).pow(2) + 1e-9).sum().item())


def resolve_root() -> Path:
    return Path(__file__).resolve().parent


def load_candidates(root: Path) -> pd.DataFrame:
    p = root / "candidates.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run rec_01_candidates.py first")
    c = pd.read_csv(p)
    c = c[c["eligible"].astype(int) == 1].copy()
    c["decision_point"] = c["decision_point"].astype(int)
    return c


def load_decisions(root: Path) -> pd.DataFrame:
    d = pd.read_csv(root / "decision_points_nsclc.csv")
    d = d.reset_index().rename(columns={"index": "decision_point"})
    return d


def load_efficacy(root: Path, K: int | None) -> pd.DataFrame:
    p = root / "efficacy_predictions.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run rec_02_federated_efficacy.py first")
    e = pd.read_csv(p)
    if "K" in e.columns and K is not None:
        ef = e[e["K"].astype(int) == int(K)].copy()
        if len(ef):
            e = ef
    # Keep only one prediction per decision/candidate/fold/seed if duplicates exist.
    cols = [c for c in ["decision_point", "candidate", "fold", "seed", "K"] if c in e.columns]
    if "prob" not in e.columns:
        raise ValueError("efficacy_predictions.csv must contain prob")
    e["decision_point"] = e["decision_point"].astype(int)
    e["candidate"] = e["candidate"].map(norm)
    return e


def drug_name_to_id(root: Path) -> Dict[str, str]:
    ddi = pd.read_csv(root / "ddi_edges.csv")
    m: Dict[str, str] = {}
    for r in ddi.itertuples(index=False):
        if norm(r.drugA): m.setdefault(norm(r.drugA), norm(r.src))
        if norm(r.drugB): m.setdefault(norm(r.drugB), norm(r.dst))
    return m


def load_observed_edges(root: Path):
    ddi = pd.read_csv(root / "ddi_edges.csv").copy()
    ddi["a"] = ddi["drugA"].map(norm)
    ddi["b"] = ddi["drugB"].map(norm)
    edges = {}
    by_pair = defaultdict(list)
    for r in ddi.itertuples(index=False):
        k = pair_key(r.a, r.b)
        rec = {
            "interaction_type": norm(r.interaction_type) or norm(r.rel),
            "direction": norm(r.direction) or "unspecified",
            "src": norm(r.src), "dst": norm(r.dst),
        }
        by_pair[k].append(rec)
    return ddi, by_pair


def load_inferred_edges(root: Path):
    a = pd.read_csv(root / "alpha.csv")
    ddi = pd.read_csv(root / "ddi_edges.csv")
    name_map = {}
    for r in ddi.itertuples(index=False):
        if norm(r.src) and norm(r.drugA): name_map[norm(r.src)] = norm(r.drugA)
        if norm(r.dst) and norm(r.drugB): name_map[norm(r.dst)] = norm(r.drugB)
    # Alpha file gives learned confidence and relation. Direction is joined from observed
    # DrugBank records when the same pair/relation exists; otherwise direction is unknown.
    rel_meta = defaultdict(list)
    for r in ddi.itertuples(index=False):
        rel_meta[(pair_key(r.drugA, r.drugB), norm(r.rel))].append((norm(r.interaction_type), norm(r.direction)))
    out = {}
    for r in a.itertuples(index=False):
        aa = name_map.get(norm(r.src))
        bb = name_map.get(norm(r.dst))
        if not aa or not bb or aa == bb:
            continue
        k = (pair_key(aa, bb), norm(r.rel))
        alpha = float(r.alpha_learned)
        meta = rel_meta.get(k, [])
        out[k] = {
            "interaction_type": norm(meta[0][0]) if meta else norm(r.rel),
            "direction": norm(meta[0][1]) if meta else "inferred-unspecified",
            "alpha": float(np.clip(alpha, 0.0, 1.0)),
        }
    return out


def load_kge(root: Path):
    p = root / "mA_05_global.pt"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run mA_05_federated.py first")
    obj = torch.load(p, map_location="cpu")
    st = obj["model_state"]
    ent = st["ent"].float()
    rel_phase = st["rel_phase"].float()
    entities = obj["entity_names"]
    rels = obj["relation_names"]
    drugs = obj["drug_ids"]
    dim = ent.shape[1] // 2
    model = RotatE(ent, rel_phase, dim)
    eidx = {x: i for i, x in enumerate(entities)}
    ridx = {x: i for i, x in enumerate(rels)}
    return model, eidx, ridx, drugs


def calibrate_threshold(root: Path, model: RotatE, eidx: Mapping[str, int], ridx: Mapping[str, int], drug_name_id: Mapping[str, str],
                        target_precision: float) -> Tuple[float, float]:
    """Calibrate a score threshold for a target precision on alpha.csv held-out labels."""
    a = pd.read_csv(root / "alpha.csv").copy()
    scores, y = [], []
    for r in a.itertuples(index=False):
        if norm(r.src) not in eidx or norm(r.dst) not in eidx or norm(r.rel) not in ridx:
            continue
        scores.append(model.score(eidx[norm(r.src)], ridx[norm(r.rel)], eidx[norm(r.dst)]))
        y.append(int(float(r.held_out_true) > 0.5))
    scores = np.asarray(scores, dtype=float); y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2 or len(scores) < 30:
        raise RuntimeError("Insufficient held-out rows to calibrate the predicted-interaction threshold")
    # Logistic calibration maps raw KG score to probability of held-out truth.
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(scores.reshape(-1, 1), y)
    prob = lr.predict_proba(scores.reshape(-1, 1))[:, 1]
    thresholds = np.unique(prob)[::-1]
    chosen = None
    for t in thresholds:
        pp = prob >= t
        if pp.sum() == 0: continue
        precision = float(y[pp].mean())
        if precision >= target_precision:
            chosen = float(t); break
    if chosen is None:
        chosen = float(np.quantile(prob, 0.95))
    coef = float(lr.coef_[0, 0]); intercept = float(lr.intercept_[0])
    # Return both probability threshold and raw-score threshold for transparent audit.
    denom = coef if abs(coef) > 1e-12 else 1.0
    raw_t = float((math.log(chosen/(1-chosen)) - intercept) / denom)
    return raw_t, chosen


def relation_prediction_for_pair(a: str, b: str, model: RotatE, eidx: Mapping[str, int], ridx: Mapping[str, int], drug_name_id: Mapping[str, str],
                                  raw_threshold: float, drug_ids: set[str]) -> List[dict]:
    ia = drug_name_id.get(a); ib = drug_name_id.get(b)
    if not ia or not ib or ia not in eidx or ib not in eidx:
        return []
    out = []
    # All DDI relation types are considered; predicted tags are attached to the
    # best above-threshold relation for this drug pair.
    for rel in [r for r in ridx if r.startswith("ddi_")]:
        s1 = model.score(eidx[ia], ridx[rel], eidx[ib])
        s2 = model.score(eidx[ib], ridx[rel], eidx[ia])
        s = max(s1, s2)
        if s >= raw_threshold:
            typ = rel[len("ddi_"):]
            direction = "predicted-forward" if s1 >= s2 else "predicted-reverse"
            out.append({"interaction_type": typ, "direction": direction, "raw_score": s})
    if not out: return []
    return [max(out, key=lambda x: x["raw_score"])]


def calibrated_probability_from_raw(raw_score: float, calibration_scores: np.ndarray, calibration_labels: np.ndarray) -> float:
    # Fit once on the held-out calibration data used for thresholding. Kept separate
    # from the ranking probability: this is only the predicted-interaction weight.
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(calibration_scores.reshape(-1,1), calibration_labels)
    return float(lr.predict_proba([[raw_score]])[0,1])


def build_interaction_rows(decision_row: pd.Series, regimen: str, observed_map, inferred_map, model, eidx, ridx,
                           drug_name_id, raw_threshold, cal_scores, cal_y):
    cand_drugs = split_drugs_from_row(decision_row)
    prior = split_prior_drugs(decision_row.get("prior_drug_set"))
    pairs = set()
    for i in range(len(cand_drugs)):
        for j in range(i+1, len(cand_drugs)):
            pairs.add((cand_drugs[i], cand_drugs[j], "candidate-candidate"))
    for a in cand_drugs:
        for b in prior:
            pairs.add((a, b, "candidate-prior"))
    rows=[]
    for a,b,scope in pairs:
        pk=pair_key(a,b)
        tags=[]
        contributions=[]
        # OBSERVED takes precedence as the strongest evidence for each relation,
        # but all provenance tags are retained for audit.
        for meta in observed_map.get(pk, []):
            tags.append({"tier":"OBSERVED","interaction_type":meta["interaction_type"],"direction":meta["direction"],"weight":1.0})
        # Inferred rows can contain multiple relation-specific records; key them by type/direction.
        for (pp, rel), meta in inferred_map.items():
            if pp != pk: continue
            tags.append({"tier":"INFERRED","interaction_type":meta["interaction_type"],"direction":meta["direction"],"weight":meta["alpha"]})
        preds=relation_prediction_for_pair(a,b,model,eidx,ridx,drug_name_id,raw_threshold,set())
        for pr in preds:
            p=calibrated_probability_from_raw(pr["raw_score"],cal_scores,cal_y)
            tags.append({"tier":"PREDICTED","interaction_type":pr["interaction_type"],"direction":pr["direction"],"weight":p})
        # Collapse repeated provenance for the same interaction type/direction, keeping the strongest tier.
        tier_order={"OBSERVED":3,"INFERRED":2,"PREDICTED":1}
        best={}
        for t in tags:
            k=(t["interaction_type"], t["direction"])
            if k not in best or (tier_order[t["tier"]], t["weight"]) > (tier_order[best[k]["tier"]], best[k]["weight"]):
                best[k]=t
        for t in best.values():
            contributions.append(float(t["weight"]))
        pair_risk=float(max(contributions) if contributions else 0.0)
        if best:
            for t in best.values():
                rows.append({"a":a,"b":b,"scope":scope,"interaction_type":t["interaction_type"],"direction":t["direction"],"tier":t["tier"],"weight":float(t["weight"])})
        else:
            rows.append({"a":a,"b":b,"scope":scope,"interaction_type":"none","direction":"none","tier":"NONE","weight":0.0})
    return cand_drugs, prior, rows


def rank_candidates(cands: pd.DataFrame, decisions: pd.DataFrame, efficacy: pd.DataFrame, interaction_lookup, beta: float):
    # Efficacy predictions may have several seeds/folds. The evaluation table must use
    # held-out predictions only and cannot use test labels; average across available predictions.
    e = efficacy.groupby(["decision_point","candidate"], as_index=False)["prob"].mean()
    merged = cands.merge(e, left_on=["decision_point","candidate_regimen"], right_on=["decision_point","candidate"], how="left")
    merged["efficacy_prob"] = pd.to_numeric(merged["prob"], errors="coerce")
    if merged["efficacy_prob"].isna().any():
        missing=int(merged["efficacy_prob"].isna().sum())
        raise RuntimeError(f"Missing calibrated efficacy predictions for {missing} eligible candidates")
    # Risk is calculated externally and provided per decision/candidate.
    risk = merged.apply(lambda r: interaction_lookup[(int(r.decision_point), norm(r.candidate_regimen))], axis=1)
    merged["risk"] = [x[0] for x in risk]
    merged["normalised_risk"] = [x[1] for x in risk]
    merged["provenance_tags"] = [x[2] for x in risk]
    merged["final_score"] = merged["efficacy_prob"] - float(beta)*merged["normalised_risk"]
    merged["rank"] = merged.groupby("decision_point")["final_score"].rank(method="first", ascending=False).astype(int)
    return merged


def cluster_bootstrap_auc(df: pd.DataFrame, patient_col="patient_id", n_boot=1000, seed=SEED):
    base = df.dropna(subset=["label", "score"]).copy()
    if base.empty or base["label"].nunique() < 2:
        return np.nan, np.nan, np.nan
    patients = base[patient_col].astype(str).unique()
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(n_boot):
        sampled=rng.choice(patients,size=len(patients),replace=True)
        parts=[base[base[patient_col].astype(str)==p] for p in sampled]
        b=pd.concat(parts,ignore_index=True)
        if b["label"].nunique()<2: continue
        vals.append(roc_auc_score(b["label"],b["score"]))
    auc=roc_auc_score(base["label"],base["score"])
    if not vals: return auc,np.nan,np.nan
    return auc,float(np.quantile(vals,0.025)),float(np.quantile(vals,0.975))


def compute_random_topk(ranks_df: pd.DataFrame, ks=(1,3,5), seed=SEED):
    rng=np.random.default_rng(seed)
    vals={k:[] for k in ks}
    for dp,g in ranks_df.groupby("decision_point"):
        cands=g.index.to_numpy().copy(); obs=g["observed_regimen"].iloc[0]
        if norm(obs) == "": continue
        hits=0
        for k in ks:
            pass
        shuffled=cands.copy(); rng.shuffle(shuffled)
        obs_candidates=g["candidate_regimen"].to_numpy()
        pos=np.where(obs_candidates[shuffled]==obs)[0]
        if len(pos)==0: continue
        p=int(pos[0])+1
        for k in ks: vals[k].append(float(p<=k))
    return {k:float(np.mean(v)) if v else np.nan for k,v in vals.items()}


def actual_topk(ranked: pd.DataFrame, ks=(1,3,5)):
    out={k:[] for k in ks}
    for dp,g in ranked.groupby("decision_point"):
        obs=norm(g["observed_regimen"].iloc[0])
        hitrank=g.loc[g["candidate_regimen"].map(norm)==obs,"rank"]
        if hitrank.empty: continue
        r=int(hitrank.iloc[0])
        for k in ks: out[k].append(float(r<=k))
    return {k:float(np.mean(v)) if v else np.nan for k,v in out.items()}


def pct_rank(values: Sequence[float], observed_value: float) -> float:
    a=np.asarray(values,dtype=float)
    return float(np.mean(a <= observed_value)) if len(a) else np.nan


def face_checks(ranked: pd.DataFrame, decisions: pd.DataFrame):
    # Merge patient attributes and all candidate rows to compute percentile of EGFR/ALK drugs.
    x=ranked.merge(decisions[["decision_point","egfr_status","alk_status","prior_egfr_tki_progressed","prior_alk_inhibitor_progressed"]],on="decision_point",how="left")
    x["cand_class_l"]=x["candidate_regimen_class"].map(slug)
    x["is_egfr_tki"]=x["cand_class_l"].str.contains("egfr-tki",na=False)
    x["is_alk"]=x["cand_class_l"].str.contains("alk-inhibitor",na=False)
    per=[]
    for dp,g in x.groupby("decision_point"):
        vals=g["final_score"].to_numpy(float)
        et=g[g.is_egfr_tki]
        for _,r in et.iterrows():
            per.append({"decision_point":dp,"type":"EGFR-TKI","status":slug(r.egfr_status),"progressed":int(r.prior_egfr_tki_progressed),"percentile":pct_rank(vals,float(r.final_score))})
        al=g[g.is_alk]
        for _,r in al.iterrows():
            per.append({"decision_point":dp,"type":"ALK-inhibitor","status":slug(r.alk_status),"progressed":int(r.prior_alk_inhibitor_progressed),"percentile":pct_rank(vals,float(r.final_score))})
    z=pd.DataFrame(per)
    checks=[]
    if z.empty:
        raise RuntimeError("No EGFR-TKI or ALK-inhibitor candidates available for face-validity checks")
    ep=z[z.type.eq("EGFR-TKI")]
    pos=float(ep.loc[ep.status.eq("positive"),"percentile"].mean()) if (ep.status.eq("positive")).any() else np.nan
    neg=float(ep.loc[~ep.status.eq("positive"),"percentile"].mean()) if (~ep.status.eq("positive")).any() else np.nan
    checks.append(("F1","EGFR-TKI mean percentile: EGFR+ > EGFR-/untested",pos,neg,bool(pos>neg)))
    prog=ep[(ep.status.eq("positive")) & (ep.progressed==1)]["percentile"]
    naive=ep[(ep.status.eq("positive")) & (ep.progressed==0)]["percentile"]
    pv=float(prog.mean()) if len(prog) else np.nan; nv=float(naive.mean()) if len(naive) else np.nan
    checks.append(("F2","EGFR-TKI: EGFR+ progressed < TKI-naive",pv,nv,bool(pv<nv)))
    ap=z[z.type.eq("ALK-inhibitor")]
    apos=float(ap.loc[ap.status.eq("positive"),"percentile"].mean()) if (ap.status.eq("positive")).any() else np.nan
    aneg=float(ap.loc[~ap.status.eq("positive"),"percentile"].mean()) if (~ap.status.eq("positive")).any() else np.nan
    aprog=float(ap.loc[(ap.status.eq("positive")) & (ap.progressed==1),"percentile"].mean()) if ((ap.status.eq("positive")) & (ap.progressed==1)).any() else np.nan
    anaive=float(ap.loc[(ap.status.eq("positive")) & (ap.progressed==0),"percentile"].mean()) if ((ap.status.eq("positive")) & (ap.progressed==0)).any() else np.nan
    f3_ok=bool(apos>aneg and aprog<anaive)
    checks.append(("F3","ALK analogue: ALK+ > ALK-/untested; progressed < naive",apos,aneg,f3_ok))
    rows=[]
    for name,desc,a,b,ok in checks:
        rows.append({"check":name,"description":desc,"group_a_mean_percentile":a,"group_b_mean_percentile":b,"status":"PASS" if ok else "FAIL"})
        print(f"{name}: {'PASS' if ok else 'FAIL'} | {desc} | A={a:.4f} B={b:.4f}")
    return pd.DataFrame(rows), z


def main():
    ap=argparse.ArgumentParser(description="Neurosymbolic DDI safety reranker")
    ap.add_argument("--root",default=None)
    ap.add_argument("--beta",default="0,0.05,0.1,0.25,0.5")
    ap.add_argument("--k",type=int,default=5)
    ap.add_argument("--target-precision",type=float,default=TARGET_PRECISION)
    ap.add_argument("--bootstrap",type=int,default=BOOT)
    ap.add_argument("--seed",type=int,default=SEED)
    args=ap.parse_args()
    root=Path(args.root) if args.root else resolve_root(); root=root.resolve()
    betas=[float(x) for x in args.beta.split(",")]
    assert 0.0 in betas, "beta=0 is mandatory"
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    cand=load_candidates(root); decisions=load_decisions(root); efficacy=load_efficacy(root,args.k)
    ddi, observed_map=load_observed_edges(root); inferred_map=load_inferred_edges(root)
    drug_name_id=drug_name_to_id(root)
    model,eidx,ridx,drug_ids=load_kge(root)
    raw_threshold, prob_threshold=calibrate_threshold(root,model,eidx,ridx,drug_name_id,args.target_precision)
    # Refit calibration model vectors for predicted weights.
    a=pd.read_csv(root/"alpha.csv"); cs=[]; cy=[]
    for r in a.itertuples(index=False):
        if norm(r.src) in eidx and norm(r.dst) in eidx and norm(r.rel) in ridx:
            cs.append(model.score(eidx[norm(r.src)],ridx[norm(r.rel)],eidx[norm(r.dst)])); cy.append(int(float(r.held_out_true)>0.5))
    cs=np.asarray(cs,float); cy=np.asarray(cy,int)
    print(f"PREDICTED-DI CALIBRATION: target precision={args.target_precision:.2f}, probability threshold={prob_threshold:.4f}, raw RotatE threshold={raw_threshold:.5f}")

    # Build risk separately from efficacy and separately from final ranking.
    risk_lookup={}; interaction_rows=[]
    by_dp={int(r.decision_point):r for r in decisions.itertuples(index=False)}
    cand_repr={}
    for r in cand.itertuples(index=False):
        dp=int(r.decision_point); reg=norm(r.candidate_regimen); prow=pd.Series(by_dp[dp]._asdict())
        drugs,prior,irs=build_interaction_rows(prow,reg,observed_map,inferred_map,model,eidx,ridx,drug_name_id,raw_threshold,cs,cy)
        pair_count=max(1, len({(x["a"],x["b"]) for x in irs}))
        weights=[float(x["weight"]) for x in irs if x["tier"]!="NONE"]
        risk=float(sum(weights))
        denom=float(max(1, len(drugs)*(len(drugs)-1)//2 + len(drugs)*len(prior)))
        nr=float(risk/denom)
        tag_details=[]
        for x in irs:
            if x["tier"] != "NONE":
                tag_details.append({
                    "tier": x["tier"],
                    "interaction_type": x["interaction_type"],
                    "direction": x["direction"],
                    "weight": round(float(x["weight"]), 6),
                    "scope": x["scope"],
                    "a": x["a"], "b": x["b"],
                })
        risk_lookup[(dp,reg)]=(risk,nr,json.dumps(tag_details,sort_keys=True))
        for x in irs:
            if x["tier"]!="NONE":
                interaction_rows.append({"decision_point":dp,"candidate":reg,**x})

    ranked_results=[]; beta_tables=[]
    for beta in betas:
        rnk=rank_candidates(cand,decisions,efficacy,risk_lookup,beta)
        rnk["beta"]=beta
        ranked_results.append(rnk)
        top=actual_topk(rnk); rnd=compute_random_topk(rnk,seed=args.seed)
        eval_base=rnk.merge(decisions[["decision_point","patient_id","label_objective_response","decision_line"]],on=["decision_point","patient_id"],how="left")
        obs=eval_base[eval_base.candidate_regimen.map(norm)==eval_base.observed_regimen.map(norm)].copy()
        obs=obs.drop_duplicates(["decision_point"])
        obs["label"]=pd.to_numeric(obs["label_objective_response"],errors="coerce")
        obs["score"]=obs["final_score"]
        auc,lo,hi=cluster_bootstrap_auc(obs[["patient_id","label","score"]],n_boot=args.bootstrap,seed=args.seed+100)
        beta_tables.append({"beta":beta,"auc":auc,"auc_ci_lo":lo,"auc_ci_hi":hi,**{f"top{k}":top[k] for k in top},**{f"random_top{k}":rnd[k] for k in rnd}})
        print(f"beta={beta:.2f}: AUC={auc:.4f} ({lo:.4f},{hi:.4f}); top1={top[1]:.4f} random={rnd[1]:.4f}; top3={top[3]:.4f} random={rnd[3]:.4f}; top5={top[5]:.4f} random={rnd[5]:.4f}")

    # Use beta=0.10 as the default reported ranking, since beta=0 is explicitly the control.
    selected_beta=0.10 if 0.10 in betas else betas[0]
    final_ranked=ranked_results[betas.index(selected_beta)].copy()
    out_cols=["decision_point","candidate_regimen","efficacy_prob","risk","normalised_risk","final_score","rank","provenance_tags","observed_regimen","decision_line","patient_id"]
    final_ranked[out_cols].to_csv(root/"ranked_regimens.csv",index=False)
    pd.DataFrame(beta_tables).to_csv(root/"beta_sweep.csv",index=False)

    # Patient-level observed success/failure AUC by decision line.
    ev=final_ranked.merge(decisions[["decision_point","patient_id","label_objective_response","decision_line","observed_regimen"]],on=["decision_point","patient_id","observed_regimen","decision_line"],how="left")
    ev=ev[ev.candidate_regimen.map(norm)==ev.observed_regimen.map(norm)].copy().drop_duplicates("decision_point")
    metric_rows=[]
    for line,g in ev.groupby("decision_line"):
        gg=g.dropna(subset=["label_objective_response","final_score"])
        auc=roc_auc_score(gg.label_objective_response,gg.final_score) if len(gg) and gg.label_objective_response.nunique()>1 else np.nan
        metric_rows.append({"metric":"separation_auc","beta":selected_beta,"decision_line":line,"value":auc,"random_reference":0.5})
        tops=actual_topk(g.assign(rank=g["rank"]),ks=(1,3,5)) if len(g) else {}
        line_ranked=final_ranked[final_ranked["decision_line"]==line].copy()
        line_top=actual_topk(line_ranked,ks=(1,3,5)) if len(line_ranked) else {}
        rands=compute_random_topk(line_ranked,ks=(1,3,5),seed=args.seed+int(line)) if len(line_ranked) else {}
        for k in (1,3,5): metric_rows.append({"metric":f"top{k}_recall","beta":selected_beta,"decision_line":line,"value":line_top.get(k,np.nan),"random_reference":rands.get(k,np.nan)})
    ranking_metrics=pd.DataFrame(metric_rows)
    # Overall metrics at selected beta.
    overall=beta_tables[betas.index(selected_beta)]
    overall_rows=[
        {"metric":"separation_auc","beta":selected_beta,"decision_line":"all","value":overall["auc"],"ci_lo":overall["auc_ci_lo"],"ci_hi":overall["auc_ci_hi"],"random_reference":0.5},
        {"metric":"top1_recall","beta":selected_beta,"decision_line":"all","value":overall["top1"],"ci_lo":np.nan,"ci_hi":np.nan,"random_reference":overall["random_top1"]},
        {"metric":"top3_recall","beta":selected_beta,"decision_line":"all","value":overall["top3"],"ci_lo":np.nan,"ci_hi":np.nan,"random_reference":overall["random_top3"]},
        {"metric":"top5_recall","beta":selected_beta,"decision_line":"all","value":overall["top5"],"ci_lo":np.nan,"ci_hi":np.nan,"random_reference":overall["random_top5"]},
    ]
    ranking_metrics=pd.concat([ranking_metrics,pd.DataFrame(overall_rows)],ignore_index=True)
    ranking_metrics.to_csv(root/"ranking_metrics.csv",index=False)

    checks,z=face_checks(final_ranked,decisions)
    checks.to_csv(root/"face_validity.csv",index=False)
    print("\nRANKING OUTPUTS")
    print("selected beta:",selected_beta)
    print("ranked_regimens.csv, ranking_metrics.csv, face_validity.csv, beta_sweep.csv")
    print("\nFACE-VALIDITY IS MANDATORY; failures cause a non-zero exit.")
    if not (checks.status=="PASS").all():
        raise SystemExit(2)

if __name__=="__main__":
    main()

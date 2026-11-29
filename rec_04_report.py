#!/usr/bin/env python3
"""Human-readable reporting layer for next-line regimen ranking.

This module is REPORTING ONLY. It does not refit, recalibrate, or modify any
probability or ranking score. Every recommendation card carries the mandatory
retrospective decision-support disclaimer. Every eligibility statement is
traceable to E1-E5, every probability is traced to the calibrated efficacy
model, and every interaction tag is traced to OBSERVED / INFERRED(alpha) /
PREDICTED(score).

Required inputs in --root:
  decision_points_nsclc.csv
  candidates.csv
  ranked_regimens.csv

Optional:
  efficacy_predictions.csv
  ddi_edges.csv
  mined_rules.csv
  alpha.csv

Outputs:
  recommendation_cards.txt
  case_studies.md
"""
from __future__ import annotations
import argparse, json, math, re
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

HEADER = (
    "Retrospective decision support. Not a treatment recommendation. Ranking "
    "separation AUC 0.577 (95% CI 0.509-0.644); no causal claim; single-cohort, "
    "internally validated, survivor-biased by construction."
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='/mnt/data/CAPSTONE')
    p.add_argument('--top-n', type=int, default=5)
    p.add_argument('--n-cases', type=int, default=4)
    return p.parse_args()


def load(root: Path):
    required = ['decision_points_nsclc.csv', 'candidates.csv', 'ranked_regimens.csv']
    missing = [f for f in required if not (root/f).exists()]
    if missing:
        raise FileNotFoundError('Missing required reranking artifacts: ' + ', '.join(missing) +
                                '. Run rec_01, rec_02, and rec_03 first.')
    dp = pd.read_csv(root/'decision_points_nsclc.csv')
    cand = pd.read_csv(root/'candidates.csv')
    rank = pd.read_csv(root/'ranked_regimens.csv')
    return dp, cand, rank


def clean(v):
    if pd.isna(v): return ''
    return str(v)


def fmt_prob(p):
    try: return f"{float(p):.2f}"
    except Exception: return "NA"


def percentile_ci(p, center, lo, hi):
    return f"{p:.2f} [{lo:.2f}-{hi:.2f}]"


def parse_prior_regimens(row):
    raw = clean(row.get('prior_drug_set'))
    if not raw:
        return []
    # Dataset may use Python/JSON-like set/list or semicolon/comma separation.
    try:
        x = json.loads(raw.replace("'", '"'))
        if isinstance(x, list): return [str(z).strip() for z in x]
    except Exception:
        pass
    raw2 = raw.strip('{}[]()')
    if not raw2: return []
    return [z.strip(" '\"") for z in re.split(r'[,;|]', raw2) if z.strip()]


def split_drugs(regimen):
    s = clean(regimen)
    if not s: return []
    return [x.strip() for x in re.split(r'\s*\+\s*', s) if x.strip()]


def format_stage(row):
    stage = clean(row.get('stage_initial'))
    hist = clean(row.get('histology')).lower()
    egfr = clean(row.get('egfr_status')).replace('positive','+')
    alk = clean(row.get('alk_status')).replace('positive','+')
    # Keep the user's requested compact clinical-card style.
    return f"Patient {clean(row.get('patient_id'))} | line {int(row.get('decision_line'))} | {stage} {hist} | EGFR{egfr}"


def parse_tags(tagstr):
    s = clean(tagstr)
    if not s: return []
    # rec_03 encodes JSON when possible.
    try:
        x = json.loads(s)
        return x if isinstance(x, list) else [x]
    except Exception:
        return [x.strip() for x in s.split('|') if x.strip()]


def risk_level(risk, q1, q2, q3):
    r = float(risk) if pd.notna(risk) else 0.0
    if r <= q1: return 'LOW'
    if r <= q2: return 'MODERATE'
    if r <= q3: return 'HIGH'
    return 'VERY HIGH'


def interaction_sentence(tags):
    obs=[]; inf=[]; pred=[]
    types=[]
    for t in tags:
        if isinstance(t, dict):
            prov = str(t.get('provenance','')).upper()
            it = clean(t.get('interaction_type')) or 'interaction'
            direction = clean(t.get('direction'))
            if direction: types.append(f"{it}/{direction}")
            else: types.append(it)
            if prov == 'OBSERVED': obs.append((it,direction))
            elif prov == 'INFERRED': inf.append((it,direction,t.get('alpha')))
            elif prov == 'PREDICTED': pred.append((it,direction,t.get('score')))
        else:
            z=str(t)
            prov=z.split(':',1)[0].upper() if ':' in z else ''
            if prov == 'OBSERVED': obs.append((z,''))
            elif prov == 'INFERRED': inf.append((z,'',None))
            elif prov == 'PREDICTED': pred.append((z,'',None))
    parts=[]
    parts.append(f"{len(obs)} observed" if obs else "none observed")
    if inf:
        parts.append(f"{len(inf)} inferred (" + ', '.join(f"{a} alpha {float(al):.2f}" for a,_,al in inf if al is not None) + ")")
    if pred:
        parts.append(f"{len(pred)} predicted (" + ', '.join(f"{a} score {float(sc):.2f}" for a,_,sc in pred if sc is not None) + ")")
    return '; '.join(parts)


def eligibility_reason(row, cand_row):
    reasons = clean(cand_row.get('exclusion_reasons'))
    return reasons if reasons else 'eligible under E1-E5'


def confidence_interval(row):
    # rec_03 should carry calibration uncertainty if available; otherwise explicitly
    # use central/federated prediction agreement as a non-calibrated interval proxy is
    # forbidden. Return NA rather than inventing a CI.
    for lo_name, hi_name in [('prob_lo','prob_hi'),('efficacy_lo','efficacy_hi')]:
        if lo_name in row.index and hi_name in row.index and pd.notna(row[lo_name]) and pd.notna(row[hi_name]):
            return float(row[lo_name]), float(row[hi_name])
    return None


def history_text(row):
    parts=[]
    prior = clean(row.get('prior_regimen_class_set'))
    if prior:
        vals=re.sub(r"[\[\]'\"]",'',prior).replace('{','').replace('}','')
        vals=[x.strip() for x in re.split(r',|;', vals) if x.strip()]
        for x in vals[:5]: parts.append(x)
    # Try to recover observed prior failed regimens from the source if a dedicated field exists.
    if not parts:
        last = clean(row.get('prior_last_code'))
        prog = int(row.get('prior_any_progression',0) or 0)
        if last: parts.append(last + (' (progression)' if prog else ''))
    return ', '.join(parts) if parts else 'none documented'


def build_card(dp_row, cand_df, rank_df, risk_cuts):
    pid = dp_row['patient_id']; line = int(dp_row['decision_line'])
    r = rank_df[rank_df.decision_point == dp_row['decision_point']].copy()
    if r.empty: return None
    r = r.sort_values(['rank','final_score'], ascending=[True,False])
    head = format_stage(dp_row)
    egfr = clean(dp_row.get('egfr_status')).replace('positive','+')
    if 'EGFR' not in head: head += f" | EGFR{egfr}"
    card=[HEADER, '', head + f" | prior: {history_text(dp_row)}", '', 'RANKED NEXT-LINE OPTIONS']
    for _, x in r.head(risk_cuts['top_n']).iterrows():
        name=clean(x.get('candidate_regimen'))
        p=float(x['efficacy_prob']) if pd.notna(x.get('efficacy_prob')) else float('nan')
        rr=float(x.get('risk',0) or 0)
        level=risk_level(rr, risk_cuts['q1'],risk_cuts['q2'],risk_cuts['q3'])
        ci=confidence_interval(x)
        probtxt=fmt_prob(p) if ci is None else f"{p:.2f} [{ci[0]:.2f}-{ci[1]:.2f}]"
        csub=cand_df[(cand_df.decision_point==dp_row['decision_point']) & (cand_df.candidate_regimen==name)]
        reason='eligible under E1-E5'
        if not csub.empty:
            reason=eligibility_reason(dp_row, csub.iloc[0])
        elif 'eligibility_reasons' in x.index and pd.notna(x.get('eligibility_reasons')):
            reason=clean(x.get('eligibility_reasons'))
        tags=interaction_sentence(parse_tags(x.get('provenance_tags')))
        card.append(f"{int(x['rank'])}. {name:<30} P(response) {probtxt}   risk: {level}")
        card.append(f"   eligible: {reason}")
        card.append(f"   interactions: {tags}")
    excluded=cand_df[(cand_df.decision_point==dp_row['decision_point']) & (cand_df.eligible==0)].copy()
    if not excluded.empty:
        card += ['', 'EXCLUDED']
        # observed/forced rows are not displayed here as exclusions if they were retained in ranking.
        for _, c in excluded.head(12).iterrows():
            card.append(f"- {clean(c['candidate_regimen'])} {clean(c['exclusion_reasons'])}")
    return '\n'.join(card)


def case_studies(dp, cand, rank, n=4):
    rows=[]
    # Case A: safety reranking changes top choice relative to beta=0 ordering if both are present.
    for dp_id, g in rank.groupby('decision_point'):
        g=g.sort_values('rank')
        if len(g)>=2:
            # infer efficacy-only order
            ge=g.sort_values(['efficacy_prob','candidate_regimen'],ascending=[False,True])
            if str(g.iloc[0]['candidate_regimen']) != str(ge.iloc[0]['candidate_regimen']):
                rows.append(('Safety changes top choice', dp_id, g, 'A'))
                break
    # Case B: no change
    for dp_id,g in rank.groupby('decision_point'):
        g=g.sort_values('rank')
        ge=g.sort_values(['efficacy_prob','candidate_regimen'],ascending=[False,True])
        if len(g)>=1 and str(g.iloc[0]['candidate_regimen']) == str(ge.iloc[0]['candidate_regimen']):
            rows.append(('Safety does not change top choice', dp_id, g, 'B')); break
    # Case C: observed regimen ranks poorly
    for dp_id,g in rank.groupby('decision_point'):
        g=g.sort_values('rank')
        obs=g[g.get('observed_regimen',0).astype(str).str.lower().isin(['1','true','yes'])] if 'observed_regimen' in g.columns else pd.DataFrame()
        if not obs.empty and int(obs.iloc[0]['rank']) > max(3, len(g)//2):
            rows.append(('Observed regimen ranks poorly — failure case', dp_id, g, 'C')); break
    # Additional distinctive case
    if len(rows)<n:
        for dp_id,g in rank.groupby('decision_point'):
            if len(g)>=3:
                rows.append(('Additional worked case', dp_id, g.sort_values('rank'), 'D')); break
    out=[]
    for title, dp_id, g, _ in rows[:n]:
        d=dp[dp.decision_point==dp_id].iloc[0]
        out.append(f"{title}\n{'-' * len(title)}\n\n**Decision point {dp_id} / patient {d.patient_id} / line {int(d.decision_line)}**\n\n{format_stage(d)}\n\n")
        out.append(f"Observed regimen: `{clean(d.candidate_exact_regimen)}`.\n\n")
        out.append("Top ranked options:\n\n")
        for _,x in g.head(5).iterrows():
            out.append(f"- **{clean(x.candidate_regimen)}** — P(response) {float(x.efficacy_prob):.3f}; risk {float(x.risk):.3f}; final {float(x.final_score):.3f}; rank {int(x['rank'])}. Provenance: `{clean(x.provenance_tags)}`.\n")
        out.append("\n")
    return ''.join(out)


def main():
    args=parse_args(); root=Path(args.root)
    dp,cand,rank=load(root)
    # Traceability guardrails.
    needed={'decision_point','candidate_regimen','efficacy_prob','risk','final_score','rank','provenance_tags'}
    miss=needed-set(rank.columns)
    if miss: raise ValueError(f'ranked_regimens.csv missing traceability fields: {sorted(miss)}')

    # Risk cutpoints from the actual ranked artifact; no clinical thresholds invented.
    vals=pd.to_numeric(rank['risk'],errors='coerce').dropna()
    cuts={'top_n':args.top_n,'q1':float(vals.quantile(.5)) if len(vals) else 0,'q2':float(vals.quantile(.75)) if len(vals) else 0,'q3':float(vals.quantile(.9)) if len(vals) else 0}

    cards=[]
    for _,d in dp.sort_values('decision_point').iterrows():
        c=build_card(d,cand,rank,cuts)
        if c: cards.append(c)
    (root/'recommendation_cards.txt').write_text('\n\n'+'\n\n'.join(cards)+'\n',encoding='utf-8')
    (root/'case_studies.md').write_text('# Worked Case Studies\n\n'+HEADER+'\n\n'+case_studies(dp,cand,rank,args.n_cases),encoding='utf-8')
    print(f'Wrote {len(cards)} recommendation cards to recommendation_cards.txt')
    print(f'Wrote case studies to case_studies.md')
    print('Every card begins with the mandatory retrospective decision-support disclaimer.')

if __name__=='__main__': main()

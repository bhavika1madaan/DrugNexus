"""
DrugNexus -- clinician-facing explanations and the explanation chatbot
=====================================================================

Turns the exact SHAP explanations (xai.py), the Stage-1 rule trace and the
Stage-3 DDI flags into:

  * clinician_rationale(rec)   a short "why this regimen" write-up per drug,
                               in plain clinical language;
  * case_brief(case)           a compact, de-identified text description of the
                               whole case (inputs, top-N, reasons, exclusions)
                               used to ground the chatbot;
  * answer_offline(q, case)    a built-in assistant that answers common
                               questions from that data (works with no API key);
  * stream_groq(q, hist, case, key)
                               a Groq-hosted LLM answering the same questions,
                               grounded ONLY in case_brief().

Every number the chatbot can cite comes from the model, the rules or the
registry; the prompt tells the LLM not to add outside clinical facts as if they
came from the model, and to say when the data cannot answer something.
"""
from __future__ import annotations

import difflib
import os
import re
from typing import Dict, Iterator, List, Optional

import numpy as np
import pandas as pd

import xai

DRUG_PREFIX = xai.DRUG_PREFIX
ABSENT = "__absent_drugs__"

# Features that differ between candidate regimens for the SAME patient. Only
# these change between regimens by construction; with the tree model a patient
# factor can also contribute differently per regimen (see app's #1 vs #2 view).
def is_regimen_specific(raw_feature: str) -> bool:
    return raw_feature == ABSENT or raw_feature.startswith((DRUG_PREFIX, "candidate_", "int_"))


BINARY_INTERACTIONS = {
    "int_egfr_tki_match": ("an EGFR-TKI for an EGFR-positive patient",
                           " (in this registry later-line TKIs in EGFR+ patients mostly followed an earlier "
                           "TKI; confounding by indication, not evidence against TKIs)"),
    "int_alk_inhibitor_match": ("an ALK inhibitor for an ALK-positive patient", ""),
    "int_prior_platinum": ("a platinum doublet after prior platinum", ""),
    "int_prior_io": ("immunotherapy after prior immunotherapy", ""),
}


def strength(c: float) -> str:
    a = abs(c)
    return "strong" if a >= 0.30 else "moderate" if a >= 0.10 else "slight"


def _value_of(table_row) -> str:
    return str(table_row.value) if table_row.value not in ("", None) else ""


def phrase(raw: str, feature: str, value: str, c: float, cls: str) -> str:
    """One plain-language clause for one SHAP term."""
    up = c > 0
    if raw == ABSENT:
        return ("it does not contain drugs the model links to lower response" if up else
                "it lacks drugs the model links to higher response")
    if raw.startswith(DRUG_PREFIX):
        drug = raw[len(DRUG_PREFIX):]
        return (f"regimens containing {drug} had {'above' if up else 'below'}-average response "
                f"in comparable registry patients")
    if raw == "candidate_regimen_class":
        return f"{value} regimens had {'above' if up else 'below'}-average response overall"
    if raw == "candidate_exact_regimen":
        return f"this exact regimen had {'above' if up else 'below'}-average response in the registry"
    if raw in BINARY_INTERACTIONS:
        desc, note = BINARY_INTERACTIONS[raw]
        present = value.strip() in ("1", "1.0", "True")
        # weight sign = direction when present; an absent factor moves the score the other way
        favoured = up if present else not up
        what = f"this is {desc}" if present else f"this is not {desc}"
        return (f"{what}, a combination the registry associates with "
                f"{'higher' if favoured else 'lower'} response" + (note if not favoured and present else ""))
    if raw.startswith("int_"):
        nice = value.replace("__", " with ").replace("priorIO1", "prior immunotherapy") \
                    .replace("priorIO0", "no prior immunotherapy").replace("line3+", "line 3+") \
                    .replace("pdl1", "PD-L1 ").replace("egfr_", "EGFR ")
        return f"{nice}: {'better' if up else 'worse'} than average response in the registry"
    return f"{feature}{(' = ' + value) if value else ''} {'raises' if up else 'lowers'} expected response"


# ============================================================================
# Clinician rationale for one recommendation
# ============================================================================
def clinician_rationale(rec: dict, rank: int, n_eligible: int, beta: float,
                        k: int = 3) -> str:
    """Markdown rationale. rec needs: regimen, cls, drugs, prob, flags, risk, final,
    support, reg_n, reg_rr, eff_rank, explanation (xai.Explanation)."""
    t = rec["explanation"].table
    spec = t[t.raw_feature.map(is_regimen_specific)]
    pros = [phrase(r.raw_feature, r.feature, _value_of(r), r.contribution, rec["cls"])
            + f" ({strength(r.contribution)})" for r in spec[spec.contribution > 0.01].head(k).itertuples()]
    cons = [phrase(r.raw_feature, r.feature, _value_of(r), r.contribution, rec["cls"])
            + f" ({strength(r.contribution)})" for r in spec[spec.contribution < -0.01].head(k).itertuples()]
    lines = [f"**Why #{rank}: {rec['regimen']}** ({rec['cls']})",
             f"- **Predicted chance of objective response: {rec['prob']:.0%}** "
             f"(average across registry decisions: {rec['explanation'].base_prob:.0%}); "
             f"efficacy rank {rec['eff_rank']} of {n_eligible} eligible regimens."]
    if rec["eff_rank"] > rank:
        lines.append(f"- **Why it ranks above higher-efficacy options:** {rec['eff_rank'] - 1} regimen(s) have a "
                     f"higher predicted response, but the ones it overtakes have flagged drug interactions and "
                     f"lose {beta:.2f} each{'' if rec['flags'] else '; this regimen has none'}.")
    if pros:
        lines.append("- **Points in favour:** " + "; ".join(pros) + ".")
    if cons:
        lines.append("- **Points against:** " + "; ".join(cons) + ".")
    if rec["flags"]:
        pairs = ", ".join(f"{f['drug']}+{f['other']}" for f in rec["flags"][:4])
        more = f" (+{len(rec['flags']) - 4} more)" if len(rec["flags"]) > 4 else ""
        lines.append(f"- **Safety:** {len(rec['flags'])} flagged interaction(s) with the patient's drugs "
                     f"({pairs}{more}); ranking penalty {beta * rec['risk']:.2f}.")
    else:
        lines.append("- **Safety:** no known or predicted interaction with the patient's prior or current drugs.")
    if rec.get("reg_n"):
        lines.append(f"- **Evidence base:** given {rec['reg_n']} times in the registry; "
                     f"objective response in {rec['reg_rr']:.0%} of those (unadjusted).")
    lines.append("- **Eligibility:** passed all hard rules (biomarker match, no progression on the "
                 "same targeted class, not a previously failed regimen).")
    return "\n".join(lines)


def one_line_reason(rec: dict) -> str:
    t = rec["explanation"].table
    spec = t[t.raw_feature.map(is_regimen_specific) & (t.contribution > 0.01)]
    concrete = spec[spec.raw_feature != ABSENT]          # prefer a named reason
    reason = None
    if not concrete.empty:
        r = concrete.iloc[0]
        reason = phrase(r.raw_feature, r.feature, _value_of(r), r.contribution, rec["cls"])
    elif not spec.empty:
        r = spec.iloc[0]
        reason = phrase(r.raw_feature, r.feature, _value_of(r), r.contribution, rec["cls"])
    if rec.get("eff_rank", 0) > 1 and not rec["flags"]:
        lead = "no flagged interactions"
        return f"{lead}; {reason}" if reason else lead
    return reason or "no strong regimen-specific driver"


# ============================================================================
# Case brief (grounding for the chatbot)
# ============================================================================
def case_brief(case: dict) -> str:
    """Compact plain-text case summary that grounds the LLM (kept small for Groq rate limits).
    No Markdown headings."""
    p = case["patient"]
    out = ["CASE (de-identified, entered by the clinician)",
           "Patient: " + "; ".join(f"{k}={v}" for k, v in p.items()),
           f"Reliability: {case['reliability']}",
           f"Final score = predicted response - {case['beta']} x [any flagged drug interaction].",
           "",
           f"TOP {len(case['top'])} RECOMMENDATIONS"]
    for i, rec in enumerate(case["top"], 1):
        t = rec["explanation"].table
        spec = t[t.raw_feature.map(is_regimen_specific)].head(4)
        terms = "; ".join(f"{phrase(r.raw_feature, r.feature, _value_of(r), r.contribution, rec['cls'])} "
                          f"({r.contribution:+.2f})" for r in spec.itertuples())
        flags = "; ".join(f"{f['drug']}+{f['other']} ({f['kind']})" for f in rec["flags"]) or "none"
        out += [f"{i}. {rec['regimen']} ({rec['cls']}): predicted response {rec['prob']:.0%}, efficacy-only rank "
                f"{rec['eff_rank']}, final score {rec['final']:.3f}, registry {rec.get('reg_n', 0)} uses / "
                f"{rec.get('reg_rr', float('nan')):.0%} responded. Regimen-specific factors: {terms}. "
                f"Interactions: {flags}."]
    if case.get("others"):
        out += ["", "OTHER ELIGIBLE REGIMENS (rank regimen predicted-response flags): " + "; ".join(
            f"{r['rank']} {r['regimen']} {r['prob']:.0%} {r['n_flags']}" for r in case["others"])]
    if case.get("excluded"):
        out += ["", "EXCLUDED BY HARD RULES: " + "; ".join(
            f"{e['regimen']} ({e['reason'].split(':')[0]})" for e in case["excluded"][:30]) +
            (f"; and {len(case['excluded']) - 30} more" if len(case["excluded"]) > 30 else "")]
    out += ["", f"DDI CHECK: {case['ddi_method']}"]
    return "\n".join(out)


SYSTEM_PROMPT = """You are the DrugNexus assistant. You explain the output of DrugNexus, a research \
decision-support tool that ranks next-line regimens for non-small-cell lung cancer, to a clinician.

How the model works: Stage 1 applies hard eligibility rules (EGFR-TKIs only for EGFR-positive patients \
who have not progressed on a TKI; ALK inhibitors likewise; previously failed regimens removed). Stage 2 \
is a federated gradient-boosted tree model (XGBoost) trained across 5 hospital clients on a registry of \
past decisions; it predicts the chance of objective response. Stage 3 flags drug-drug interactions \
(DrugBank-recorded, or predicted from the interaction network) between the regimen and the patient's prior \
or current drugs, and subtracts a penalty. Explanations are exact TreeSHAP values in log-odds: positive \
raises the predicted response. Regimen-specific factors and the interaction penalty are the main reasons \
one regimen ranks above another; because the model is a tree ensemble, a patient factor can also count \
more for one regimen than another.

Rules for your answers:
- Each question comes with VERIFIED FACTS computed exactly by DrugNexus for that question. Base your \
answer on them: keep their regimen names, ranks and numbers, do not contradict or replace them, and do not \
invent factors that are not in the facts or the CASE.
- If a drug the user names is not in the top recommendations, say so plainly first; never answer about a \
different drug instead.
- Explain in clear clinical language, translating technical terms into plain words.
- Do not state model evaluation metrics (AUROC, recall, accuracy or similar). If asked how much to trust \
the model, explain qualitatively: it reflects associations in observational registry data, not treatment \
effects, and is decision support only, never a treatment instruction.
- If the data cannot answer a question (for example toxicity grades, dosing, survival, guidelines), say \
that the model does not contain it. You may add general clinical context only if you label it clearly as \
general knowledge, not model output.
- Format: plain paragraphs and bullet points only. Never use Markdown headings or the # character.
- Keep answers focused: a short paragraph or a few bullets unless asked for more."""


# ============================================================================
# Groq LLM backend
# ============================================================================
# Groq chat models to try, best first. Only the ones this API key can use are tried; when one is
# rate-limited or unavailable the next is used. Set GROQ_MODEL (secrets.toml or environment) to put a
# specific model first.
GROQ_PREFERRED = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b",
                  "llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
_model_cache: Dict[str, List[str]] = {}


def groq_model_chain(client, configured: Optional[str] = None) -> List[str]:
    key = client.api_key[-6:]
    if key not in _model_cache:
        try:
            ids = {m.id for m in client.models.list().data}
        except Exception:
            ids = set()
        _model_cache[key] = [m for m in GROQ_PREFERRED if m in ids] or GROQ_PREFERRED[:2]
    chain = list(_model_cache[key])
    if configured:
        chain = [configured] + [m for m in chain if m != configured]
    return chain


def pick_groq_model(client, configured: Optional[str] = None) -> str:
    return groq_model_chain(client, configured)[0]


_HEADING = re.compile(r"^\s*#{1,6}\s*(.+?)\s*#*\s*$")


def _no_headings(chunks: Iterator[str]) -> Iterator[str]:
    """Rewrite any Markdown heading line the model still produces as bold text,
    so no '#' heading markers ever reach the screen."""
    buf = ""
    for c in chunks:
        buf += c
        while "\n" in buf:
            line, buf = buf.split("\n", 1)
            yield _HEADING.sub(r"**\1**", line) + "\n"
    if buf:
        yield _HEADING.sub(r"**\1**", buf)


def stream_groq(question: str, history: List[Dict[str, str]], case: dict, api_key: str,
                model: Optional[str] = None) -> Iterator[str]:
    """Stream a Groq model's answer. The question is paired with VERIFIED FACTS computed by the
    built-in engine (exact ranks, regimens, SHAP-based reasons), so the LLM rephrases correct facts
    instead of guessing. Tries the next model on rate limits. Raises if every model fails."""
    import groq

    client = groq.Groq(api_key=api_key, max_retries=0, timeout=60.0)
    facts = answer_offline(question, case)
    messages = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + case_brief(case)}]
    messages += [{"role": m["role"], "content": m["content"]} for m in history[-6:]]
    messages.append({"role": "user", "content":
                     f"{question}\n\nVERIFIED FACTS FROM DRUGNEXUS for this question (exact; base your answer "
                     f"on them):\n{facts}"})
    last_error: Exception | None = None
    for m in groq_model_chain(client, model):
        extra = {"reasoning_effort": "medium"} if "gpt-oss" in m else {}
        try:
            stream = client.chat.completions.create(model=m, messages=messages, temperature=0.2,
                                                    max_tokens=4096, stream=True, **extra)
        except (groq.RateLimitError, groq.NotFoundError, groq.BadRequestError,
                groq.InternalServerError, groq.APITimeoutError) as e:
            last_error = e
            continue

        def raw():
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        yield from _no_headings(raw())
        return
    raise last_error or RuntimeError("no Groq model available")


def groq_installed() -> bool:
    try:
        import groq  # noqa: F401
    except ImportError:
        return False
    return True


# ============================================================================
# Built-in (offline) assistant
# ============================================================================
HELP = ("I can explain this case from the model's own data. Try:\n"
        "- *Why is #1 recommended?* / *Why Pemetrexed?*\n"
        "- *Compare #1 and #3*\n"
        "- *What interactions were found?*\n"
        "- *Why was Osimertinib not recommended?*\n"
        "- *How reliable is this?*\n"
        "- *What drives the model overall?*\n"
        "- *Show the top 5*")


def ensure_explained(rec: dict, explainer) -> dict:
    """Attach exact SHAP explanations to a recommendation if not computed yet."""
    if "explanation" not in rec:
        rec["explanation"] = explainer.explain(rec["x"])
        rec["explanation_full"] = explainer.explain(rec["x"], group_absent_drugs=False)
    return rec


def _x(rec: dict, case: dict) -> dict:
    return ensure_explained(rec, case["explainer"]) if "explainer" in case else rec


_STOP = {"why", "was", "were", "what", "which", "when", "does", "this", "that", "there", "with", "than",
         "about", "from", "have", "should", "would", "could", "recommend", "recommended", "recommendation",
         "recommendations", "explain", "compare", "comparison", "interaction", "interactions", "patient",
         "regimen", "regimens", "drug", "drugs", "rank", "ranked", "ranking", "better", "instead", "versus",
         "show", "list", "chosen", "choose", "option", "options", "safe", "safety", "reason", "reasons",
         "model", "excluded", "included", "first", "second", "third", "fourth", "fifth", "higher", "lower",
         "given", "give", "they", "them", "your", "here", "please", "tell", "more", "detail", "details"}
_ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
             "eighth": 8, "ninth": 9, "tenth": 10}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", " ", s.lower())


def _drug_keys(case: dict) -> Dict[str, str]:
    """first word of each drug name (lower-case) -> canonical drug name."""
    names = set(case.get("library_drugs", []))
    for r in case["all"]:
        names.update(r["drugs"])
    for e in case.get("excluded", []):
        names.update(e["regimen"].split("+"))
    return {_norm(d).split()[0]: d for d in names if _norm(d).split()}


def find_drugs(q: str, case: dict):
    """Drugs named in the question, tolerant of typos. Returns (matched, did_you_mean, unmatched_words)."""
    keys = _drug_keys(case)
    matched, suggest, unknown = [], [], []
    for t in _norm(q).split():
        if len(t) < 4 or t in _STOP:
            continue
        hit = keys.get(t) or next((keys[k] for k in difflib.get_close_matches(t, keys, n=1, cutoff=0.8)), None)
        if hit:
            if hit not in matched:
                matched.append(hit)
            continue
        near = difflib.get_close_matches(t, keys, n=1, cutoff=0.6)
        if near:
            suggest.append((t, keys[near[0]]))
        else:
            unknown.append(t)
    return matched, suggest, unknown


def find_ranks(q: str, case: dict) -> List[dict]:
    """Recommendations referred to by '#n', 'number n', 'rank n' or an ordinal word."""
    allrec, out = case["all"], []
    nums = [int(m.group(1)) for m in re.finditer(r"(?:#|number |no\.? ?|rank |option )(\d+)", q)]
    nums += [i for w, i in _ORDINALS.items() if re.search(rf"\b{w}\b", q)]
    if re.search(r"\btop (one|recommendation|choice|pick)\b|\bthe top\b", q):
        nums.append(1)
    for i in nums:
        if 1 <= i <= len(allrec) and allrec[i - 1] not in out:
            out.append(allrec[i - 1])
    return out


def regimens_with(drug: str, case: dict) -> List[dict]:
    return [r for r in case["all"] if drug in r["drugs"]]          # case["all"] is already in rank order


def _rank_gap_text(r: dict, case: dict) -> str:
    n = case["top_n"]
    last = case["all"][n - 1]
    eff = r["prob"] - last["prob"]
    pen = case["beta"] * (r["risk"] - last["risk"])
    bits = []
    if eff < 0:
        bits.append(f"its predicted response is {abs(eff):.0%} lower than #{n} ({r['prob']:.0%} vs {last['prob']:.0%})")
    else:
        bits.append(f"its predicted response is {eff:.0%} higher than #{n} ({r['prob']:.0%} vs {last['prob']:.0%})")
    if pen > 0:
        bits.append(f"but it has flagged interactions ({', '.join(f['drug'] + '+' + f['other'] for f in r['flags'][:3])}) "
                    f"that cost it {pen:.2f}")
    elif r["flags"]:
        bits.append(f"and both carry the same safety penalty")
    return (f"It scores {r['final']:.3f} vs {last['final']:.3f} for #{n} ({last['regimen']}): " + "; ".join(bits) + ".")


def answer_about_drug(drug: str, case: dict) -> str:
    n, recs = case["top_n"], regimens_with(drug, case)
    pre = ""
    if drug in case.get("prior_drugs", []):
        pre = f"_Note: the patient has already received {drug} in a prior line._\n\n"
    if recs:
        best = _x(recs[0], case)
        others = [f"{r['regimen']} (#{r['rank']})" for r in recs[1:6]]
        more = f" Other eligible regimens containing {drug}: " + ", ".join(others) + \
            (f" and {len(recs) - 6} more." if len(recs) > 6 else ".") if others else ""
        if best["rank"] <= n:
            head = (f"**{drug}** is recommended as part of **#{best['rank']} {best['regimen']}**.{more}\n\n")
        else:
            head = (f"**{drug} is not in the top {n} recommendations.** The highest-ranked regimen containing it is "
                    f"**{best['regimen']}** at rank **{best['rank']} of {case['n_eligible']}**. "
                    f"{_rank_gap_text(best, case)}{more}\n\nIts explanation:\n\n")
        return pre + head + clinician_rationale(best, best["rank"], case["n_eligible"], case["beta"])
    exc = [e for e in case.get("excluded", []) if drug in e["regimen"].split("+")]
    if exc:
        return pre + f"**{drug} was not recommended: every regimen containing it was excluded by the hard rules.**\n" + \
            "\n".join(f"- {e['regimen']}: {e['reason']}" for e in exc[:8])
    return pre + (f"**{drug} is not offered for this patient**: no regimen containing it is in the candidate "
                  f"library (the library only includes regimens given at least 5 times in the registry).")


def answer_offline(question: str, case: dict) -> str:
    q = question.lower().strip()
    top = case["top"]
    drugs, suggest, _ = find_drugs(q, case)
    ranked_refs = find_ranks(q, case)

    if not q or q in {"help", "?", "hi", "hello"}:
        return HELP
    if any(w in q for w in ["reliab", "trust", "accura", "confiden", "how good", "validated", "auroc"]):
        return case["reliability"]
    if any(w in q for w in ["dose", "dosing", "survival", "guideline", "nccn", "esmo", "cost", "price"]):
        return ("The model does not contain that information: it predicts objective response from "
                "registry associations and checks drug interactions only.")
    if any(w in q for w in ["overall", "global", "in general", "what drives", "most important", "features"]):
        return f"Across all registry decisions, the factors the model relies on most are:\n{case['global']}"
    if not drugs and not ranked_refs and any(w in q for w in ["top 5", "top five", "list", "summar",
                                                              "all recommend", "options"]):
        return "\n".join(f"{i}. **{r['regimen']}** -- predicted response {r['prob']:.0%}, "
                         f"{len(r['flags'])} flagged DDI(s); {one_line_reason(r)}."
                         for i, r in enumerate(top, 1))

    # what the question refers to: explicit ranks first, then named drugs (best regimen for each)
    targets = list(ranked_refs)
    for d in drugs:
        rs = regimens_with(d, case)
        if rs and rs[0] not in targets:
            targets.append(rs[0])

    if suggest and not drugs and not ranked_refs:
        return ("I couldn't find " + ", ".join(f"'{w}'" for w, _ in suggest) + " among the drugs. Did you mean " +
                ", ".join(f"**{d}**" for _, d in suggest) + "? Ask again with that name.")

    if any(w in q for w in ["compare", " vs", "versus", "better than", "instead of", "difference", "rather than"]):
        if len(targets) < 2:
            targets = (targets + [r for r in top if r not in targets])[:2]
        a, b = _x(targets[0], case), _x(targets[1], case)
        cmp = xai.compare(a["explanation_full"], b["explanation_full"], k=5)
        lines = [f"**#{a['rank']} {a['regimen']}** (score {a['final']:.3f}) vs "
                 f"**#{b['rank']} {b['regimen']}** (score {b['final']:.3f}):",
                 f"- Predicted response: {a['prob']:.0%} vs {b['prob']:.0%}.",
                 f"- Safety penalty: {case['beta'] * a['risk']:.2f} vs {case['beta'] * b['risk']:.2f} "
                 f"({len(a['flags'])} vs {len(b['flags'])} flagged interactions).",
                 "- Factors that differ (positive favours the first):"]
        lines += [f"  - {r.feature} ({r.value_A or '-'} vs {r.value_B or '-'}): {r.difference:+.2f}"
                  for r in cmp.itertuples()]
        lines.append("Patient factors are identical for both; any that appear above are weighed differently "
                     "by the model for these two regimens.")
        return "\n".join(lines)

    if any(w in q for w in ["interact", "ddi", "toxic", "side effect", "safe"]):
        pre = ("The model has no toxicity or adverse-event data; it only checks drug-drug interactions.\n\n"
               if ("toxic" in q or "side effect" in q) else "")
        pool = targets or top
        lines = [f"- **#{r['rank']} {r['regimen']}**: " +
                 ("; ".join(f"{f['drug']} x {f['other']} ({f['kind']})" for f in r["flags"]) or "none found")
                 for r in pool]
        return pre + "\n".join(lines) + f"\n\n{case['ddi_method']}"

    if drugs:
        return "\n\n---\n\n".join(answer_about_drug(d, case) for d in drugs[:3])

    if ranked_refs:
        r = _x(ranked_refs[0], case)
        return clinician_rationale(r, r["rank"], case["n_eligible"], case["beta"])

    if any(w in q for w in ["not recommend", "excluded", "why not", "missing", "rule"]):
        if case["excluded"]:
            return (f"{len(case['excluded'])} regimens were removed by hard rules, e.g.:\n" +
                    "\n".join(f"- {e['regimen']}: {e['reason']}" for e in case["excluded"][:6]) +
                    "\n\nName a drug to ask about it specifically.")
        return "No regimen was excluded by the hard rules for this patient."

    if any(w in q for w in ["why", "explain", "reason", "recommend"]):
        return ("_You didn't name a drug or a rank, so here is the #1 recommendation. "
                "Ask e.g. 'why Pemetrexed?' or 'why #3?'._\n\n" +
                clinician_rationale(top[0], 1, case["n_eligible"], case["beta"]))
    return "I'm not sure what you're asking.\n\n" + HELP

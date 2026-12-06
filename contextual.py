"""LLM contextual evaluation: Gemini reads the *actual* resume and job description.

Keyword/taxonomy matching cannot see that "built automated alert pipelines" supports a
"workflow automation" requirement, or that Tableau experience transfers to Power BI. This module
asks the model to judge each job requirement against the resume and to quote its evidence.

Trust model (what keeps the result explainable and non-hallucinated):
  * temperature 0, fixed JSON schema, fixed 0-5 rubric
  * every "strong"/"partial" verdict must carry a verbatim quote from the resume;
    quotes that cannot be found in the resume are discarded and the verdict is downgraded to "none"
  * the contextual score is computed by code from the validated verdicts and ratings
    (the model never outputs a score itself)
"""
from __future__ import annotations

import json
import re

from .llm import LLMClient, LLMError

COVER_CREDIT = {"strong": 1.0, "partial": 0.5, "none": 0.0}
IMPORTANCE_WEIGHT = {"must": 2.0, "nice": 1.0}
RATING_KEYS = {
    "experience_relevance": "How relevant is the candidate's work/internship experience to this role?",
    "project_relevance": "How well do the candidate's projects demonstrate what this role needs?",
    "responsibility_alignment": "How well could the candidate perform the job's day-to-day responsibilities?",
    "seniority_fit": "Does the candidate's level (years, education, scope) fit the role's level?",
}
# weights inside the contextual score
W_COVERAGE, W_RATINGS = 0.55, 0.45
# weights of the two halves in the final score
W_RULES, W_CONTEXT = 0.60, 0.40

SYSTEM = ("You are a strict, evidence-based technical recruiter. Compare a candidate's resume with a job description "
          "by MEANING, not by keyword: credit equivalent or transferable experience, but never credit anything the "
          "resume does not actually show. Every judgement must be backed by a verbatim quote copied from the resume. "
          "If there is no supporting text, the coverage is 'none'. Output a single JSON object only.")

SCHEMA = {
    "requirements": [{
        "requirement": "short requirement taken from the job description (max 12 words)",
        "type": "skill | experience | education | responsibility | domain",
        "importance": "must | nice",
        "coverage": "strong | partial | none",
        "evidence": "VERBATIM quote from the resume (max 25 words), or empty if coverage is none",
        "reasoning": "one sentence explaining the judgement",
    }],
    "gap_check": [{"skill": "skill from the list provided", "status": "demonstrated | partial | absent",
                   "evidence": "VERBATIM resume quote or empty"}],
    "ratings": {k: {"score": "integer 0-5", "reason": "one sentence"} for k in RATING_KEYS},
    "transferable_skills": [{"has": "skill on the resume", "maps_to": "job requirement it supports", "reasoning": "short"}],
    "strengths": ["2-4 specific strengths for THIS job"],
    "concerns": ["2-4 specific concerns/gaps for THIS job"],
    "verdict": "2-3 sentence overall judgement of fit",
}

RUBRIC = ("Rating rubric (integers): 0 = no evidence, 1 = very weak, 2 = limited, 3 = adequate, 4 = strong, "
          "5 = exceptional/direct match. Be conservative: 3 is a typical solid candidate. "
          + " ".join(f"{k}: {v}" for k, v in RATING_KEYS.items()))


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]+", " ", s.lower()).strip()


def quote_in_resume(quote: str, resume_norm: str, resume_tokens: set[str]) -> bool:
    """True if the quote is really in the resume (exact phrase, or near-exact token overlap)."""
    q = _norm(quote)
    if len(q) < 4:
        return False
    if q in resume_norm:
        return True
    toks = q.split()
    if len(toks) >= 3 and " ".join(toks[:3]) in resume_norm and " ".join(toks[-3:]) in resume_norm:
        return True  # model trimmed the middle with an ellipsis
    return len(toks) >= 4 and sum(t in resume_tokens for t in toks) / len(toks) >= 0.9


def _prompt(resume_text: str, job_text: str, gap_skills: list[str]) -> str:
    return (f"JOB DESCRIPTION:\n\"\"\"\n{job_text[:6000]}\n\"\"\"\n\nRESUME:\n\"\"\"\n{resume_text[:10000]}\n\"\"\"\n\n"
            f"Tasks:\n1. List the 8-14 most important requirements of THIS job (mix of skills, experience, education, "
            f"responsibilities, domain knowledge; mark importance must/nice) and judge how well the resume covers each.\n"
            f"2. For each of these skills that a keyword scan could not find literally, say whether the resume still "
            f"demonstrates it in context (e.g. by describing the activity or an equivalent tool): {json.dumps(gap_skills)}\n"
            f"3. {RUBRIC}\n4. Note transferable skills, strengths and concerns.\n\n"
            f"Return JSON with exactly this shape:\n{json.dumps(SCHEMA, indent=1)}")


def _clamp(v, lo=0, hi=5) -> int:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return 0


def validate(data: dict, resume_text: str) -> dict:
    rn = _norm(resume_text)
    rt = set(rn.split())
    reqs, dropped = [], 0
    for r in data.get("requirements") or []:
        if not isinstance(r, dict) or not str(r.get("requirement", "")).strip():
            continue
        cov = str(r.get("coverage", "none")).lower().strip()
        cov = cov if cov in COVER_CREDIT else "none"
        ev = str(r.get("evidence", "") or "").strip()
        verified = bool(ev) and quote_in_resume(ev, rn, rt)
        if cov != "none" and not verified:
            dropped += 1
            cov, ev = "none", ""
        imp = str(r.get("importance", "must")).lower().strip()
        reqs.append({
            "requirement": str(r["requirement"]).strip()[:140],
            "type": str(r.get("type", "skill")).lower().strip()[:20],
            "importance": imp if imp in IMPORTANCE_WEIGHT else "must",
            "coverage": cov, "evidence": ev[:240] if verified else "",
            "reasoning": str(r.get("reasoning", "")).strip()[:260],
            "downgraded": cov == "none" and str(r.get("coverage", "")).lower() in ("strong", "partial"),
        })
    reqs = reqs[:16]

    covered, partial = [], []
    for g in data.get("gap_check") or []:
        if not isinstance(g, dict) or not str(g.get("skill", "")).strip():
            continue
        st = str(g.get("status", "absent")).lower().strip()
        ev = str(g.get("evidence", "") or "").strip()
        if st in ("demonstrated", "partial") and ev and quote_in_resume(ev, rn, rt):
            (covered if st == "demonstrated" else partial).append({"skill": str(g["skill"]).strip(), "evidence": ev[:240]})

    ratings = {}
    raw = data.get("ratings") if isinstance(data.get("ratings"), dict) else {}
    for k in RATING_KEYS:
        item = raw.get(k)
        if isinstance(item, dict):
            ratings[k] = {"score": _clamp(item.get("score")), "reason": str(item.get("reason", "")).strip()[:260]}
        else:
            ratings[k] = {"score": _clamp(item), "reason": ""}

    def strs(key, n=5):
        return [str(x).strip()[:260] for x in (data.get(key) or []) if str(x).strip()][:n]

    transfer = [{"has": str(t.get("has", "")).strip(), "maps_to": str(t.get("maps_to", "")).strip(),
                 "reasoning": str(t.get("reasoning", "")).strip()[:200]}
                for t in (data.get("transferable_skills") or []) if isinstance(t, dict) and t.get("has") and t.get("maps_to")][:6]

    # ---- score (computed here, never taken from the model)
    tw = sum(IMPORTANCE_WEIGHT[r["importance"]] for r in reqs)
    coverage = (sum(IMPORTANCE_WEIGHT[r["importance"]] * COVER_CREDIT[r["coverage"]] for r in reqs) / tw) if tw else 0.0
    rating_avg = sum(v["score"] for v in ratings.values()) / (5 * len(ratings))
    if tw:
        score = 100 * (W_COVERAGE * coverage + W_RATINGS * rating_avg)
    else:  # model produced no usable requirements -> cannot judge coverage; use ratings only
        score = 100 * rating_avg
    return {
        "requirements": reqs, "covered_skills": covered, "partial_skills": partial, "ratings": ratings,
        "transferable_skills": transfer, "strengths": strs("strengths"), "concerns": strs("concerns"),
        "verdict": str(data.get("verdict", "")).strip()[:700],
        "coverage_ratio": round(coverage, 3), "rating_ratio": round(rating_avg, 3),
        "score": round(score, 1), "unverified_claims": dropped, "usable": bool(reqs),
    }


def evaluate(resume_text: str, job_text: str, gap_skills: list[str], client: LLMClient) -> dict:
    """Run the contextual evaluation. Raises LLMError if the model fails or returns nothing usable."""
    data = client.generate_json(SYSTEM, _prompt(resume_text, job_text, gap_skills))
    out = validate(data, resume_text)
    if not out["usable"]:
        raise LLMError("The model returned no usable requirement analysis.")
    return out

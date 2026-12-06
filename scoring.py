"""Explainable, deterministic resume <-> job scoring.

The score is a weighted sum of six transparent components. Nothing here uses an LLM, so the
same inputs always give the same score. Components that do not apply to a job (e.g. no
"preferred" skills listed) are dropped and the remaining weights are re-normalised.

  Required skills   35  share of required skills the resume demonstrates
                         (exact = 1.0, implied e.g. PostgreSQL->SQL = 1.0, related e.g. Tableau~Power BI = 0.5)
  Preferred skills  10  same rule on the nice-to-have list
  Keywords          15  share of important JD keywords/phrases found in the resume (stemmed)
  Text similarity   10  TF-IDF cosine similarity of the two documents (scaled: 0.30 = full marks)
  Experience        15* years vs. requirement + relevance of work entries   (*10 when no years required)
  Projects          10* relevance of the strongest projects                 (*15 when no years required)
  Education          5  highest degree level vs. the requested level
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from . import skills_db as sk
from .extractor import EDU_LEVELS
from .textutil import phrase_in, stem_string


def _skill_match(job_skills: list[str], resume_skills: set[str]):
    have = sk.expand_with_implied(resume_skills)
    exact, related, missing = [], [], []
    credit = 0.0
    for s in job_skills:
        if s in have:
            exact.append(s)
            credit += 1.0
            continue
        sib = sk.similar_to(s) & have
        if sib:
            related.append({"required": s, "candidate_has": sorted(sib)[0]})
            credit += 0.5
        else:
            missing.append(s)
    return exact, related, missing, credit


def _entry_strength(entry: dict, jd_skills: set[str], keywords: list[str]) -> tuple[float, list[str], list[str]]:
    text = " ".join([entry.get("title", ""), entry.get("organization", ""), entry.get("description", "")])
    own = sk.expand_with_implied(set(entry.get("skills") or []) | set(sk.detect_skills(text)))
    matched = sorted(own & jd_skills)
    st = stem_string(text)
    kw_hits = [k for k in keywords if k not in jd_skills and phrase_in(k, st)]
    strength = min(1.0, 0.3 * len(matched) + 0.1 * len(kw_hits))
    return strength, matched, kw_hits


def _top_mean(vals: list[float], n: int) -> float:
    vals = sorted(vals, reverse=True)[:n]
    return sum(vals) / n if vals else 0.0   # divide by n so one weak entry cannot score full


def _similarity(a: str, b: str) -> float:
    try:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 1), sublinear_tf=True)
        m = vec.fit_transform([a, b])
        return float(cosine_similarity(m[0], m[1])[0, 0])
    except ValueError:  # empty vocabulary
        return 0.0


def band(score: float) -> tuple[str, str]:
    if score >= 80:
        return "Excellent match", "#34D399"
    if score >= 65:
        return "Strong match", "#7C83FF"
    if score >= 45:
        return "Moderate match", "#FBBF24"
    return "Weak match", "#F87171"


def compare(resume: dict, job: dict, resume_text: str, job_text: str) -> dict:
    rs = set(resume["skills"])
    st_resume = stem_string(resume_text)

    req_exact, req_rel, req_missing, req_credit = _skill_match(job["required_skills"], rs)
    pref_exact, pref_rel, pref_missing, pref_credit = _skill_match(job["preferred_skills"], rs)
    jd_skills = set(job["required_skills"]) | set(job["preferred_skills"])

    kws = [k for k in job["keywords"] if k not in jd_skills]  # skills are scored separately
    kw_found = [k for k in kws if phrase_in(k, st_resume)]
    kw_missing = [k for k in kws if k not in kw_found]
    # keywords that are skills but absent from the resume are reported as missing keywords too
    missing_kw_all = kw_missing + [s for s in req_missing + pref_missing if s not in kw_missing]

    sim = _similarity(resume_text, job_text)

    exp_rel = [(_entry_strength(e, jd_skills, job["keywords"]), e) for e in resume["experience"]]
    proj_rel = [(_entry_strength(e, jd_skills, job["keywords"]), e) for e in resume["projects"]]
    relevant_exp = [{**e, "matched_skills": m, "matched_keywords": k, "strength": round(s, 2)}
                    for (s, m, k), e in exp_rel if m or len(k) >= 2]
    relevant_proj = [{**e, "matched_skills": m, "matched_keywords": k, "strength": round(s, 2)}
                     for (s, m, k), e in proj_rel if m or len(k) >= 2]
    relevant_exp.sort(key=lambda x: -x["strength"])
    relevant_proj.sort(key=lambda x: -x["strength"])

    exp_relevance = _top_mean([s for (s, _, _), _ in exp_rel], 2)
    proj_relevance = _top_mean([s for (s, _, _), _ in proj_rel], 2)
    min_years = float(job.get("min_years_experience") or 0)
    years = float(resume.get("total_experience_years") or 0)
    if min_years > 0:
        exp_score = 0.4 * min(1.0, years / min_years) + 0.6 * exp_relevance
        w_exp, w_proj = 15, 10
        exp_note = f"{years:g} yrs found vs {min_years:g} required; {len(relevant_exp)} relevant role(s)"
    else:
        exp_score = exp_relevance
        w_exp, w_proj = 10, 15
        exp_note = f"No minimum experience stated; {len(relevant_exp)} relevant role(s)"

    req_level = EDU_LEVELS.get(job.get("education_level", "none"), 0)
    cand_level = EDU_LEVELS.get(resume.get("highest_education_level", "none"), 0)
    edu_score = 1.0 if cand_level >= req_level else cand_level / req_level

    comps = [
        # key, label, weight, ratio, applicable, note
        ("required", "Required skills", 35, req_credit / max(1, len(job["required_skills"])), bool(job["required_skills"]),
         f"{len(req_exact)} matched, {len(req_rel)} related, {len(req_missing)} missing of {len(job['required_skills'])}"),
        ("preferred", "Preferred skills", 10, pref_credit / max(1, len(job["preferred_skills"])), bool(job["preferred_skills"]),
         f"{len(pref_exact)} matched, {len(pref_rel)} related, {len(pref_missing)} missing of {len(job['preferred_skills'])}"),
        ("keywords", "Keyword coverage", 15, len(kw_found) / max(1, len(kws)), bool(kws),
         f"{len(kw_found)} of {len(kws)} job keywords present"),
        ("similarity", "Text similarity", 10, min(1.0, sim / 0.30), True, f"TF-IDF cosine = {sim:.2f} (0.30 or more scores full)"),
        ("experience", "Experience", w_exp, exp_score, True, exp_note),
        ("projects", "Projects", w_proj, proj_relevance, True,
         f"{len(relevant_proj)} relevant of {len(resume['projects'])} project(s)"),
        ("education", "Education", 5, edu_score, req_level > 0,
         f"{resume.get('highest_education_level', 'none')} vs requested {job.get('education_level', 'none')}"),
    ]
    active = [c for c in comps if c[4]]
    total_w = sum(c[2] for c in active)
    breakdown = []
    score = 0.0
    for key, label, w, ratio, ok, note in comps:
        eff = (w / total_w * 100) if ok else 0
        pts = eff * max(0.0, min(1.0, ratio)) if ok else 0
        score += pts
        breakdown.append({"key": key, "label": label, "weight": round(eff, 1), "ratio": round(max(0, min(1, ratio)), 3),
                          "points": round(pts, 1), "applicable": ok, "note": note})
    score = round(score, 1)
    label, color = band(score)
    return {
        "score": score, "label": label, "color": color, "breakdown": breakdown,
        "required": {"matched": req_exact, "related": req_rel, "missing": req_missing},
        "preferred": {"matched": pref_exact, "related": pref_rel, "missing": pref_missing},
        "keywords": {"found": kw_found, "missing": missing_kw_all},
        "relevant_experience": relevant_exp, "relevant_projects": relevant_proj,
        "extra_skills": [s for s in resume["skills"] if s not in jd_skills][:25],
        "similarity": round(sim, 3),
    }


def blend(comp: dict, ctx: dict | None) -> dict:
    """Combine the rule-based score with Gemini's validated contextual score (explainably)."""
    from .contextual import W_CONTEXT, W_RULES
    rules = comp.get("rules_score", comp["score"])
    comp["rules_score"] = rules
    if ctx and ctx.get("usable"):
        final = round(W_RULES * rules + W_CONTEXT * ctx["score"], 1)
        comp["blend"] = {"rules": rules, "contextual": ctx["score"], "w_rules": W_RULES, "w_contextual": W_CONTEXT,
                         "mode": "blended"}
    else:
        final = rules
        comp["blend"] = {"rules": rules, "contextual": None, "w_rules": 1.0, "w_contextual": 0.0, "mode": "rules-only"}
    comp["score"] = final
    comp["label"], comp["color"] = band(final)
    comp["contextual"] = ctx
    return comp

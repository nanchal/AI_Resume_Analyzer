"""Improvement suggestions: deterministic findings + LLM-written, validated personalisation.

Reliability strategy (the project's open question):
  1. All *facts* (missing skills, weak bullets, missing sections ...) are computed by code.
  2. The LLM only receives those facts and writes wording/rewrites around them (temperature 0,
     JSON schema, no new facts allowed).
  3. Output is validated: unknown categories dropped, "highlight" skills must exist in the resume,
     "missing" skills must come from the computed gap list, duplicates removed.
  4. Every category the code found a problem in is guaranteed at least one suggestion
     (rule-based fallback) so the result is complete even if the LLM omits or fails.
"""
from __future__ import annotations

import json
import re

from . import skills_db as sk
from .llm import LLMClient, LLMError
from .textutil import ACTION_VERBS, words

CATEGORIES = ["Skills to Highlight", "Missing Skills", "Missing Keywords", "Project Descriptions",
              "Experience Wording", "Sections to Improve", "Formatting & Length"]
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

_NUM = re.compile(r"\d")


def _sentences(desc: str) -> list[str]:
    parts = re.split(r"(?<=[.;])\s+|\s*;\s*|\s+o\s+(?=[A-Z])", desc)
    return [p.strip(" .;") for p in parts if len(p.strip()) > 8]


def find_issues(resume: dict, job: dict, comp: dict, resume_text: str) -> dict:
    """Pure-code analysis of weaknesses. Everything the LLM may talk about comes from here."""
    weak_bullets, strong = [], 0
    for e in resume["experience"] + resume["projects"]:
        for s in _sentences(e.get("description", "")):
            first = s.split()[0].lower().strip(",") if s.split() else ""
            has_verb = first in ACTION_VERBS or first.endswith("ed")
            if not has_verb or not _NUM.search(s):
                weak_bullets.append({"where": e.get("title", ""), "text": s[:220],
                                     "no_action_verb": not has_verb, "no_metric": not _NUM.search(s)})
            else:
                strong += 1
    thin_projects = [p["title"] for p in resume["projects"] if words(p.get("description", "")) < 25]
    missing_sections = []
    sf = set(resume.get("sections_found", []))
    for key, label in [("summary", "Professional Summary"), ("skills", "Skills"), ("projects", "Projects"),
                       ("certifications", "Certifications"), ("achievements", "Achievements")]:
        if key not in sf and not (key == "summary" and resume.get("summary")) \
                and not (key == "certifications" and resume.get("certifications")) \
                and not (key == "achievements" and resume.get("achievements")) \
                and not (key == "projects" and resume.get("projects")) \
                and not (key == "skills" and resume.get("skills")):
            missing_sections.append(label)
    ctx = comp.get("contextual") or {}
    ctx_ok = {x["skill"].lower() for x in ctx.get("covered_skills", [])}
    n = words(resume_text)
    contact_missing = [lbl for lbl, ok in [("email", resume.get("email")), ("phone", resume.get("phone"))] if not ok]
    no_links = not any("github" in l.lower() for l in resume.get("links", [])) and "github" not in resume_text.lower()
    return {
        "weak_bullets": weak_bullets[:8], "strong_bullet_count": strong, "thin_projects": thin_projects,
        "missing_sections": missing_sections, "word_count": n, "contact_missing": contact_missing,
        "no_github": no_links, "missing_required": [m for m in comp["required"]["missing"] if m.lower() not in ctx_ok],
        "contextually_covered": sorted(ctx_ok),
        "related_required": comp["required"]["related"],
        "missing_preferred": [m for m in comp["preferred"]["missing"] if m.lower() not in ctx_ok],
        "missing_keywords": [k for k in comp["keywords"]["missing"]
                             if k not in comp["required"]["missing"] and k not in comp["preferred"]["missing"]][:12],
        "matched_required": comp["required"]["matched"],
        "has_summary_skill_mention": any(s.lower() in (resume.get("summary") or "").lower()
                                         for s in comp["required"]["matched"]),
        "relevant_projects": [p["title"] for p in comp["relevant_projects"]][:3],
    }


def rule_based(resume: dict, job: dict, comp: dict, issues: dict) -> list[dict]:
    out: list[dict] = []

    def add(cat, title, detail, prio="medium", original="", rewrite=""):
        out.append({"category": cat, "title": title, "detail": detail, "priority": prio,
                    "original": original, "rewrite": rewrite, "source": "rules"})

    role = job.get("title") or "this role"
    if issues["matched_required"]:
        top = ", ".join(issues["matched_required"][:6])
        add("Skills to Highlight", f"Lead with the skills {role} asks for",
            f"You already demonstrate {top}. Mirror the job's wording, list them first in your Skills section "
            f"and mention the top 3 in your summary line so recruiters and ATS filters see them immediately.",
            "high" if not issues["has_summary_skill_mention"] else "low")
    if issues["missing_required"]:
        ms = ", ".join(issues["missing_required"][:8])
        add("Missing Skills", "Close the required-skill gaps",
            f"The job requires {ms}, which do not appear in your resume. If you have used them (coursework, "
            f"projects, internships), add them with context. If not, build a small project using them and "
            f"list it - do not claim skills you cannot demonstrate.", "high")
    for r in issues["related_required"][:3]:
        add("Missing Skills", f"Reframe {r['candidate_has']} as evidence for {r['required']}",
            f"The job names {r['required']}; you list {r['candidate_has']}. State the transferable overlap "
            f"explicitly, e.g. 'Experience with {r['candidate_has']}, transferable to {r['required']}'.", "medium")
    if issues["missing_preferred"]:
        add("Missing Skills", "Nice-to-have skills worth adding",
            f"Preferred skills not found: {', '.join(issues['missing_preferred'][:8])}. Even brief exposure "
            f"(a tutorial project, a certification) can differentiate you.", "low")
    if issues["missing_keywords"]:
        add("Missing Keywords", "Weave in the job's own vocabulary",
            f"Add these phrases from the job description where truthful: {', '.join(issues['missing_keywords'][:10])}. "
            f"Use them naturally inside bullet points rather than in a keyword dump.", "medium")
    wb = issues["weak_bullets"]
    if wb:
        ex = wb[0]
        why = []
        if ex["no_action_verb"]:
            why.append("starts without a strong action verb")
        if ex["no_metric"]:
            why.append("has no measurable result")
        add("Experience Wording", "Make bullet points achievement-focused",
            f"{len(wb)} bullet(s) {' and '.join(why) if why else 'could be stronger'}. Use the pattern "
            f"'Action verb + what you did + tool/technology + measurable result' (e.g. numbers, %, time saved, users).",
            "high", original=ex["text"],
            rewrite="[Action verb] " + ex["text"][0].lower() + ex["text"][1:] + " - [add measurable result, e.g. reduced X by Y%]")
    if issues["thin_projects"]:
        add("Project Descriptions", "Expand short project descriptions",
            f"These projects are thinly described: {', '.join(issues['thin_projects'][:4])}. For each, state the "
            f"problem, your role, the tech stack and the outcome in 2-3 bullets.", "high")
    if issues["relevant_projects"]:
        add("Project Descriptions", "Put your most relevant projects first",
            f"{', '.join(issues['relevant_projects'])} match this job best - move them to the top and add the "
            f"matching tools ({', '.join(issues['matched_required'][:4]) or 'job keywords'}) to their descriptions.", "medium")
    elif resume["projects"]:
        add("Project Descriptions", "Tie your projects to the role",
            f"None of your projects clearly demonstrate the required skills. Add the relevant tools and the "
            f"business problem each project solved.", "high")
    if issues["missing_sections"]:
        add("Sections to Improve", "Add missing sections",
            f"Your resume has no clear section for: {', '.join(issues['missing_sections'])}. Recruiters scan for these.",
            "medium")
    if issues["contact_missing"] or issues["no_github"]:
        bits = [f"a {c}" for c in issues["contact_missing"]] + (["a GitHub/portfolio link"] if issues["no_github"] else [])
        add("Sections to Improve", "Complete your contact block", f"Add {', '.join(bits)} to the header.", "low")
    n = issues["word_count"]
    if n > 900:
        add("Formatting & Length", "Trim for focus",
            f"At ~{n} words the resume is long. Aim for one page (400-700 words) for early-career roles; cut "
            f"content unrelated to the target role.", "medium")
    elif n < 200:
        add("Formatting & Length", "Add more substance",
            f"At ~{n} words the resume is very short. Add detail on projects, internships and tools used.", "medium")
    if not out:
        add("Sections to Improve", "Resume is in good shape",
            "No significant structural gaps were detected. Proofread and tailor the summary to each application.", "low")
    return out


def overall_rule_feedback(resume: dict, job: dict, comp: dict, issues: dict) -> str:
    s = comp["score"]
    role = job.get("title") or "the target role"
    parts = [f"Your resume is a **{comp['label'].lower()}** for {role} ({s:.0f}/100)."]
    if comp["required"]["matched"]:
        parts.append(f"Strengths: {', '.join(comp['required']['matched'][:6])}.")
    if comp["required"]["missing"]:
        parts.append(f"Biggest gaps: {', '.join(comp['required']['missing'][:5])}.")
    weakest = min((b for b in comp["breakdown"] if b["applicable"]), key=lambda b: b["ratio"], default=None)
    if weakest and weakest["ratio"] < 0.6:
        parts.append(f"The weakest scoring area is **{weakest['label'].lower()}** ({weakest['note']}).")
    parts.append("Focus first on the high-priority suggestions below, then re-run the analysis to see the score move.")
    return " ".join(parts)


# ------------------------------------------------------------------ LLM layer
SYSTEM = ("You are a precise, honest career coach and resume editor. You are given COMPUTED FACTS about a resume vs a "
          "job. Base every suggestion strictly on those facts and the resume text. Never invent experience, employers, "
          "numbers or skills the candidate does not have; when proposing a rewrite use placeholders like [X%] for "
          "figures you cannot know. Output a single JSON object only.")


def _prompt(resume: dict, job: dict, comp: dict, issues: dict, resume_text: str, job_text: str) -> str:
    facts = {
        "target_role": job.get("title"), "match_score": comp["score"],
        "score_breakdown_rules": {b["label"]: f"{b['points']}/{b['weight']}" for b in comp["breakdown"] if b["applicable"]},
        "matched_required_skills": comp["required"]["matched"], "missing_required_skills": comp["required"]["missing"],
        "related_skills": comp["required"]["related"], "missing_preferred_skills": comp["preferred"]["missing"],
        "missing_keywords": issues["missing_keywords"], "weak_bullets": issues["weak_bullets"][:6],
        "thin_projects": issues["thin_projects"], "relevant_projects": issues["relevant_projects"],
        "missing_sections": issues["missing_sections"], "word_count": issues["word_count"],
        "candidate_skills": resume["skills"][:40],
    }
    ctx = comp.get("contextual")
    if ctx:
        facts["contextual_evaluation"] = {
            "strengths": ctx["strengths"], "concerns": ctx["concerns"],
            "requirements_not_covered": [r["requirement"] for r in ctx["requirements"] if r["coverage"] == "none"],
            "requirements_partly_covered": [r["requirement"] for r in ctx["requirements"] if r["coverage"] == "partial"],
            "skills_evidenced_in_context_not_missing": issues.get("contextually_covered", []),
            "ratings_0_to_5": {k: v["score"] for k, v in ctx["ratings"].items()},
        }
    schema = {
        "overall_feedback": "3-4 sentence honest assessment addressed to the candidate",
        "summary": "2-3 sentence neutral summary of who the candidate is",
        "suggestions": [{"category": " | ".join(CATEGORIES), "priority": "high|medium|low", "title": "short",
                         "detail": "specific, actionable, 1-3 sentences", "original": "exact quote from resume or empty",
                         "rewrite": "improved wording or empty", "skills": ["skills referenced"]}],
    }
    return (f"COMPUTED FACTS (authoritative):\n{json.dumps(facts, indent=1)}\n\nJOB DESCRIPTION:\n\"\"\"{job_text[:5000]}\"\"\"\n\n"
            f"RESUME TEXT:\n\"\"\"{resume_text[:9000]}\"\"\"\n\n"
            f"Write 6-10 suggestions, covering: skills to highlight, missing skills, missing keywords, project "
            f"descriptions, resume wording (include at least two original->rewrite pairs quoting real resume lines), "
            f"and sections needing improvement. Return JSON with this shape:\n{json.dumps(schema, indent=1)}")


def _validate(data: dict, resume: dict, comp: dict, issues: dict, resume_text: str) -> tuple[list[dict], str, str]:
    have = {s.lower() for s in resume["skills"]}
    gap = {s.lower() for s in comp["required"]["missing"] + comp["preferred"]["missing"] + issues["missing_keywords"]}
    out, seen = [], set()
    low_text = re.sub(r"\s+", " ", resume_text.lower())
    for s in data.get("suggestions") or []:
        if not isinstance(s, dict):
            continue
        cat = str(s.get("category", "")).strip()
        cat = next((c for c in CATEGORIES if c.lower() == cat.lower()), None)
        title, detail = str(s.get("title", "")).strip(), str(s.get("detail", "")).strip()
        if not cat or not title or not detail:
            continue
        refs = [str(x).strip().lower() for x in (s.get("skills") or []) if str(x).strip()]
        if cat == "Skills to Highlight" and refs and not all(r in have or r in low_text for r in refs):
            continue  # cannot highlight what the resume does not contain
        if cat in ("Missing Skills", "Missing Keywords") and refs and not any(r in gap for r in refs):
            continue  # must be tied to a computed gap
        original = str(s.get("original", "")).strip()
        if original and re.sub(r"\s+", " ", original.lower())[:60] not in low_text:
            original, s["rewrite"] = "", ""  # quote is not in the resume -> drop the rewrite pair
        key = title.lower()
        if key in seen:
            continue
        seen.add(key)
        prio = str(s.get("priority", "medium")).lower()
        out.append({"category": cat, "title": title[:110], "detail": detail[:600],
                    "priority": prio if prio in PRIORITY_ORDER else "medium", "original": original[:300],
                    "rewrite": str(s.get("rewrite", "")).strip()[:400], "source": "ai"})
    return out, str(data.get("overall_feedback", "")).strip(), str(data.get("summary", "")).strip()


def generate(resume: dict, job: dict, comp: dict, resume_text: str, job_text: str,
             client: LLMClient | None) -> dict:
    issues = find_issues(resume, job, comp, resume_text)
    rules = rule_based(resume, job, comp, issues)
    warning, overall, summary, ai = None, "", "", []
    if client is not None:
        try:
            data = client.generate_json(SYSTEM, _prompt(resume, job, comp, issues, resume_text, job_text))
            ai, overall, summary = _validate(data, resume, comp, issues, resume_text)
        except LLMError as exc:
            warning = f"AI suggestions unavailable ({exc}). Showing rule-based suggestions."
    # guarantee coverage: any category with a code-detected issue but no AI card gets the rule-based one
    have_cats = {s["category"] for s in ai}
    merged = list(ai) + [r for r in rules if r["category"] not in have_cats]
    merged.sort(key=lambda s: (PRIORITY_ORDER[s["priority"]], CATEGORIES.index(s["category"])))
    return {
        "suggestions": merged,
        "overall_feedback": overall or ((comp.get("contextual") or {}).get("verdict")
                                        or overall_rule_feedback(resume, job, comp, issues)),
        "ai_summary": summary, "issues": issues, "warning": warning,
        "ai_used": bool(ai),
    }

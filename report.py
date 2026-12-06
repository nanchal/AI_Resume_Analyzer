"""Markdown export of an analysis result."""
from __future__ import annotations

from datetime import date


def to_markdown(res: dict) -> str:
    r, j, c, s = res["resume"], res["job"], res["comparison"], res["suggestions"]
    L = [f"# Resume Analysis Report", f"_Generated {date.today():%d %b %Y} - engine: {res['engine']}_", "",
         f"## Match score: {c['score']:.0f}/100 - {c['label']}", f"Target role: **{j['title']}**", "",
         s["overall_feedback"], "", "### Score breakdown", "| Component | Weight | Score | Detail |", "|---|---|---|---|"]
    for b in c["breakdown"]:
        if b["applicable"]:
            L.append(f"| {b['label']} | {b['weight']:.0f} | {b['points']:.1f} | {b['note']} |")
    b = c.get("blend", {})
    if b.get("mode") == "blended":
        L += ["", f"**Final score = {b['w_rules']:.0%} rule-based ({b['rules']:.0f}) + {b['w_contextual']:.0%} AI contextual ({b['contextual']:.0f})**"]
    ctx = c.get("contextual")
    if ctx:
        L += ["", "## AI contextual analysis", ctx["verdict"], "", "| Requirement | Importance | Coverage | Evidence from resume |", "|---|---|---|---|"]
        for rq in ctx["requirements"]:
            L.append(f"| {rq['requirement']} | {rq['importance']} | {rq['coverage']} | {rq['evidence'] or '-'} |")
        L += ["", "Ratings (0-5): " + ", ".join(f"{k.replace('_', ' ')} {v['score']}" for k, v in ctx["ratings"].items()),
              "", "Strengths: " + "; ".join(ctx["strengths"]), "", "Concerns: " + "; ".join(ctx["concerns"])]
    L += ["", "## Skills comparison",
          f"- **Matching required:** {', '.join(c['required']['matched']) or '-'}",
          f"- **Related (partial credit):** {', '.join(x['required'] + ' ~ ' + x['candidate_has'] for x in c['required']['related']) or '-'}",
          f"- **Missing required:** {', '.join(c['required']['missing']) or '-'}",
          f"- **Matching preferred:** {', '.join(c['preferred']['matched']) or '-'}",
          f"- **Missing preferred:** {', '.join(c['preferred']['missing']) or '-'}",
          f"- **Missing keywords:** {', '.join(c['keywords']['missing']) or '-'}", "",
          "## Candidate profile", f"- Name: {r['name'] or '-'}", f"- Email: {r['email'] or '-'}  Phone: {r['phone'] or '-'}",
          f"- Experience: {r['total_experience_years']:g} years", f"- Skills: {', '.join(r['skills'])}", ""]
    L.append("## Improvement suggestions")
    for x in s["suggestions"]:
        L.append(f"### [{x['priority'].upper()}] {x['title']}  _({x['category']})_")
        L.append(x["detail"])
        if x["original"]:
            L += [f"- Before: {x['original']}", f"- After: {x['rewrite']}"]
        L.append("")
    return "\n".join(L)

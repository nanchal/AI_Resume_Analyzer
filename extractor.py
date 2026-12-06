"""Structured extraction of resumes and job descriptions.

Two engines produce the *same* schema:
  * NLP engine  - taxonomy + regex + heuristics (always available, deterministic)
  * LLM engine  - Gemini / GPT JSON extraction, validated against the source text and
                  merged with the NLP result so hallucinated skills never get through.
"""
from __future__ import annotations

import re
from collections import Counter

from . import skills_db as sk
from .llm import LLMClient, LLMError
from .textutil import (ACTION_VERBS, GENERIC_KEYWORDS, STOPWORDS, date_ranges, phrase_in, stem,
                       stem_string, tokens, years_from_ranges)

EDU_LEVELS = {  # rank used for comparison
    "phd": 5, "master": 4, "bachelor": 3, "diploma": 2, "high school": 1, "none": 0,
}
_LEVEL_PATTERNS = [
    ("phd", r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctoral\b"),
    ("master", r"\bm\.?\s?tech\b|\bm\.?\s?sc\b|\bm\.?\s?e\b(?=\.|\s|,)|\bmba\b|\bmca\b|\bm\.?\s?s\b(?=\.|\s|,)|\bmaster'?s?\b|\bpost\s?graduate\b|\bm\.?\s?a\b(?=\.|\s|,)"),
    ("bachelor", r"\bb\.?\s?tech\b|\bb\.?\s?e\b(?=\.|\s|,)|\bb\.?\s?sc\b|\bbca\b|\bb\.?\s?com\b|\bbba\b|\bbachelor'?s?\b|\bundergraduate\b|\bb\.?\s?a\b(?=\.|\s|,)|\bgraduate degree\b|\bdegree in\b"),
    ("diploma", r"\bdiploma\b|\bpolytechnic\b"),
    ("high school", r"\b12th\b|\bxii\b|\b10th\b|\bhigh school\b|\bsecondary school\b|\bintermediate\b|\bhsc\b|\bssc\b"),
]

SECTION_ALIASES = {
    "summary": ["summary", "professional summary", "career summary", "objective", "career objective", "profile",
                "about me", "about", "personal statement"],
    "education": ["education", "academic background", "academics", "educational qualifications",
                  "academic qualifications", "education & training", "qualifications"],
    "skills": ["skills", "technical skills", "key skills", "core competencies", "technologies", "skills & tools",
               "tools & technologies", "technical proficiencies", "skills summary", "areas of expertise"],
    "experience": ["experience", "work experience", "professional experience", "employment history",
                   "internships", "internship experience", "internship", "work history", "employment",
                   "career history", "industrial training", "training"],
    "projects": ["projects", "academic projects", "personal projects", "key projects", "project work",
                 "notable projects", "technical projects", "project experience"],
    "certifications": ["certifications", "certificates", "licenses & certifications", "licenses",
                       "courses", "certifications & courses", "training & certifications",
                       "online courses", "certification"],
    "achievements": ["achievements", "awards", "honors", "honours", "accomplishments", "awards & achievements",
                     "achievements & awards", "extracurricular", "extracurricular activities",
                     "positions of responsibility", "leadership", "activities", "co-curricular activities"],
}
_HEAD_LOOKUP = {a: k for k, v in SECTION_ALIASES.items() for a in v}

BULLET_RE = re.compile(r"^\s*(?:[•●▪■◦○\-–—*·►➢✓]|o(?=\s))\s*")
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?<![\d/])(?:\+\d{1,3}[\s.-]?)?\(?\d{3,5}\)?(?:[\s.-]?\d{2,5}){2,3}(?![\d/])")
LINK_RE = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com|gitlab\.com|behance\.net|kaggle\.com)"
                     r"/\s?[\w\-./%\s]{2,60}?(?=\s*(?:\||,|;|$|\n))", re.I)
GRADE_RE = re.compile(r"(?:cgpa|gpa|percentage|percent|marks|score)\s*[:\-]?\s*([\d.]+\s*(?:%|/\s*\d+)?)", re.I)


def edu_level_of(text: str) -> str:
    t = text.lower()
    best, rank = "none", 0
    for lvl, pat in _LEVEL_PATTERNS:
        if re.search(pat, t) and EDU_LEVELS[lvl] > rank:
            best, rank = lvl, EDU_LEVELS[lvl]
    return best


def dedupe(items, key=lambda x: str(x).lower()):
    seen, out = set(), []
    for it in items:
        k = key(it)
        if k and k not in seen:
            seen.add(k)
            out.append(it)
    return out


# ============================================================== resume (NLP)
def split_sections(text: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {"header": []}
    cur = "header"
    for line in text.splitlines():
        stripped = line.strip()
        key = re.sub(r"[:\-–_•*#|]+$", "", stripped).strip().lower()
        key = re.sub(r"^[•*#\-–\s]+", "", key)
        if stripped and len(stripped) <= 45 and key in _HEAD_LOOKUP:
            cur = _HEAD_LOOKUP[key]
            sections.setdefault(cur, [])
            continue
        sections.setdefault(cur, []).append(line)
    return sections


_ORG_SPLIT = re.compile(r"\s*[|@]\s*|\s+[-–—]\s+|,\s*(?=[A-Z])")


def _is_header_line(line: str, first_in_section: bool) -> bool:
    raw = line.strip()
    if not raw:
        return False
    body = BULLET_RE.sub("", raw).strip()
    if not body:
        return False
    sub_bullet = bool(re.match(r"^\s*(?:o|◦|○|-|–|—)\s", raw)) and not first_in_section
    if sub_bullet:
        return False
    if re.match(r"^(?:responsibilit|skills? learn|duration|tech(?:nologies)?|tools?|description|stack)", body, re.I):
        return False
    has_range = bool(date_ranges(body)) or bool(re.search(r"\b(?:19|20)\d{2}\b", body) and "|" in body)
    if has_range or ("|" in body and len(body) < 120):
        return True
    first = body.split()[0].lower().strip(",.:") if body.split() else ""
    return (len(body) < 70 and not body.endswith(".") and body[0].isupper()
            and first not in ACTION_VERBS and len(body.split()) <= 10)


def split_entries(lines: list[str], keep_title: bool = False) -> list[dict]:
    entries: list[dict] = []
    cur: dict | None = None
    for line in lines:
        if not line.strip():
            continue
        if _is_header_line(line, cur is None):
            cur = {"header": BULLET_RE.sub("", line).strip(), "body": []}
            entries.append(cur)
        elif cur is None:
            cur = {"header": BULLET_RE.sub("", line).strip(), "body": []}
            entries.append(cur)
        else:
            cur["body"].append(BULLET_RE.sub("", line).strip())
    out = []
    for e in entries:
        header = e["header"]
        rng = date_ranges(header + " " + " ".join(e["body"][:1]))
        period = ""
        m = re.search(r"((?:[A-Za-z]{3,9}\.?\s+)?(?:19|20)\d{2}\s*(?:-|–|—|to)\s*(?:(?:[A-Za-z]{3,9}\.?\s+)?(?:19|20)\d{2}|present|current|today|now))",
                      header + " " + " ".join(e["body"][:1]), re.I)
        if m:
            period = m.group(1).strip()
        dur = re.search(r"duration\s*:\s*([^|]+)", header + " " + " ".join(e["body"][:1]), re.I)
        parts = [p.strip() for p in _ORG_SPLIT.split(header) if p.strip()]
        title = parts[0] if parts else header
        org = parts[1] if len(parts) > 1 and not re.search(r"duration|\d{4}", parts[1], re.I) else ""
        if keep_title:
            title, org = re.sub(r"\s*\|?\s*(?:duration\s*:.*)?$", "", header, flags=re.I).strip(), ""
        out.append({"title": title[:120], "organization": org[:120],
                    "period": period or (dur.group(1).strip() if dur else ""),
                    "description": " ".join(e["body"]).strip(), "_ranges": rng})
    return out


def _bullets(lines: list[str]) -> list[str]:
    items = []
    for l in lines:
        t = BULLET_RE.sub("", l).strip()
        if len(t) > 2:
            items.append(t)
    return items


def _education_entries(lines: list[str]) -> list[dict]:
    out = []
    for l in lines:
        t = BULLET_RE.sub("", l).strip()
        if not t:
            continue
        lvl = edu_level_of(t)
        if lvl == "none" and not re.search(r"university|college|institute|school|academy|cgpa|gpa|percentage", t, re.I):
            continue
        g = GRADE_RE.search(t)
        yrs = re.findall(r"(?:19|20)\d{2}", t)
        parts = [p.strip() for p in re.split(r"\s*\|\s*", t) if p.strip()]
        head = parts[0] if parts else t
        deg_inst = [p.strip() for p in re.split(r",\s*|\s+-\s+|\s+at\s+", head, maxsplit=1)]
        out.append({
            "degree": deg_inst[0][:120],
            "institution": (deg_inst[1] if len(deg_inst) > 1 else (parts[1] if len(parts) > 1 and not GRADE_RE.search(parts[1]) else ""))[:120],
            "period": f"{yrs[0]} – {yrs[-1]}" if len(yrs) > 1 else (yrs[0] if yrs else ""),
            "grade": g.group(0).strip() if g else "",
            "level": lvl,
        })
    return out


def _guess_name(header_lines: list[str]) -> str:
    for l in header_lines[:6]:
        t = l.strip()
        if not t or EMAIL_RE.search(t) or re.search(r"\d", t) or len(t) > 45:
            continue
        w = t.split()
        if 1 < len(w) <= 4 and all(re.match(r"^[A-Za-z.'\-]+$", x) for x in w):
            return " ".join(x.capitalize() if x.isupper() else x for x in w)
    return ""


def nlp_resume(text: str) -> dict:
    sec = split_sections(text)
    header_text = "\n".join(sec["header"][:8])
    email = EMAIL_RE.search(text)
    phone = next((m.group(0).strip() for m in PHONE_RE.finditer(header_text + "\n" + text[:600])
                  if len(re.sub(r"\D", "", m.group(0))) >= 10), "")
    links = dedupe([re.sub(r"\s+", "", m.group(0)) for m in LINK_RE.finditer(text[:2500])])
    skills_text = "\n".join(sec.get("skills", []))
    skills = dedupe(sk.detect_skills(text))
    explicit = []  # skills listed explicitly in the skills section but unknown to taxonomy
    for l in sec.get("skills", []):
        for tok in re.split(r"[,;•|/]", BULLET_RE.sub("", l)):
            tok = tok.split(":", 1)[-1].strip(" .")
            if 1 < len(tok) <= 28 and len(tok.split()) <= 3 and not re.search(r"\d{4}", tok):
                explicit.append(sk.canonicalize(tok))
    all_skills = dedupe(skills + [e for e in explicit if e not in skills])

    experience = split_entries(sec.get("experience", []))
    projects = split_entries(sec.get("projects", []), keep_title=True)
    ranges = [r for e in experience for r in e["_ranges"]]
    if not ranges:
        ranges = date_ranges("\n".join(sec.get("experience", [])))
    years = years_from_ranges(ranges)
    stated = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:professional\s+|work\s+|industry\s+)?experience", text, re.I)]
    if stated:
        years = max(years, max(stated))
    edu = _education_entries(sec.get("education", []))
    level = max((e["level"] for e in edu), key=lambda l: EDU_LEVELS[l], default="none")
    if level == "none":
        level = edu_level_of(text[:3000])
    summary = " ".join(l.strip() for l in sec.get("summary", []) if l.strip())
    for e in experience + projects:
        e.pop("_ranges", None)
        e["skills"] = sk.detect_skills(" ".join([e["title"], e["description"]]))
    return {
        "name": _guess_name(sec["header"]),
        "email": email.group(0) if email else "",
        "phone": phone,
        "links": links,
        "summary": summary[:800],
        "education": edu,
        "skills": all_skills,
        "experience": experience,
        "projects": projects,
        "certifications": _bullets(sec.get("certifications", []))[:15],
        "achievements": _bullets(sec.get("achievements", []))[:15],
        "total_experience_years": years,
        "highest_education_level": level,
        "sections_found": [k for k in SECTION_ALIASES if sec.get(k) and any(x.strip() for x in sec[k])],
        "engine": "nlp",
    }


# =================================================================== JD (NLP)
_JD_HEADS = [
    ("responsibilities", r"responsibilit|what you(?:'ll| will) do|duties|your role|key tasks|the role involves|job description|role overview|you will"),
    ("preferred", r"preferred|nice to have|good to have|bonus|desirable|added advantage|plus points?|would be a plus"),
    ("required", r"requirement|qualification|required|must have|what we(?:'re| are) looking for|who you are|skills|eligibility|you have|you bring|about you|candidate profile"),
]
_PREF_INLINE = re.compile(r"preferred|nice to have|good to have|bonus|desirable|added advantage|a plus|is a plus|are a plus|would be (?:an? )?(?:plus|advantage)|familiarity with|exposure to", re.I)


def _jd_sections(text: str):
    cur = "about"
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        low = line.lower().rstrip(":")
        is_head = (len(line) <= 60 and (line.endswith(":") or line.isupper() or len(line.split()) <= 5)
                   and not BULLET_RE.match(line) and not line.endswith("."))
        if is_head:
            for name, pat in _JD_HEADS:
                if re.search(pat, low):
                    cur = name
                    break
            else:
                if re.search(r"about|who we are|company|benefit|perks|we offer|why join", low):
                    cur = "about"
            if cur != "about" or re.search(r"about|who we are|company|benefit|perks|we offer|why join", low):
                continue
        yield cur, BULLET_RE.sub("", line).strip()


_FILLER = set("""collect collecting build building apply applying identify identifying large interactive techniques
hands-on hands such tools proficiency related field degree good understanding find findings insights trends
create creating develop developing ensure ensuring provide providing perform performing maintain maintaining
count microsoft exposure version internships internship computer science engineering analyst collaborate help helping like need needs make making take taking within across various multiple key""".split())


def _top_keywords(text: str, skills: list[str], limit: int = 20) -> list[str]:
    """Domain terms: frequent non-generic words (and repeated bigrams) that are not already skills."""
    toks = [t.lower() for t in re.findall(r"[A-Za-z][A-Za-z+#\-]*", sk.mask_skills(text))]
    skill_words = {stem(w) for s in skills for w in re.findall(r"[A-Za-z0-9+#]+", s)}
    bad = STOPWORDS | GENERIC_KEYWORDS | _FILLER

    def ok(t):
        st = stem(t)
        return (len(t) > 3 and t not in bad and st not in skill_words
                and not any(len(w) >= 5 and (st.startswith(w[:6]) or w.startswith(st[:6])) for w in skill_words))
    clean = [t if ok(t) else None for t in toks]
    uni, first = Counter(), {}
    for i, t in enumerate(clean):
        if t:
            uni[t] += 1
            first.setdefault(t, i)
    bi = Counter(f"{a} {b}" for a, b in zip(clean, clean[1:]) if a and b)
    out = [p for p, c in bi.most_common() if c >= 2]
    ranked = sorted(uni, key=lambda w: (-uni[w], first[w]))
    seen = {stem(w) for p in out for w in p.split()}
    for w in ranked:  # one form per word family (analyze / analyzing)
        if stem(w) not in seen:
            seen.add(stem(w))
            out.append(w)
    return out[:limit]


def nlp_job(text: str) -> dict:
    req, pref, resp, quals = [], [], [], []
    for sec, line in _jd_sections(text):
        found = sk.detect_skills(line)
        is_pref = sec == "preferred" or bool(_PREF_INLINE.search(line))
        for s in found:
            (pref if is_pref else req).append(s)
        if sec == "responsibilities" and len(line) > 12:
            resp.append(line)
        elif sec in ("required", "preferred") and len(line) > 12 and re.search(
                r"degree|bachelor|master|b\.?tech|graduate|years|experience|certif|diploma|proficien|knowledge|understanding|ability",
                line, re.I):
            quals.append(line)
    req = dedupe(req)
    pref = [s for s in dedupe(pref) if s not in req]
    if not req and not pref:
        req = dedupe(sk.detect_skills(text))
    yrs = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:\+|plus)?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)", text, re.I)]
    exp_ctx = [float(m.group(1)) for m in re.finditer(
        r"(\d+(?:\.\d+)?)\s*(?:\+|plus)?\s*(?:-\s*\d+\s*)?(?:years?|yrs?)[^.\n]{0,40}experience|experience[^.\n]{0,25}?(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", text, re.I)
        if m.group(1)] or yrs
    min_years = min(exp_ctx) if exp_ctx else 0.0
    if re.search(r"\bfresher|freshers|entry[- ]level|no experience required|recent graduate", text, re.I) and not exp_ctx:
        min_years = 0.0
    title = ""
    m = re.search(r"(?:looking for|seeking|hiring|searching for|need)\s+(?:an?\s+|the\s+)?(?:motivated\s+|talented\s+|passionate\s+|skilled\s+|experienced\s+|analytical\s+|highly\s+\w+\s+)*([A-Z][\w/&+ -]{3,50}?)(?:\s+to\s+|\s+who\s+|\s+with\s+|[.,\n])", text)
    if m:
        title = m.group(1).strip()
    if not title:
        first = next((l.strip() for l in text.splitlines() if l.strip()), "")
        if len(first.split()) <= 8 and not re.match(r"about|we |need|join|looking", first, re.I):
            title = first.rstrip(":")
    title = re.split(r"\s+(?:for|at|in|on|within|to|who|with|of our|\()", title)[0].strip(" -–:,")
    if not title:
        t = re.search(r"\b((?:Senior |Junior |Lead )?(?:Data|Software|Machine Learning|ML|AI|Web|Backend|Frontend|Full[- ]?Stack|DevOps|Cloud|Business|Product|QA|Mobile)\s+(?:Analyst|Engineer|Scientist|Developer|Intern|Architect|Manager))\b", text, re.I)
        title = t.group(1) if t else "Target Role"
    kw = dedupe(req + pref + _top_keywords(text, req + pref, 12))[:32]
    return {
        "title": title[:80],
        "summary": "",
        "required_skills": req,
        "preferred_skills": pref,
        "qualifications": dedupe(quals)[:10],
        "min_years_experience": min_years,
        "education_level": edu_level_of(text),
        "responsibilities": dedupe(resp)[:12],
        "keywords": kw,
        "engine": "nlp",
    }


# ================================================================== LLM layer
SYSTEM = ("You are a meticulous resume and job-description parser. Extract ONLY information that is "
          "explicitly present in the supplied text. Never invent, infer or embellish. Use empty strings or "
          "empty arrays when information is missing. Output a single valid JSON object and nothing else.")

RESUME_SCHEMA = """{
 "name": "", "email": "", "phone": "", "links": ["..."],
 "summary": "2-3 sentence factual summary of the candidate written from the resume",
 "education": [{"degree": "", "institution": "", "period": "", "grade": ""}],
 "skills": ["every technical or professional skill explicitly mentioned"],
 "experience": [{"title": "", "organization": "", "period": "", "description": "bullet points joined with '; '"}],
 "projects": [{"title": "", "description": "", "technologies": ["..."]}],
 "certifications": ["..."], "achievements": ["..."]
}"""

JOB_SCHEMA = """{
 "title": "job title", "summary": "one sentence summary of the role",
 "required_skills": ["skills the posting clearly requires"],
 "preferred_skills": ["skills described as preferred / nice-to-have / bonus"],
 "qualifications": ["degree, certification and other qualification requirements"],
 "min_years_experience": 0,
 "education_level": "none|high school|diploma|bachelor|master|phd",
 "responsibilities": ["..."],
 "keywords": ["15-25 important domain keywords/phrases that appear verbatim in the text"]
}"""


def _list(v) -> list:
    return v if isinstance(v, list) else ([] if v in (None, "") else [v])


def _s(v) -> str:
    return str(v).strip() if v is not None else ""


def llm_resume(text: str, client: LLMClient) -> dict:
    data = client.generate_json(SYSTEM, f"Extract this resume into JSON with exactly this schema:\n{RESUME_SCHEMA}\n\nRESUME TEXT:\n\"\"\"\n{text[:14000]}\n\"\"\"")
    return data


def llm_job(text: str, client: LLMClient) -> dict:
    return client.generate_json(SYSTEM, f"Extract this job description into JSON with exactly this schema:\n{JOB_SCHEMA}\n\nJOB DESCRIPTION:\n\"\"\"\n{text[:10000]}\n\"\"\"")


def _grounded(skill: str, stemmed_text: str, raw_text: str) -> bool:
    return phrase_in(skill, stemmed_text) or skill.lower() in raw_text.lower()


def _merge_entries(llm_entries: list[dict], nlp_entries: list[dict]) -> list[dict]:
    """Enrich each LLM entry with skills/text from the NLP entry describing the same item."""
    for e in llm_entries:
        if not e["title"]:
            e["title"] = e["organization"] or "Untitled"
        names = [n.lower() for n in (e["title"], e["organization"]) if len(n) > 2]
        for n in nlp_entries:
            hay = (n["title"] + " " + n.get("organization", "")).lower()
            if any(nm in hay or (hay.strip() and hay.split(" - ")[0].strip() in nm) for nm in names):
                e["skills"] = dedupe(e["skills"] + n.get("skills", []))
                if len(n.get("description", "")) > len(e["description"]):
                    e["description"] = n["description"]
                e["period"] = e["period"] or n.get("period", "")
                break
    return llm_entries


def extract_resume(text: str, client: LLMClient | None = None) -> tuple[dict, str | None]:
    """Return (profile, warning). Falls back to NLP if the LLM fails."""
    base = nlp_resume(text)
    if client is None:
        return base, None
    try:
        d = llm_resume(text, client)
    except LLMError as exc:
        return base, f"AI extraction failed ({exc}). Used NLP extraction instead."
    st = stem_string(text)
    llm_sk = [sk.canonicalize_loose(_s(x)) for x in _list(d.get("skills")) if _s(x)]
    for p in _list(d.get("projects")):
        if isinstance(p, dict):
            llm_sk += [sk.canonicalize_loose(_s(x)) for x in _list(p.get("technologies")) if _s(x)]
    llm_sk = [s for s in llm_sk if len(s) < 40 and _grounded(s, st, text)]
    skills = dedupe(base["skills"] + llm_sk)

    def entries(key, fallback):
        out = []
        for e in _list(d.get(key)):
            if isinstance(e, dict) and (_s(e.get("title")) or _s(e.get("description"))):
                desc = _s(e.get("description"))
                tech = [sk.canonicalize(_s(x)) for x in _list(e.get("technologies")) if _s(x)]
                out.append({"title": _s(e.get("title")), "organization": _s(e.get("organization")),
                            "period": _s(e.get("period")), "description": desc,
                            "skills": dedupe(sk.detect_skills(_s(e.get("title")) + " " + desc) + tech)})
        return _merge_entries(out, fallback) if out else fallback

    experience = entries("experience", base["experience"])
    projects = entries("projects", base["projects"])
    edu = []
    for e in _list(d.get("education")):
        if isinstance(e, dict) and (_s(e.get("degree")) or _s(e.get("institution"))):
            line = " ".join(_s(e.get(k)) for k in ("degree", "institution"))
            edu.append({"degree": _s(e.get("degree")), "institution": _s(e.get("institution")),
                        "period": _s(e.get("period")), "grade": _s(e.get("grade")), "level": edu_level_of(line)})
    edu = edu or base["education"]
    level = max([e["level"] for e in edu] + [base["highest_education_level"]], key=lambda l: EDU_LEVELS[l])
    ranges = date_ranges(" ".join(e["period"] + " " + e["description"][:60] for e in experience))
    years = max(years_from_ranges(ranges), base["total_experience_years"])
    prof = {
        "name": _s(d.get("name")) or base["name"],
        "email": base["email"] or _s(d.get("email")),
        "phone": base["phone"] or _s(d.get("phone")),
        "links": dedupe(base["links"] + [_s(x) for x in _list(d.get("links")) if _s(x)])[:6],
        "summary": _s(d.get("summary")) or base["summary"],
        "education": edu, "skills": skills, "experience": experience, "projects": projects,
        "certifications": dedupe([_s(x) for x in _list(d.get("certifications")) if _s(x)]) or base["certifications"],
        "achievements": dedupe([_s(x) for x in _list(d.get("achievements")) if _s(x)]) or base["achievements"],
        "total_experience_years": years, "highest_education_level": level,
        "sections_found": base["sections_found"], "engine": "llm",
    }
    return prof, None


def extract_job(text: str, client: LLMClient | None = None) -> tuple[dict, str | None]:
    base = nlp_job(text)
    if client is None:
        return base, None
    try:
        d = llm_job(text, client)
    except LLMError as exc:
        return base, f"AI job analysis failed ({exc}). Used NLP analysis instead."
    st = stem_string(text)
    req = [sk.canonicalize_loose(_s(x)) for x in _list(d.get("required_skills")) if _s(x)]
    pref = [sk.canonicalize_loose(_s(x)) for x in _list(d.get("preferred_skills")) if _s(x)]
    req = [s for s in dedupe(req) if _grounded(s, st, text) and len(s) < 40]
    pref = [s for s in dedupe(pref) if _grounded(s, st, text) and s not in req and len(s) < 40]
    # taxonomy skills the NLP pass found that the LLM missed (keep their classification)
    for s in base["required_skills"]:
        if s not in req and s not in pref:
            req.append(s)
    for s in base["preferred_skills"]:
        if s not in req and s not in pref:
            pref.append(s)
    kws = [_s(x) for x in _list(d.get("keywords")) if _s(x)]
    skill_names = {x.lower() for x in req + pref}
    taxonomy = set(sk.category_of())
    kws = [k for k in kws if phrase_in(k, st) and sk.canonicalize(k).lower() not in skill_names
           and sk.canonicalize(k) not in taxonomy]
    kws = dedupe(kws + [k for k in base["keywords"] if k not in base["required_skills"] + base["preferred_skills"]])
    try:
        yrs = float(d.get("min_years_experience") or 0)
    except (TypeError, ValueError):
        yrs = 0.0
    lvl = _s(d.get("education_level")).lower()
    lvl = lvl if lvl in EDU_LEVELS else base["education_level"]
    return {
        "title": _s(d.get("title")) or base["title"],
        "summary": _s(d.get("summary")),
        "required_skills": req, "preferred_skills": pref,
        "qualifications": dedupe([_s(x) for x in _list(d.get("qualifications")) if _s(x)])[:10] or base["qualifications"],
        "min_years_experience": yrs if yrs else base["min_years_experience"],
        "education_level": lvl if lvl != "none" else base["education_level"],
        "responsibilities": dedupe([_s(x) for x in _list(d.get("responsibilities")) if _s(x)])[:12] or base["responsibilities"],
        "keywords": dedupe(req + pref + kws)[:35], "engine": "llm",
    }, None

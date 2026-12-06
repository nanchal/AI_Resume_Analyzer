# AI Resume Analyzer using Generative AI

Upload a resume (PDF/DOCX), paste or upload a job description, and get an explainable match score,
a skill-gap comparison and personalised improvement suggestions. Built with Python, Streamlit,
Gemini / GPT and classic NLP (TF-IDF, stemming, skill taxonomy).

## Quick start (Windows / macOS / Linux)

```bash
cd resume_analyzer
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # optional: add GEMINI_API_KEY or OPENAI_API_KEY
streamlit run app.py
```

Open http://localhost:8501. Requires Python 3.10+.

**API key:** put it in `.env` or paste it into the sidebar. A free Gemini key is available from
Google AI Studio. With no key choose **NLP only** in the sidebar: everything still works offline
(rule-based extraction and suggestions); the Gemini/GPT engines add better extraction, a written summary,
and personalised rewrites.

**Gemini notes:** the default model is `gemini-3.5-flash`. If a model is retired (404) or its free quota is used
up (429), the app automatically tries other Gemini models, and if all fail it falls back to NLP mode with a warning.
You can change the model in the sidebar or via `GEMINI_MODEL`. **OpenAI** needs billing credit on the account.
Keep your keys in `.env` only (never in `.env.example`); `.env` is not shared anywhere.

Click *Use the sample resume* and *Load sample job description* to try it instantly.

## Features (mapped to the project card)

| Card requirement | Where |
|---|---|
| PDF/DOCX text extraction | `core/parser.py` (pypdf, python-docx incl. tables; TXT also accepted) |
| JD as text or uploaded document | tabs in the app; PDF/DOCX/TXT |
| Resume analysis: name/contact, education, skills, projects, certifications, experience, achievements | `core/extractor.py` (NLP engine + LLM engine) |
| JD analysis: required/preferred skills, qualifications, experience, keywords, responsibilities | `core/extractor.py` |
| Comparison: matching/missing skills, relevant experience & projects, missing keywords | `core/scoring.py`, "Skill comparison" tab |
| Match score | `core/scoring.py` + `core/contextual.py` (see below) |
| AI suggestions: skills to highlight, sections, project wording, keywords, resume wording | `core/suggestions.py`, "Suggestions" tab |
| Output: summary, skills, education/experience, score, suggestions, overall feedback, extracted text | results tabs + expander + downloadable `.md` report |

## How the score is calculated (answers the card's open question)

The final score blends two independent, explainable halves. Both are shown in the app and in the report.

**Final score = 60% rule-based match + 40% AI contextual evaluation** (100% rule-based when no AI is used or the AI call fails).

### 1. Rule-based match (deterministic, no LLM in the maths)

| Component | Weight | Measure |
|---|---|---|
| Required skills | 35 | share demonstrated: exact/implied (PostgreSQL→SQL) = 1.0, related alternative (Tableau≈Power BI) = 0.5 |
| Preferred skills | 10 | same rule |
| Keyword coverage | 15 | share of key JD terms found in the resume (stemmed phrase match) |
| Text similarity | 10 | TF-IDF cosine similarity, 0.30 or more = full marks |
| Experience | 15 (10 if no years required) | years found vs required (40%) + relevance of roles (60%) |
| Projects | 10 (15 if no years required) | skill/keyword overlap of the best two projects |
| Education | 5 | highest degree level vs requested level |

Components that do not apply are dropped and the rest re-normalised.

### 2. AI contextual evaluation (Gemini reads the real resume and job description)

Keyword matching cannot tell that "built an automated email alert tracker" supports a workflow-automation
requirement. So Gemini is given the **raw resume and raw job description** and must:

1. List the 8-14 most important requirements of *this* job (skills, experience, education, responsibilities, domain)
   and mark each **strong / partial / none** coverage, **quoting the resume** as evidence.
2. Re-check skills the keyword scan could not find literally (e.g. "Data Cleaning") and say whether they are
   demonstrated in context, again with a quote.
3. Rate four dimensions on a fixed 0-5 rubric: experience relevance, project relevance, responsibility alignment, seniority fit.
4. Name transferable skills, strengths and concerns.

The model never produces the score. Code does, from the *validated* answers:
`contextual score = 100 × (0.55 × weighted requirement coverage + 0.45 × average rating / 5)`
(must-have requirements weigh 2, nice-to-have 1; strong = 1.0, partial = 0.5, none = 0).

**Anti-hallucination checks:** every strong/partial verdict needs a quote that actually exists in the resume text.
Quotes that cannot be found are discarded and the verdict becomes "none" (the UI shows how many were discarded).
Skills judged "demonstrated in context" are removed from the missing-skills list only when their quote is verified.

Bands: ≥80 Excellent, ≥65 Strong, ≥45 Moderate, otherwise Weak.

**Repeatability:** temperature is 0, and a fully successful analysis is stored in `.cache/` keyed by the exact
inputs, so re-running the same resume + job description returns the identical score (even after a restart).
LLM output can vary slightly between *new* runs, so small score differences (a few points) on re-analysis of
different phrasings are normal.

## How suggestions stay reliable and consistent

1. All **facts** (missing skills, weak bullets, thin projects, missing sections…) are computed by code.
2. The LLM receives only those facts plus the resume/JD, runs at **temperature 0** with a JSON schema, and is
   told not to invent experience or numbers (rewrites use placeholders like `[X%]`).
3. Output is **validated**: unknown categories dropped; "highlight" skills must exist in the resume;
   "missing" skills must come from the computed gap list; quoted "before" text must appear in the resume.
4. LLM-extracted skills/keywords are **grounded** - dropped unless they literally appear in the source text.
5. Every category with a code-detected problem always gets a card (rule-based fallback), and if the API
   fails the app transparently falls back to NLP mode with a warning.
6. Results are cached per (inputs, engine), so re-running gives the same output.

## Project layout

```
app.py              Streamlit UI and workflow
ui.py               CSS, components, Plotly charts
core/parser.py      PDF / DOCX / TXT text extraction
core/skills_db.py   ~170-skill taxonomy, aliases, implied/similar skills
core/extractor.py   Resume + JD extraction (NLP and LLM engines, merged and validated)
core/scoring.py     Explainable rule-based scoring + blend with the AI score
core/contextual.py  Gemini contextual evaluation with quote verification
core/suggestions.py Findings, rule-based + LLM suggestions with validation
core/llm.py         Gemini / OpenAI REST client (temperature 0, JSON mode, retries)
core/pipeline.py    Orchestration + cache key
core/report.py      Markdown report export
samples/            Sample resume and job description
tests/              Offline unit tests (incl. mocked LLM path)
```

## Tests

```bash
python -m unittest discover -s tests
```

## Notes and limits

- Scanned/image-only PDFs have no text layer and are rejected with a clear message (no OCR).
- The skill taxonomy covers common tech/data/business skills; unknown skills listed in a "Skills" section
  are still captured, and the LLM engines catch more. Extend `core/skills_db.py` to add domains.
- The score is an *indicative* compatibility estimate, not a hiring decision.

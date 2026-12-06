"""AI Resume Analyzer - Streamlit app.   Run:  streamlit run app.py"""
from __future__ import annotations

import os
from html import escape
from pathlib import Path

import streamlit as st

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:  # python-dotenv is optional at runtime
    pass

import ui
from core import skills_db
from core.llm import DEFAULT_MODELS, LLMClient, LLMError
from core.parser import ParseError, extract_text
from core.pipeline import analyze, cache_key, cache_load, cache_save
from core.report import to_markdown

ROOT = Path(__file__).parent
st.set_page_config(page_title="AI Resume Analyzer", page_icon="📄", layout="wide")
ui.inject_css()

ENGINES = ["Gemini", "OpenAI (GPT)", "NLP only (no API key)"]


# ------------------------------------------------------------------ sidebar
def sidebar() -> LLMClient | None:
    with st.sidebar:
        st.markdown("### ⚙️ AI engine")
        has_g, has_o = bool(os.getenv("GEMINI_API_KEY")), bool(os.getenv("OPENAI_API_KEY"))
        default = 0 if has_g or not has_o else 1
        engine = st.radio("Model provider", ENGINES, index=default if (has_g or has_o) else 2,
                          help="Gemini / GPT power extraction and personalised suggestions. "
                               "NLP-only mode runs fully offline with rule-based analysis.")
        if engine.startswith("NLP"):
            st.info("Offline mode: taxonomy-based NLP extraction, deterministic scoring and rule-based suggestions.")
            return None
        st.caption("🔒 With an AI engine selected, resume and job text are sent to that provider's API. "
                   "Use NLP-only mode to keep everything on your machine.")
        prov = "gemini" if engine == "Gemini" else "openai"
        env_key = os.getenv("GEMINI_API_KEY" if prov == "gemini" else "OPENAI_API_KEY", "")
        key = st.text_input("API key", value=env_key, type="password",
                            help="Stored only in this browser session. You can also set it in a .env file.")
        model = st.text_input("Model", value=os.getenv(f"{prov.upper()}_MODEL", DEFAULT_MODELS[prov]))
        if not key:
            st.warning("Enter an API key, or switch to NLP-only mode.")
            return None
        try:
            client = LLMClient(prov, key, model)
        except (ValueError, LLMError) as exc:
            st.error(str(exc))
            return None
        if st.button("Test connection", width="stretch"):
            try:
                client.ping()
                st.success("Connected ✔")
            except LLMError as exc:
                st.error(str(exc))
        return client


def explain_box() -> None:
    with st.sidebar.expander("How the match score works"):
        st.markdown(
            "The score is **deterministic** (no LLM involved):\n\n"
            "- Required skills **35**\n- Preferred skills **10**\n- Keyword coverage **15**\n"
            "- Text similarity (TF-IDF) **10**\n- Experience **15** (or 10)\n- Projects **10** (or 15)\n- Education **5**\n\n"
            "Inapplicable parts are dropped and weights re-normalised. Same inputs → same score. "
            "Exact skill = 1.0, implied (PostgreSQL→SQL) = 1.0, related alternative (Tableau~Power BI) = 0.5.")


# --------------------------------------------------------------------- input
def read_upload(f, label: str) -> str | None:
    try:
        return extract_text(f.name, f.getvalue())
    except ParseError as exc:
        st.error(f"{label}: {exc}")
    except Exception as exc:  # noqa: BLE001 - never crash the UI on a bad file
        st.error(f"{label}: unexpected error while reading the file ({exc}).")
    return None


def input_section():
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown('<div class="sec" style="margin-top:0">📤 Upload Resume</div>', unsafe_allow_html=True)
        resume_file = st.file_uploader("Resume (PDF or DOCX)", type=["pdf", "docx"], key="resume_file")
        use_sample = st.checkbox("Use the sample resume instead", value=False)
    with c2:
        st.markdown('<div class="sec" style="margin-top:0">💼 Job Description</div>', unsafe_allow_html=True)
        tab_paste, tab_up = st.tabs(["Paste text", "Upload document"])
        with tab_paste:
            if st.button("Load sample job description", key="load_jd"):
                st.session_state["jd_text"] = (ROOT / "samples" / "sample_job_description.txt").read_text(encoding="utf8")
            jd_text = st.text_area("Paste the job description", key="jd_text", height=190,
                                   placeholder="About the role, responsibilities, requirements…",
                                   label_visibility="collapsed")
        with tab_up:
            jd_file = st.file_uploader("Job description (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"], key="jd_file")
    return resume_file, use_sample, jd_text, jd_file


# ------------------------------------------------------------------- results
def show_results(res: dict) -> None:
    r, j, c, s = res["resume"], res["job"], res["comparison"], res["suggestions"]
    for w in res["warnings"]:
        st.warning(w)

    covered_ctx = {x["skill"].lower() for x in (c.get("contextual") or {}).get("covered_skills", [])}
    req_missing = [m for m in c["required"]["missing"] if m.lower() not in covered_ctx]
    pref_missing = [m for m in c["preferred"]["missing"] if m.lower() not in covered_ctx]

    st.markdown('<div class="sec">📊 Match Result</div>', unsafe_allow_html=True)
    g, t = st.columns([1, 1.5], gap="large")
    with g:
        st.plotly_chart(ui.gauge(c["score"], c["color"]), width="stretch", config={"displayModeBar": False})
        st.markdown(f'<div style="text-align:center;margin-top:-1rem"><span class="pill info" style="font-size:.95rem">'
                    f'{escape(c["label"])}</span></div>', unsafe_allow_html=True)
    with t:
        st.markdown(f"**Target role:** {escape(j['title'])}  ·  **Candidate:** {escape(r['name'] or 'Not detected')}")
        st.markdown(f'<div class="feedback">{escape(s["overall_feedback"]).replace("**", "")}</div>', unsafe_allow_html=True)
        if s.get("ai_summary"):
            st.caption("AI profile summary: " + s["ai_summary"])
        k = st.columns(4)
        vals = [(f'{len(c["required"]["matched"])}/{len(j["required_skills"])}', "Required skills matched", ui.GREEN),
                (str(len(req_missing)), "Required skills missing", ui.RED),
                (f'{len(c["keywords"]["found"])}/{len(c["keywords"]["found"]) + len([x for x in c["keywords"]["missing"] if x not in c["required"]["missing"] and x not in c["preferred"]["missing"]])}', "Keywords found", ui.ACCENT),
                (f'{r["total_experience_years"]:g} yrs', "Experience detected", ui.AMBER)]
        for col, (v, l, colr) in zip(k, vals):
            col.markdown(ui.kpi(v, l, colr), unsafe_allow_html=True)
        st.markdown('<div style="margin-top:.8rem"><b>How the final score is made</b></div>' + ui.blend_bars(c["blend"]),
                    unsafe_allow_html=True)
    tabs = st.tabs(["🧮 Score breakdown", "🧠 AI contextual analysis", "⚖️ Skill comparison", "👤 Resume profile", "📋 Job requirements", "💡 Suggestions"])

    with tabs[0]:
        st.caption("Rule-based half of the score: every point is a measurable comparison (no LLM). It is combined with the AI contextual evaluation shown on the next tab.")
        st.plotly_chart(ui.breakdown_chart(c["breakdown"]), width="stretch", config={"displayModeBar": False})
        for b in c["breakdown"]:
            if b["applicable"]:
                st.markdown(f"**{b['label']}** - {b['points']:.1f} / {b['weight']:.0f} pts &nbsp;·&nbsp; <span style='color:#8B93A7'>{escape(b['note'])}</span>",
                            unsafe_allow_html=True)
            else:
                st.markdown(f"<span style='color:#6B7389'>{b['label']} - not applicable to this job</span>", unsafe_allow_html=True)

    with tabs[1]:
        ctx = c.get("contextual")
        if not ctx:
            st.info("Contextual AI analysis was not run (NLP-only mode, or the AI call failed). Select Gemini in the "
                    "sidebar and re-run to have the model judge the resume against the job description in context.")
        else:
            st.markdown(f'<div class="feedback">{escape(ctx["verdict"])}</div>', unsafe_allow_html=True)
            st.caption("The model judged each requirement of this job against your resume by meaning, and had to quote the "
                       "resume as evidence. Quotes that are not in your resume are discarded and earn no credit"
                       + (f" ({ctx['unverified_claims']} discarded this run)." if ctx["unverified_claims"] else "."))
            m1, m2, m3 = st.columns(3)
            m1.markdown(ui.kpi(f'{ctx["score"]:.0f}/100', "Contextual score", ui.GREEN), unsafe_allow_html=True)
            m2.markdown(ui.kpi(f'{ctx["coverage_ratio"]:.0%}', "Requirement coverage (55%)", ui.ACCENT), unsafe_allow_html=True)
            m3.markdown(ui.kpi(f'{ctx["rating_ratio"]:.0%}', "Rubric ratings (45%)", ui.AMBER), unsafe_allow_html=True)
            st.markdown("##### Requirement-by-requirement evidence")
            icon = {"strong": "✅", "partial": "🟡", "none": "❌"}
            for rq in ctx["requirements"]:
                ev = (f'<div class="sub" style="margin-top:.3rem">“{escape(rq["evidence"])}”</div>' if rq["evidence"] else "")
                note = " · <i>claim not supported by resume text</i>" if rq.get("downgraded") else ""
                ui.card(f'{icon[rq["coverage"]]} {rq["requirement"]}',
                        f'<div class="sub">{escape(rq["importance"])} · {escape(rq["type"])} · '
                        f'<span class="cov-{rq["coverage"]}">{rq["coverage"]} coverage</span>{note}</div>{ev}'
                        f'<div style="font-size:.9rem;color:#C5CBDD;margin-top:.3rem">{escape(rq["reasoning"])}</div>')
            st.markdown("##### Rubric ratings (0-5)")
            rc = st.columns(len(ctx["ratings"]))
            for col, (k_, v_) in zip(rc, ctx["ratings"].items()):
                col.markdown(ui.kpi(f'{v_["score"]}/5', k_.replace("_", " ").capitalize()), unsafe_allow_html=True)
                col.caption(v_["reason"])
            a, b_ = st.columns(2, gap="large")
            with a:
                ui.card("💪 Strengths", "".join(f'<div style="margin:.3rem 0">• {escape(x)}</div>' for x in ctx["strengths"])
                        or '<span class="sub">None listed</span>')
            with b_:
                ui.card("⚠️ Concerns", "".join(f'<div style="margin:.3rem 0">• {escape(x)}</div>' for x in ctx["concerns"])
                        or '<span class="sub">None listed</span>')
            if ctx["transferable_skills"]:
                ui.card("🔁 Transferable skills", "".join(
                    f'<div style="margin:.3rem 0"><b>{escape(t["has"])}</b> → {escape(t["maps_to"])}'
                    f'<div class="sub">{escape(t["reasoning"])}</div></div>' for t in ctx["transferable_skills"]))

    with tabs[2]:
        d, cols = st.columns([1, 2], gap="large")
        with d:
            allm = len(c["required"]["matched"]) + len(c["preferred"]["matched"])
            allr = len(c["required"]["related"]) + len(c["preferred"]["related"])
            allx = len(c["required"]["missing"]) + len(c["preferred"]["missing"])
            st.plotly_chart(ui.skills_donut(allm, allr, allx), width="stretch", config={"displayModeBar": False})
        with cols:
            ui.card("✅ Matching skills", ui.pills(c["required"]["matched"] + c["preferred"]["matched"], "ok", "No matching skills found"),
                    "Skills the job asks for that your resume demonstrates")
            rel = [f'{x["required"]} ≈ {x["candidate_has"]}' for x in c["required"]["related"] + c["preferred"]["related"]]
            if rel:
                ui.card("🔁 Related skills (50% credit)", ui.pills(rel, "warn"), "You have a comparable tool - say so explicitly")
            if c.get("contextual") and c["contextual"]["covered_skills"]:
                ui.card("🧩 Not literally listed, but demonstrated in context (AI, quote-verified)", "".join(
                    f'<div style="margin:.35rem 0"><span class="pill ok">{escape(x["skill"])}</span>'
                    f'<span class="sub"> “{escape(x["evidence"])}”</span></div>' for x in c["contextual"]["covered_skills"]))
            ui.card("❌ Missing required skills", ui.pills(req_missing, "bad", "Nothing missing 🎉"))
            ui.card("➕ Missing preferred skills", ui.pills(pref_missing, "warn", "Nothing missing"))
        kw_missing = [k for k in c["keywords"]["missing"] if k not in c["required"]["missing"] and k not in c["preferred"]["missing"]]
        a, b = st.columns(2)
        with a:
            ui.card("🔑 Keywords found in resume", ui.pills(c["keywords"]["found"], "ok", "None"))
        with b:
            ui.card("🚫 Important keywords missing", ui.pills(kw_missing, "bad", "None"))
        e1, e2 = st.columns(2, gap="large")
        with e1:
            st.markdown("##### Relevant experience")
            if not c["relevant_experience"]:
                st.info("No work experience entry clearly relates to this job.")
            for e in c["relevant_experience"]:
                ui.card(e["title"] + (f" · {e['organization']}" if e["organization"] else ""),
                        ui.pills(e["matched_skills"], "ok") + ui.pills(e["matched_keywords"][:4], "info"), e["period"])
        with e2:
            st.markdown("##### Relevant projects")
            if not c["relevant_projects"]:
                st.info("No project clearly relates to this job.")
            for e in c["relevant_projects"]:
                ui.card(e["title"], ui.pills(e["matched_skills"], "ok") + ui.pills(e["matched_keywords"][:4], "info"),
                        (e["description"][:140] + "…") if len(e["description"]) > 140 else e["description"])
        extra = c["extra_skills"]
        if extra:
            ui.card("🎁 Other skills on your resume", ui.pills(extra, "neutral"), "Not requested by the job - keep the most relevant ones")

    with tabs[3]:
        a, b = st.columns([1.2, 1], gap="large")
        with a:
            if r.get("summary"):
                ui.card("Summary", f'<div class="sub" style="font-size:.95rem">{escape(r["summary"])}</div>')
            contact = " · ".join(escape(x) for x in [r["email"], r["phone"]] + r["links"] if x) or "Not detected"
            ui.card(r["name"] or "Candidate", f'<div class="sub">{contact}</div>')
            ui.card("🎓 Education", "".join(
                f'<div style="margin:.35rem 0"><b>{escape(e["degree"])}</b><div class="sub">{escape(" · ".join(x for x in [e["institution"], e["period"], e["grade"]] if x))}</div></div>'
                for e in r["education"]) or '<span class="sub">Not detected</span>')
            ui.card("🏢 Work experience / internships", "".join(
                f'<div style="margin:.5rem 0"><b>{escape(e["title"])}</b>'
                f'{" · " + escape(e["organization"]) if e["organization"] else ""}'
                f'<div class="sub">{escape(e["period"])}</div>'
                f'<div style="font-size:.9rem;color:#C5CBDD">{escape(e["description"][:420])}</div>{ui.pills(e.get("skills", []), "neutral")}</div>'
                for e in r["experience"]) or '<span class="sub">Not detected</span>')
            ui.card("🚀 Projects", "".join(
                f'<div style="margin:.5rem 0"><b>{escape(e["title"])}</b>'
                f'<div style="font-size:.9rem;color:#C5CBDD">{escape(e["description"][:420])}</div>{ui.pills(e.get("skills", []), "neutral")}</div>'
                for e in r["projects"]) or '<span class="sub">Not detected</span>')
        with b:
            cat = skills_db.category_of()
            groups: dict[str, list[str]] = {}
            for s_ in r["skills"]:
                groups.setdefault(cat.get(s_, "Other"), []).append(s_)
            ui.card("🧠 Skills detected", "".join(
                f'<div style="margin:.4rem 0"><div class="sub">{escape(k)}</div>{ui.pills(v, "info")}</div>' for k, v in groups.items())
                or '<span class="sub">No skills detected</span>')
            ui.card("📜 Certifications", ui.pills(r["certifications"], "neutral", "Not detected"))
            ui.card("🏆 Achievements", "".join(f'<div style="margin:.3rem 0">• {escape(x)}</div>' for x in r["achievements"])
                    or '<span class="sub">Not detected</span>')
            ui.card("Details", f'<div class="sub">Highest education: <b>{escape(r["highest_education_level"])}</b><br>'
                               f'Experience: <b>{r["total_experience_years"]:g} yrs</b><br>'
                               f'Sections found: {escape(", ".join(r["sections_found"]) or "-")}<br>Extraction engine: {escape(r["engine"])}</div>')

    with tabs[4]:
        a, b = st.columns(2, gap="large")
        with a:
            ui.card(j["title"], f'<div class="sub">{escape(j["summary"])}</div>' if j.get("summary") else "",
                    f'Min. experience: {j["min_years_experience"]:g} yrs · Education: {j["education_level"]}')
            ui.card("Required skills", ui.pills(j["required_skills"], "info", "None detected"))
            ui.card("Preferred skills", ui.pills(j["preferred_skills"], "neutral", "None detected"))
            ui.card("Important keywords", ui.pills([k for k in j["keywords"] if k not in j["required_skills"] + j["preferred_skills"]], "neutral", "None"))
        with b:
            ui.card("Qualifications", "".join(f'<div style="margin:.3rem 0">• {escape(x)}</div>' for x in j["qualifications"])
                    or '<span class="sub">None detected</span>')
            ui.card("Responsibilities", "".join(f'<div style="margin:.3rem 0">• {escape(x)}</div>' for x in j["responsibilities"])
                    or '<span class="sub">None detected</span>')

    with tabs[5]:
        cats = ["All"] + sorted({x["category"] for x in s["suggestions"]})
        pick = st.segmented_control("Filter", cats, default="All", label_visibility="collapsed") or "All"
        shown = [x for x in s["suggestions"] if pick == "All" or x["category"] == pick]
        st.caption(f"{len(shown)} suggestion(s) · " + ("written by the AI model and validated against your resume" if s["ai_used"]
                                                       else "generated by rule-based analysis"))
        for x in shown:
            ui.suggestion_card(x)

    st.markdown("---")
    d1, d2 = st.columns([1, 3])
    d1.download_button("⬇️ Download report (.md)", to_markdown(res), "resume_analysis_report.md", "text/markdown",
                       width="stretch")
    st.success("Resume analysis completed successfully!")
    with st.expander("🔎 View Extracted Resume Text"):
        st.text(res["resume_text"])
    with st.expander("🔎 View Job Description Text"):
        st.text(res["job_text"])


# ---------------------------------------------------------------------- main
def main() -> None:
    client = sidebar()
    explain_box()
    st.markdown('<div class="hero"><h1>📄 AI Resume Analyzer</h1>'
                '<p>Upload your resume, add a job description, and get an explainable match score, a skill-gap '
                'comparison and personalised improvement suggestions.</p></div>', unsafe_allow_html=True)
    resume_file, use_sample, jd_text, jd_file = input_section()

    if st.button("🔍 Analyze Resume", type="primary", width="stretch"):
        resume_text = job_text = None
        if use_sample:
            resume_text = (ROOT / "samples" / "sample_resume.txt").read_text(encoding="utf8")
        elif resume_file is not None:
            resume_text = read_upload(resume_file, "Resume")
        else:
            st.error("Please upload a resume (PDF or DOCX) or tick the sample option.")
        if jd_file is not None and not (jd_text or "").strip():
            job_text = read_upload(jd_file, "Job description")
        elif (jd_text or "").strip():
            job_text = jd_text.strip()
        else:
            st.error("Please paste a job description or upload one.")
        if job_text is not None and len(job_text) < 40:
            st.error("The job description is too short to analyse. Please add more detail.")
            job_text = None
        if resume_text and job_text:
            key = cache_key(resume_text, job_text, client)
            cache = st.session_state.setdefault("cache", {})
            hit = cache.get(key) or cache_load(key)
            if hit:  # identical inputs → identical output, instantly (also across restarts)
                cache[key] = st.session_state["result"] = hit
            else:
                with st.status("Analysing…", expanded=True) as status:
                    try:
                        res = analyze(resume_text, job_text, client, progress=lambda m: st.write("• " + m))
                        cache[key] = st.session_state["result"] = res
                        cache_save(key, res)
                        status.update(label="Analysis complete", state="complete", expanded=False)
                    except Exception as exc:  # noqa: BLE001
                        status.update(label="Analysis failed", state="error")
                        st.session_state.pop("result", None)
                        st.error(f"Something went wrong while analysing: {exc}")
    if "result" in st.session_state:
        show_results(st.session_state["result"])


main()

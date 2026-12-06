"""Offline smoke tests: python -m unittest discover -s tests   (no API key needed)."""
import io
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core import extractor, parser, scoring, suggestions  # noqa: E402

RESUME = (ROOT / "samples" / "sample_resume.txt").read_text(encoding="utf8")
JD = (ROOT / "samples" / "sample_job_description.txt").read_text(encoding="utf8")


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.r, _ = extractor.extract_resume(RESUME)
        self.j, _ = extractor.extract_job(JD)
        self.c = scoring.compare(self.r, self.j, RESUME, JD)

    def test_resume_fields(self):
        self.assertEqual(self.r["name"], "Aarav Sharma")
        self.assertEqual(self.r["email"], "aarav.sharma@example.com")
        self.assertIn("Python", self.r["skills"])
        self.assertGreaterEqual(len(self.r["education"]), 3)
        self.assertEqual(self.r["highest_education_level"], "bachelor")
        self.assertGreaterEqual(len(self.r["experience"]), 2)
        self.assertGreaterEqual(len(self.r["projects"]), 3)
        self.assertEqual(len(self.r["certifications"]), 2)
        self.assertTrue(self.r["achievements"])

    def test_job_fields(self):
        self.assertEqual(self.j["title"], "Data Analyst")
        for s in ("Python", "SQL", "Excel", "Pandas"):
            self.assertIn(s, self.j["required_skills"])
        self.assertIn("Machine Learning", self.j["preferred_skills"])
        self.assertEqual(self.j["min_years_experience"], 1.0)

    def test_scoring_is_deterministic_and_bounded(self):
        again = scoring.compare(self.r, self.j, RESUME, JD)
        self.assertEqual(self.c["score"], again["score"])
        self.assertTrue(0 < self.c["score"] < 100)
        self.assertAlmostEqual(sum(b["points"] for b in self.c["breakdown"]), self.c["score"], delta=0.2)
        self.assertIn("Power BI", self.c["required"]["missing"] + [r["required"] for r in self.c["required"]["related"]])

    def test_better_resume_scores_higher(self):
        boosted = RESUME + "\nSkills: Power BI, Tableau, Pandas, NumPy, Statistics, Communication, Problem Solving\n"
        r2, _ = extractor.extract_resume(boosted)
        c2 = scoring.compare(r2, self.j, boosted, JD)
        self.assertGreater(c2["score"], self.c["score"])

    def test_suggestions(self):
        s = suggestions.generate(self.r, self.j, self.c, RESUME, JD, None)
        self.assertTrue(s["suggestions"])
        self.assertTrue(s["overall_feedback"])
        self.assertTrue(any(x["category"] == "Missing Skills" for x in s["suggestions"]))

    def test_docx_roundtrip(self):
        from docx import Document
        d = Document()
        for line in RESUME.splitlines():
            d.add_paragraph(line)
        buf = io.BytesIO()
        d.save(buf)
        text = parser.extract_text("r.docx", buf.getvalue())
        self.assertIn("Aarav Sharma", text)

    def test_bad_input(self):
        with self.assertRaises(parser.ParseError):
            parser.extract_text("x.pdf", b"not a pdf")
        with self.assertRaises(parser.ParseError):
            parser.extract_text("x.png", b"123")


class MockedLLM(unittest.TestCase):
    """Exercise the Gemini/GPT code path offline by faking the HTTP layer."""

    def test_llm_path_validates_output(self):
        import json
        from unittest import mock
        from core.llm import LLMClient
        from core.pipeline import analyze

        def fake(self, system, prompt):
            if "evidence-based technical recruiter" in system:
                return json.dumps({"requirements": [
                    {"requirement": "Python for data work", "importance": "must", "coverage": "strong",
                     "evidence": "Developed automated web scraping solutions, analyzed product data", "reasoning": "direct"},
                    {"requirement": "Dashboards in Tableau", "importance": "must", "coverage": "strong",
                     "evidence": "Built Tableau dashboards for the CFO", "reasoning": "fabricated quote"},
                    {"requirement": "Cloud", "importance": "nice", "coverage": "none", "evidence": "", "reasoning": "absent"}],
                    "gap_check": [{"skill": "Data Cleaning", "status": "demonstrated", "evidence": "analyzed product data"},
                                  {"skill": "Statistics", "status": "demonstrated", "evidence": "ran chi-square tests weekly"}],
                    "ratings": {"experience_relevance": {"score": 3, "reason": "ok"}, "project_relevance": {"score": 9, "reason": "clamp"},
                                "responsibility_alignment": {"score": 3, "reason": "ok"}, "seniority_fit": {"score": 3, "reason": "ok"}},
                    "strengths": ["Python"], "concerns": ["No BI tools"], "verdict": "Decent junior fit."})
            if "RESUME TEXT" in prompt and "COMPUTED FACTS" not in prompt:
                return json.dumps({"name": "Aarav Sharma", "skills": ["Python", "Quantum Basketweaving", "SQL"],
                                   "experience": [{"title": "Data Intern", "organization": "Acme", "period": "June 2025 - July 2025",
                                                   "description": "Built dashboards with Python"}],
                                   "projects": [{"title": "Movie Recommender", "description": "scikit-learn model", "technologies": ["scikit-learn"]}]})
            if "JOB DESCRIPTION" in prompt and "COMPUTED FACTS" not in prompt:
                return json.dumps({"title": "Data Analyst", "required_skills": ["Python", "SQL", "Rocket Science"],
                                   "preferred_skills": ["Git"], "keywords": ["dashboards", "invented phrase"], "min_years_experience": 1,
                                   "education_level": "bachelor"})
            return json.dumps({"overall_feedback": "Solid base.", "summary": "A student.", "suggestions": [
                {"category": "Skills to Highlight", "priority": "high", "title": "Highlight Python", "detail": "Put it first.", "skills": ["Python"]},
                {"category": "Skills to Highlight", "priority": "high", "title": "Highlight Kubernetes", "detail": "x", "skills": ["Kubernetes"]},
                {"category": "Bogus", "priority": "high", "title": "Nope", "detail": "x"},
                {"category": "Missing Skills", "priority": "high", "title": "Learn Power BI", "detail": "Build a dashboard.", "skills": ["Power BI"]},
                {"category": "Experience Wording", "priority": "medium", "title": "Quant bullets", "detail": "Add numbers.",
                 "original": "Built an automated email alert tracker", "rewrite": "Built an automated email alert tracker that cut manual checks by [X%]"}]})

        client = LLMClient("gemini", "k")
        with mock.patch.object(LLMClient, "_call", fake):
            res = analyze(RESUME, JD, client)
        self.assertEqual(res["resume"]["engine"], "llm")
        self.assertNotIn("Quantum Basketweaving", res["resume"]["skills"])   # hallucination removed
        self.assertNotIn("Rocket Science", res["job"]["required_skills"])
        self.assertNotIn("invented phrase", res["job"]["keywords"])
        titles = [s["title"] for s in res["suggestions"]["suggestions"]]
        self.assertIn("Highlight Python", titles)
        self.assertNotIn("Highlight Kubernetes", titles)
        self.assertNotIn("Nope", titles)
        self.assertEqual(res["suggestions"]["overall_feedback"], "Solid base.")
        self.assertEqual(res["warnings"], [])
        # --- contextual evaluation + blend
        ctx = res["comparison"]["contextual"]
        self.assertTrue(ctx["usable"])
        cov = {r["requirement"]: r["coverage"] for r in ctx["requirements"]}
        self.assertEqual(cov["Python for data work"], "strong")          # real quote kept
        self.assertEqual(cov["Dashboards in Tableau"], "none")           # fabricated quote rejected
        self.assertEqual(ctx["unverified_claims"], 1)
        self.assertEqual([x["skill"] for x in ctx["covered_skills"]], ["Data Cleaning"])   # fake quote for Statistics dropped
        self.assertEqual(ctx["ratings"]["project_relevance"]["score"], 5)  # clamped to 0-5
        b = res["comparison"]["blend"]
        self.assertEqual(b["mode"], "blended")
        self.assertAlmostEqual(res["comparison"]["score"], round(0.6 * b["rules"] + 0.4 * ctx["score"], 1), places=1)
        self.assertNotIn("Data Cleaning", res["suggestions"]["issues"]["missing_required"])

    def test_llm_failure_falls_back(self):
        from unittest import mock
        from core.llm import LLMClient, LLMError
        from core.pipeline import analyze

        def boom(self, system, prompt):
            raise LLMError("403 bad key")
        with mock.patch.object(LLMClient, "_call", boom):
            res = analyze(RESUME, JD, LLMClient("openai", "k"))
        self.assertEqual(res["resume"]["engine"], "nlp")
        self.assertTrue(res["warnings"])
        self.assertTrue(res["suggestions"]["suggestions"])
        self.assertEqual(res["comparison"]["blend"]["mode"], "rules-only")


class ContextualUnit(unittest.TestCase):
    def test_quote_validation(self):
        from core.contextual import _norm, quote_in_resume
        rn = _norm(RESUME); rt = set(rn.split())
        self.assertTrue(quote_in_resume("Built an automated email alert tracker", rn, rt))
        self.assertTrue(quote_in_resume("Built an automated email ... Shopify backend with UI enhancements", rn, rt))
        self.assertFalse(quote_in_resume("Led a team of 40 engineers at Google", rn, rt))
        self.assertFalse(quote_in_resume("", rn, rt))

    def test_score_math(self):
        from core.contextual import validate
        d = {"requirements": [{"requirement": "a", "importance": "must", "coverage": "strong", "evidence": "Python, Java, C++"},
                              {"requirement": "b", "importance": "nice", "coverage": "none"}],
             "ratings": {k: {"score": 5} for k in ("experience_relevance", "project_relevance", "responsibility_alignment", "seniority_fit")}}
        out = validate(d, RESUME)
        self.assertAlmostEqual(out["coverage_ratio"], 2 / 3, places=2)    # must=2 covered, nice=1 not
        self.assertAlmostEqual(out["score"], 100 * (0.55 * 2 / 3 + 0.45), places=1)


class JsonTolerance(unittest.TestCase):
    def test_repairs_common_llm_slips(self):
        from core.llm import _parse_json
        nl = chr(10)
        messy = "```json" + nl + '{"a": [1, 2,], "b": "line1' + nl + 'line2",}' + nl + "```"
        self.assertEqual(_parse_json(messy), {"a": [1, 2], "b": "line1" + nl + "line2"})
        self.assertEqual(_parse_json('Sure! {"ok": true} hope that helps'), {"ok": True})

    def test_disk_cache_roundtrip_and_degraded_not_cached(self):
        import shutil, tempfile
        from core import pipeline
        old = pipeline.CACHE_DIR
        pipeline.CACHE_DIR = Path(tempfile.mkdtemp())
        try:
            pipeline.cache_save("k1", {"x": 1, "warnings": []})
            pipeline.cache_save("k2", {"x": 2, "warnings": ["AI failed"]})
            self.assertEqual(pipeline.cache_load("k1")["x"], 1)
            self.assertIsNone(pipeline.cache_load("k2"))
        finally:
            shutil.rmtree(pipeline.CACHE_DIR, ignore_errors=True)
            pipeline.CACHE_DIR = old


class UIRegression(unittest.TestCase):
    """Render the whole Streamlit UI (all tabs) with an AI result present, using a mocked model."""

    def test_full_ui_renders_with_contextual_analysis(self):
        import json, os, shutil, tempfile
        from unittest import mock
        from streamlit.testing.v1 import AppTest
        from core import pipeline
        from core.llm import LLMClient

        def fake(self, system, prompt):
            if "evidence-based technical recruiter" in system:
                return json.dumps({"requirements": [
                    {"requirement": "Python and SQL", "importance": "must", "coverage": "strong",
                     "evidence": "Skills: Python, Java, C++, JavaScript", "reasoning": "listed"},
                    {"requirement": "BI dashboards", "importance": "must", "coverage": "none", "evidence": "", "reasoning": "absent"}],
                    "gap_check": [], "ratings": {k: {"score": 3, "reason": "ok"} for k in
                        ("experience_relevance", "project_relevance", "responsibility_alignment", "seniority_fit")},
                    "strengths": ["Python"], "concerns": ["No BI"], "verdict": "Junior fit.",
                    "transferable_skills": [{"has": "Excel", "maps_to": "BI dashboards", "reasoning": "similar"}]})
            if "Extract this resume" in prompt:
                return json.dumps({"name": "Aarav Sharma", "skills": ["Python"], "experience": [], "projects": []})
            if "Extract this job" in prompt:
                return json.dumps({"title": "Data Analyst", "required_skills": ["Python", "SQL"], "preferred_skills": []})
            return json.dumps({"overall_feedback": "ok", "summary": "s", "suggestions": []})

        old = pipeline.CACHE_DIR
        pipeline.CACHE_DIR = Path(tempfile.mkdtemp())
        try:
            with mock.patch.object(LLMClient, "_call", fake), mock.patch.dict(os.environ, {"GEMINI_API_KEY": "k"}):
                at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
                at.checkbox[0].check()
                next(b for b in at.button if "sample job" in b.label).click().run()
                next(b for b in at.button if "Analyze" in b.label).click().run()
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(at.success)
            self.assertEqual(at.session_state["result"]["comparison"]["blend"]["mode"], "blended")
            labels = [x.label for x in at.tabs]
            self.assertIn("🧠 AI contextual analysis", labels)
        finally:
            shutil.rmtree(pipeline.CACHE_DIR, ignore_errors=True)
            pipeline.CACHE_DIR = old


class ClientResilience(unittest.TestCase):
    def test_quota_falls_through_models_then_fails_fast(self):
        from unittest import mock
        from core.llm import LLMClient, LLMError, GEMINI_FALLBACKS
        calls = []

        def quota(self, system, prompt):
            calls.append(self.model)
            raise LLMError("gemini API error 429: quota")
        with mock.patch.object(LLMClient, "_call", quota), mock.patch("time.sleep"):
            with self.assertRaises(LLMError):
                LLMClient("gemini", "k", "gemini-3.5-flash").generate_json("s", "p")
        self.assertEqual(len(calls), len(set(calls)))          # each model tried once
        self.assertLessEqual(len(calls), len(GEMINI_FALLBACKS))

    def test_openai_quota_fails_fast(self):
        from unittest import mock
        from core.llm import LLMClient, LLMError
        n = []
        with mock.patch.object(LLMClient, "_call", lambda s, a, b: (n.append(1), (_ for _ in ()).throw(LLMError("openai API error 429: x")))[1]):
            with self.assertRaises(LLMError):
                LLMClient("openai", "k").generate_json("s", "p")
        self.assertEqual(len(n), 1)

    def test_recovers_on_second_model(self):
        from unittest import mock
        from core.llm import LLMClient, LLMError

        def flaky(self, system, prompt):
            if self.model == "gemini-3.5-flash":
                raise LLMError("gemini API error 429: quota")
            return '{"ok": true}'
        with mock.patch.object(LLMClient, "_call", flaky):
            c = LLMClient("gemini", "k", "gemini-3.5-flash")
            self.assertEqual(c.generate_json("s", "p"), {"ok": True})
        self.assertNotEqual(c.model, "gemini-3.5-flash")


if __name__ == "__main__":
    unittest.main()

"""End-to-end orchestration: parse -> extract -> compare/score -> suggest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

from . import contextual, extractor, scoring, suggestions
from .llm import LLMClient, LLMError


def analyze(resume_text: str, job_text: str, client: LLMClient | None,
            progress: Callable[[str], None] | None = None) -> dict:
    step = progress or (lambda _m: None)
    warnings: list[str] = []

    step("Extracting candidate profile")
    resume, w = extractor.extract_resume(resume_text, client)
    if w:
        warnings.append(w)

    step("Analysing job requirements")
    job, w = extractor.extract_job(job_text, client)
    if w:
        warnings.append(w)

    step("Comparing resume with job and scoring")
    comp = scoring.compare(resume, job, resume_text, job_text)

    ctx = None
    if client is not None:
        step("Gemini/GPT is reading the resume against the job (contextual analysis)")
        gaps = comp["required"]["missing"] + comp["preferred"]["missing"]
        try:
            ctx = contextual.evaluate(resume_text, job_text, gaps, client)
        except LLMError as exc:
            warnings.append(f"Contextual AI analysis failed ({exc}). The score uses rule-based matching only.")
    scoring.blend(comp, ctx)

    step("Writing personalised suggestions")
    sug = suggestions.generate(resume, job, comp, resume_text, job_text, client)
    if sug["warning"]:
        warnings.append(sug["warning"])

    return {"resume": resume, "job": job, "comparison": comp, "suggestions": sug,
            "resume_text": resume_text, "job_text": job_text, "warnings": warnings,
            "engine": f"{client.provider}:{client.model}" if client else "nlp"}


def cache_key(resume_text: str, job_text: str, client: LLMClient | None) -> str:
    eng = f"{client.provider}:{client.model}" if client else "nlp"
    return hashlib.sha256(f"{eng}\n{resume_text}\n---\n{job_text}".encode("utf8")).hexdigest()


# ---- persistent result cache: identical inputs -> identical output across sessions/restarts.
# LLM output can vary slightly between calls even at temperature 0, so a fully successful analysis
# is stored and reused. Degraded runs (AI errors/fallbacks) are never cached.
CACHE_VERSION = "v3"
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"


def cache_load(key: str) -> dict | None:
    try:
        f = CACHE_DIR / f"{CACHE_VERSION}_{key}.json"
        return json.loads(f.read_text(encoding="utf8")) if f.exists() else None
    except (OSError, ValueError):
        return None


def cache_save(key: str, res: dict) -> None:
    if res.get("warnings"):
        return
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        (CACHE_DIR / f"{CACHE_VERSION}_{key}.json").write_text(json.dumps(res), encoding="utf8")
        old = sorted(CACHE_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime)[:-50]  # keep latest 50
        for f in old:
            f.unlink(missing_ok=True)
    except (OSError, TypeError):
        pass

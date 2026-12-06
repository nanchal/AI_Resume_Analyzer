"""Thin, dependency-light client for Gemini and OpenAI (plain HTTPS via requests)."""
from __future__ import annotations

import json
import re
import time

import requests

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"

DEFAULT_MODELS = {"gemini": "gemini-3.5-flash", "openai": "gpt-4o-mini"}
# tried in order if the chosen Gemini model is retired / unavailable (HTTP 404)
GEMINI_FALLBACKS = ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-flash-lite-latest", "gemini-3.1-flash-lite"]


class LLMError(Exception):
    """Any failure talking to the model (network, auth, quota, bad JSON)."""


class LLMClient:
    def __init__(self, provider: str, api_key: str, model: str | None = None, timeout: int = 60):
        provider = provider.lower()
        if provider not in DEFAULT_MODELS:
            raise ValueError(f"Unknown provider: {provider}")
        if not api_key:
            raise LLMError("No API key supplied.")
        self.provider = provider
        self.api_key = api_key.strip()
        self.model = (model or DEFAULT_MODELS[provider]).strip()
        self.timeout = timeout

    # ------------------------------------------------------------------ public
    def generate_json(self, system: str, prompt: str, retries: int = 2) -> dict:
        """Deterministic (temperature 0) JSON generation.

        Gemini: if the model is retired (404) or its quota is used up (429) the next model in
        GEMINI_FALLBACKS is tried immediately. Network/format errors are retried `retries` times.
        Auth / billing errors fail fast so the UI can fall back to NLP mode quickly.
        """
        last: Exception | None = None
        tried: set[str] = set()
        attempts = 0
        while True:
            try:
                return _parse_json(self._call(system, prompt))
            except LLMError as exc:
                last, msg = exc, str(exc)
                if self.provider == "gemini" and (" 404:" in msg or " 429:" in msg):
                    tried.add(self.model)
                    nxt = next((m for m in GEMINI_FALLBACKS if m not in tried), None)
                    if nxt:
                        self.model = nxt
                        continue
                    break
                if any(c in msg for c in (" 401", " 403", " 429", "API key")):
                    break  # auth / quota problems will not fix themselves
                attempts += 1
                if attempts > retries:
                    break
                time.sleep(1.5 * attempts)
        raise LLMError(str(last))

    def ping(self) -> None:
        self.generate_json("Reply with JSON only.", 'Return {"ok": true}', retries=0)

    # ----------------------------------------------------------------- private
    def _call(self, system: str, prompt: str) -> str:
        try:
            if self.provider == "gemini":
                r = requests.post(
                    GEMINI_URL.format(model=self.model),
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json={
                        "systemInstruction": {"parts": [{"text": system}]},
                        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0,
                            "topP": 1,
                            "responseMimeType": "application/json",
                            "maxOutputTokens": 8192,
                        },
                    },
                    timeout=self.timeout,
                )
            else:
                r = requests.post(
                    OPENAI_URL,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "temperature": 0,
                        "seed": 7,
                        "response_format": {"type": "json_object"},
                        "messages": [
                            {"role": "system", "content": system},
                            {"role": "user", "content": prompt},
                        ],
                    },
                    timeout=self.timeout,
                )
        except requests.RequestException as exc:
            raise LLMError(f"Network error: {exc}") from exc

        if r.status_code != 200:
            try:
                msg = r.json().get("error", {}).get("message", r.text)
            except ValueError:
                msg = r.text
            raise LLMError(f"{self.provider} API error {r.status_code}: {str(msg)[:300]}")
        try:
            data = r.json()
            if self.provider == "gemini":
                parts = data["candidates"][0]["content"]["parts"]
                return "".join(p.get("text", "") for p in parts)
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise LLMError("The model returned an empty or unexpected response.") from exc


def _loads(text: str):
    """json.loads that tolerates the usual LLM slips: raw newlines/tabs in strings and trailing commas."""
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",\s*([}\]])", r"\1", text), strict=False)


def _parse_json(raw: str) -> dict:
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
    try:
        out = _loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise LLMError("The model did not return valid JSON.")
        try:
            out = _loads(m.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError("The model returned malformed JSON.") from exc
    if not isinstance(out, dict):
        raise LLMError("The model returned JSON that is not an object.")
    return out

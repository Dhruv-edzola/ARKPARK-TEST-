"""
GPT-4o semantic judge.

Given the original English, the reference Telugu, and the two candidate English
outputs (one from our NeMo pipeline, one from Sarvam STT — both translated by the
same GPT-4o step upstream), the judge scores how well each preserved the original
meaning (0-100) and picks the single dominant failure category for the NeMo path.

Uses its own OpenAI client + JSON mode, mirroring backend/llm.py so behaviour and
config match the rest of the app.
"""

import json
import os

from . import config

_client = None

_SYSTEM_PROMPT = """\
You are a strict bilingual evaluator for a Telugu speech-recognition benchmark.

You are given:
- ORIGINAL_ENGLISH: the sentence that was spoken (ground truth meaning).
- REFERENCE_TELUGU: the exact Telugu text that was synthesized into speech.
- NEMO_ENGLISH: English produced from our ASR model's Telugu transcript.
- SARVAM_ENGLISH: English produced from a competing ASR model's transcript.

Score how well each English output preserves the MEANING of ORIGINAL_ENGLISH,
from 0 (unrelated / nonsense) to 100 (fully equivalent). Judge meaning, not
word-for-word wording; minor phrasing differences should score high.

Then, for EACH model independently, choose the single dominant reason it lost
meaning (if any). Use exactly one of these failure categories:
{categories}
Use "none" when that model's output is essentially correct.

Also write, for EACH model, a short concrete note (a phrase, not a sentence) that
names the SPECIFIC slip — e.g. "dropped the year 1998", "heard 'Ravi' as 'Ram'",
"omitted the second clause", "swapped lakh for thousand". Point at the actual
error span; do NOT restate the score or say "good"/"bad". Use "" when that model
is correct.

Respond ONLY with valid JSON matching this schema — no extra text:
{{
  "nemo_score": <int 0-100>,
  "sarvam_score": <int 0-100>,
  "nemo_failure_category": "<one of the categories above>",
  "sarvam_failure_category": "<one of the categories above>",
  "nemo_note": "<short phrase naming Neo's specific error, or empty>",
  "sarvam_note": "<short phrase naming Sarvam's specific error, or empty>",
  "explanation": "<one concise sentence on the main difference between the two>"
}}\
"""


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI

        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError("OPENAI_API_KEY not set. Add it to backend/.env")
        _client = OpenAI(api_key=api_key)
    return _client


def _coerce_score(value) -> int:
    try:
        return max(0, min(100, int(round(float(value)))))
    except (TypeError, ValueError):
        return 0


def _coerce_category(value) -> str:
    """Snap a model-supplied failure category to the taxonomy; unknown → 'none'."""
    cat = value or "none"
    return cat if cat in config.FAILURE_CATEGORIES else "none"


def judge(
    original_english: str,
    reference_telugu: str,
    nemo_english: str,
    sarvam_english: str,
) -> dict:
    """Return per-model scores, failure categories, concrete error notes, and an
    overall explanation:
    {nemo_score, sarvam_score, nemo_failure_category, sarvam_failure_category,
     nemo_note, sarvam_note, explanation}."""
    client = _get_client()
    system = _SYSTEM_PROMPT.format(categories=", ".join(config.FAILURE_CATEGORIES))
    user = (
        f"ORIGINAL_ENGLISH: {original_english}\n"
        f"REFERENCE_TELUGU: {reference_telugu}\n"
        f"NEMO_ENGLISH: {nemo_english}\n"
        f"SARVAM_ENGLISH: {sarvam_english}"
    )
    response = client.chat.completions.create(
        model=config.JUDGE_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.0,
        max_tokens=500,
    )
    parsed = json.loads(response.choices[0].message.content or "{}")

    return {
        "nemo_score": _coerce_score(parsed.get("nemo_score")),
        "sarvam_score": _coerce_score(parsed.get("sarvam_score")),
        "nemo_failure_category": _coerce_category(parsed.get("nemo_failure_category")),
        "sarvam_failure_category": _coerce_category(parsed.get("sarvam_failure_category")),
        "nemo_note": (parsed.get("nemo_note") or "").strip(),
        "sarvam_note": (parsed.get("sarvam_note") or "").strip(),
        "explanation": (parsed.get("explanation") or "").strip(),
    }

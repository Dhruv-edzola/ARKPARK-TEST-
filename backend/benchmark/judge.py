"""
GPT-4o semantic judge, for any language and any number of models.

Given the original English, the reference text in the target language, and one
back-translated English output per ASR model under test, the judge scores how well
each preserved the original meaning (0-100), picks that model's single dominant
failure category, and names its specific slip in a short concrete phrase.

Because every model's transcript went through the SAME back-translation step
upstream, differences in these scores are attributable to ASR quality.

Models are addressed by opaque keys rather than baked-in names, so adding or
removing a model changes no prompt text. The scores are keyed by model in the
returned dict; ``_coerce_*`` guarantees a well-formed row even if the model
free-styles.

Uses its own OpenAI client + JSON mode, mirroring backend/llm.py so behaviour and
config match the rest of the app.
"""

import json
import os

from . import config

_client = None

_SYSTEM_PROMPT = """\
You are a strict bilingual evaluator for a {language} speech-recognition benchmark.

You are given:
- ORIGINAL_ENGLISH: the sentence that was spoken (ground truth meaning).
- REFERENCE_{language_upper}: the exact {language} text that was synthesized into speech.
- One line per ASR model under test, of the form "MODEL <key>: <English output>",
  where the English was produced from that model's {language} transcript.

For EACH model, score how well its English output preserves the MEANING of
ORIGINAL_ENGLISH, from 0 (unrelated / nonsense) to 100 (fully equivalent). Judge
meaning, not word-for-word wording; minor phrasing differences should score high.

Then, for EACH model independently, choose the single dominant reason it lost
meaning (if any). Use exactly one of these failure categories:
{categories}
Use "none" when that model's output is essentially correct.

Also write, for EACH model, a short concrete note (a phrase, not a sentence) that
names the SPECIFIC slip — e.g. "dropped the year 1998", "heard 'Ravi' as 'Ram'",
"omitted the second clause", "swapped lakh for thousand". Point at the actual
error span; do NOT restate the score or say "good"/"bad". Use "" when that model
is correct.

Respond ONLY with valid JSON matching this schema — no extra text. Use exactly the
model keys given to you, and include an entry for every model:
{{
  "models": {{
    "<model key>": {{
      "score": <int 0-100>,
      "failure_category": "<one of the categories above>",
      "note": "<short phrase naming this model's specific error, or empty>"
    }}
  }},
  "explanation": "<one concise sentence on the main difference between the models>"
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


def empty_verdict(model_keys: list[str]) -> dict:
    """A well-formed zero verdict, for when the judge is disabled or unavailable."""
    return {
        "models": {
            k: {"score": 0, "failure_category": "none", "note": ""} for k in model_keys
        },
        "explanation": "",
    }


def judge(
    original_english: str,
    reference: str,
    model_englishes: dict[str, str],
    lang: str,
) -> dict:
    """Score every model's back-translated English against the original.

    Returns ``{"models": {key: {score, failure_category, note}}, "explanation": str}``
    with an entry for every key in ``model_englishes``, whatever the model replies.
    """
    keys = list(model_englishes)
    if not keys:
        return empty_verdict(keys)

    language = config.lang_name(lang)
    client = _get_client()
    system = _SYSTEM_PROMPT.format(
        language=language,
        language_upper=language.upper(),
        categories=", ".join(config.FAILURE_CATEGORIES),
    )
    lines = [
        f"ORIGINAL_ENGLISH: {original_english}",
        f"REFERENCE_{language.upper()}: {reference}",
    ]
    lines += [f"MODEL {k}: {model_englishes[k]}" for k in keys]

    response = client.chat.completions.create(
        model=config.JUDGE_MODEL,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": "\n".join(lines)},
        ],
        temperature=0.0,
        max_tokens=250 + 150 * len(keys),
    )
    parsed = json.loads(response.choices[0].message.content or "{}")
    raw = parsed.get("models") or {}

    models = {}
    for k in keys:
        entry = raw.get(k) or {}
        if not isinstance(entry, dict):
            entry = {}
        models[k] = {
            "score": _coerce_score(entry.get("score")),
            "failure_category": _coerce_category(entry.get("failure_category")),
            "note": str(entry.get("note") or "").strip(),
        }

    return {"models": models, "explanation": str(parsed.get("explanation") or "").strip()}

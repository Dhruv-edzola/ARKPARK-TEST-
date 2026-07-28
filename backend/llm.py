"""
Single GPT-4o call: translate Telugu transcript to English AND answer the question.

Uses JSON mode so the response is always parseable without fragile regex.
Returns (english_translation, ai_answer) — ai_answer is "" if the transcript
was not a question.
"""

import json
import os

from openai import OpenAI

_client: OpenAI | None = None

_SYSTEM_PROMPT = """\
You are a bilingual assistant fluent in Telugu and English.

The user will give you a Telugu speech transcript. Your task:
1. Translate the Telugu text accurately into English.
2. If the text contains a question, answer it clearly and helpfully in English.
   If it is not a question (a statement, command, etc.), set "answer" to null.

Respond ONLY with valid JSON matching this exact schema — no extra text:
{
  "english_translation": "<verbatim English translation of the Telugu text>",
  "answer": "<answer to the question in English, or null>"
}\
"""


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise EnvironmentError(
                "OPENAI_API_KEY not set. Add it to backend/.env"
            )
        _client = OpenAI(api_key=api_key)
    return _client


def translate_and_answer(telugu_text: str) -> tuple[str, str]:
    """
    Returns (english_translation, ai_answer).
    ai_answer is an empty string when the transcript was not a question.
    """
    client = _get_client()
    response = client.chat.completions.create(
        model="gpt-4o",
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Telugu transcript:\n{telugu_text}",
            },
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    raw = response.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    translation: str = parsed.get("english_translation") or ""
    answer: str = parsed.get("answer") or ""
    return translation, answer

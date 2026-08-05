"""
Thin Sarvam AI REST client: translation (Mayura), TTS (Bulbul) and STT (Saaras),
for any language in config.LANGUAGES. All calls authenticate with the
api-subscription-key header and retry with exponential backoff on 429 / 5xx.

Sarvam is NOT a subject of this evaluation — the subjects are all ARTPARK models. This
client is kept registered but off by default so a comparator can be added deliberately
via --models. Bulbul TTS has no Assamese voice, which is why IndicF5 synthesizes the
benchmark audio instead (see tts.py); ``tts`` here remains available as an Odia fallback
and for --check-apis. Translation is likewise not on the ground-truth path — IndicTrans2
produces the reference — but is kept so a run can be sanity-checked against a second
translator.

Every public call returns ``(value, elapsed_seconds)``: the report treats network
latency as a first-class measurement, so no caller should have to time these.

Kept dependency-light (requests only) and side-effect-free on import so the
offline tests can mock ``requests`` cleanly.
"""

import base64
import os
import time
from typing import Optional

import requests

from . import config

_MAX_RETRIES = 4
_BACKOFF_BASE_SEC = 1.5
_TIMEOUT_SEC = 60


class SarvamError(RuntimeError):
    """Raised when a Sarvam API call fails after retries."""


def _headers() -> dict:
    return {config.SARVAM_AUTH_HEADER: config.get_sarvam_key()}


def _sarvam_code(lang: str) -> str:
    """Map an internal language key to Sarvam's own code (note Odia is od-IN)."""
    return config.lang_cfg(lang)["sarvam"]


def _request(method: str, url: str, *, sleep=time.sleep, **kwargs) -> requests.Response:
    """Issue a request, retrying on 429/5xx with exponential backoff."""
    last_exc: Optional[Exception] = None
    for attempt in range(_MAX_RETRIES):
        try:
            resp = requests.request(method, url, timeout=_TIMEOUT_SEC, **kwargs)
        except requests.RequestException as exc:  # network error → retry
            last_exc = exc
            resp = None
        else:
            if resp.status_code < 400:
                return resp
            if resp.status_code not in (429, 500, 502, 503, 504):
                raise SarvamError(
                    f"{method} {url} failed [{resp.status_code}]: {resp.text[:300]}"
                )
            last_exc = SarvamError(
                f"{method} {url} transient [{resp.status_code}]: {resp.text[:200]}"
            )
        if attempt < _MAX_RETRIES - 1:
            sleep(_BACKOFF_BASE_SEC * (2 ** attempt))
    raise SarvamError(f"{method} {url} failed after {_MAX_RETRIES} attempts: {last_exc}")


def translate(text: str, lang: str, sleep=time.sleep) -> tuple[str, float]:
    """English → target language via Mayura. Returns (translation, seconds)."""
    payload = {
        "input": text,
        "source_language_code": config.LANG_EN,
        "target_language_code": _sarvam_code(lang),
    }
    t0 = time.perf_counter()
    resp = _request(
        "POST", config.SARVAM_TRANSLATE_URL,
        headers={**_headers(), "Content-Type": "application/json"},
        json=payload, sleep=sleep,
    )
    elapsed = time.perf_counter() - t0
    data = resp.json()
    translated = (data.get("translated_text") or "").strip()
    if not translated:
        raise SarvamError(f"Translate returned empty text: {data}")
    return translated, elapsed


def tts(text: str, lang: str, sleep=time.sleep) -> tuple[bytes, float]:
    """Target-language text → WAV bytes via Bulbul. Returns (wav_bytes, seconds).

    Raises for languages Bulbul cannot voice (Assamese) rather than letting the
    API return a confusing error.
    """
    if lang not in config.SARVAM_TTS_LANGUAGES:
        raise SarvamError(
            f"Sarvam TTS ({config.SARVAM_TTS_MODEL}) has no {config.lang_name(lang)} "
            f"voice; supported here: {', '.join(config.SARVAM_TTS_LANGUAGES)}. "
            "Use tts.synthesize (IndicF5) instead."
        )
    if len(text) > config.MAX_TTS_CHARS:
        text = text[: config.MAX_TTS_CHARS]
    payload = {
        "text": text,
        "target_language_code": _sarvam_code(lang),
        "model": config.SARVAM_TTS_MODEL,
        "output_audio_codec": "wav",
    }
    t0 = time.perf_counter()
    resp = _request(
        "POST", config.SARVAM_TTS_URL,
        headers={**_headers(), "Content-Type": "application/json"},
        json=payload, sleep=sleep,
    )
    elapsed = time.perf_counter() - t0
    data = resp.json()
    audios = data.get("audios") or []
    if not audios:
        raise SarvamError(f"TTS returned no audio: {data}")
    return base64.b64decode(audios[0]), elapsed


def stt(wav_path: str, lang: str, sleep=time.sleep) -> tuple[str, float]:
    """WAV file → transcript via Saaras (the comparator). Returns (text, seconds)."""
    t0 = time.perf_counter()
    with open(wav_path, "rb") as fh:
        files = {"file": (os.path.basename(wav_path), fh, "audio/wav")}
        data = {"model": config.SARVAM_STT_MODEL, "language_code": _sarvam_code(lang)}
        resp = _request(
            "POST", config.SARVAM_STT_URL,
            headers=_headers(), files=files, data=data, sleep=sleep,
        )
    elapsed = time.perf_counter() - t0
    return (resp.json().get("transcript") or "").strip(), elapsed

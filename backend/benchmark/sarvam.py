"""
Thin Sarvam AI REST client: EN→TE translation (Mayura), Telugu TTS (Bulbul),
and Telugu STT (Saaras). All calls authenticate with the api-subscription-key
header and retry with exponential backoff on 429 / 5xx.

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


def translate(text: str, sleep=time.sleep) -> str:
    """English → Telugu text via Mayura. Returns the Telugu translation."""
    payload = {
        "input": text,
        "source_language_code": config.LANG_EN,
        "target_language_code": config.LANG_TE,
    }
    resp = _request(
        "POST", config.SARVAM_TRANSLATE_URL,
        headers={**_headers(), "Content-Type": "application/json"},
        json=payload, sleep=sleep,
    )
    data = resp.json()
    translated = (data.get("translated_text") or "").strip()
    if not translated:
        raise SarvamError(f"Translate returned empty text: {data}")
    return translated


def tts(text: str, sleep=time.sleep) -> bytes:
    """Telugu text → WAV audio bytes via Bulbul."""
    if len(text) > config.MAX_TTS_CHARS:
        text = text[: config.MAX_TTS_CHARS]
    payload = {
        "text": text,
        "target_language_code": config.LANG_TE,
        "model": config.SARVAM_TTS_MODEL,
        "output_audio_codec": "wav",
    }
    resp = _request(
        "POST", config.SARVAM_TTS_URL,
        headers={**_headers(), "Content-Type": "application/json"},
        json=payload, sleep=sleep,
    )
    data = resp.json()
    audios = data.get("audios") or []
    if not audios:
        raise SarvamError(f"TTS returned no audio: {data}")
    return base64.b64decode(audios[0])


def stt(wav_path: str, sleep=time.sleep) -> str:
    """Telugu WAV file → Telugu transcript via Saaras (the competing model)."""
    with open(wav_path, "rb") as fh:
        files = {"file": (os.path.basename(wav_path), fh, "audio/wav")}
        data = {"model": config.SARVAM_STT_MODEL, "language_code": config.LANG_TE}
        resp = _request(
            "POST", config.SARVAM_STT_URL,
            headers=_headers(), files=files, data=data, sleep=sleep,
        )
    return (resp.json().get("transcript") or "").strip()

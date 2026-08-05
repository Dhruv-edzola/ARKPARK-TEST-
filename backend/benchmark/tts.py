"""
Speech synthesis for the benchmark corpus, via ai4bharat/IndicF5.

IndicF5 replaces Sarvam TTS for two reasons. The blocking one: Bulbul has no Assamese
voice, so it cannot cover this evaluation's languages. The better one: the synthesizer is
from neither the publisher of the models under test nor any comparator, so no model is
transcribing audio produced by its own family.

IndicF5 is voice-cloning style — it needs a reference clip plus that clip's exact
transcript. We deliberately use ONE clip (config.INDICF5_REF_FILE, a Punjabi
prompt shipped in the repo) for all three target languages, because the model is
cross-lingual: the same speaker renders Odia and Assamese alike. That is experimental
control, not laziness — it means a WER difference between languages cannot be blamed on a
different voice, speaking rate or recording condition.

The reference clip is downloaded once into data/tts_refs/ and reused, so repeat
runs need no network for it.

Heavy imports live inside functions so the offline tests stay torch-free.
"""

import contextlib
import hashlib
import io
import json
import logging
import threading
import time
from pathlib import Path

from . import config, runtime

logger = logging.getLogger(__name__)

_MODEL = None
_LOAD_LOCK = threading.Lock()
# One synthesis at a time: a single diffusion-style model instance is not
# concurrency-safe, and it shares the device with ASR.
_INFER_LOCK = threading.Lock()


class TTSError(RuntimeError):
    """Raised when synthesis fails or produces no audio."""


def reference_clip() -> Path:
    """Path to the cached IndicF5 reference clip, downloading it on first use."""
    local = config.TTS_REF_DIR / Path(config.INDICF5_REF_FILE).name
    if local.exists() and local.stat().st_size > 0:
        return local

    from huggingface_hub import hf_hub_download

    runtime.warn_if_gated_without_token(config.INDICF5_REPO)
    config.TTS_REF_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Fetching IndicF5 reference clip %s ...", config.INDICF5_REF_FILE)
    fetched = hf_hub_download(
        repo_id=config.INDICF5_REPO,
        filename=config.INDICF5_REF_FILE,
        token=runtime.hf_token(),
    )
    local.write_bytes(Path(fetched).read_bytes())
    return local


@contextlib.contextmanager
def _meta_tolerant_module_to():
    """Let ``Module.to`` be a no-op on a module whose parameters are still meta tensors.

    Needed to load IndicF5 at all on transformers 4.45+. `from_pretrained` builds a
    remote-code model inside an empty-weights context (parameters on the ``meta`` device,
    materialised from the checkpoint afterwards), but IndicF5's ``__init__`` constructs two
    nested models — the Vocos vocoder and the F5 DiT — through ``f5_tts`` helpers that each
    call ``.to(device)`` while still inside that context. On meta tensors torch raises
    ``NotImplementedError: Cannot copy out of meta tensor``, so the load dies before any
    weight is read. Measured against transformers 4.57.6 and the current released IndicF5.

    Moving an empty module is meaningless, so swallowing it is the correct semantics rather
    than a workaround for one: the weights arrive from the checkpoint immediately after,
    and IndicF5's own ``forward`` calls ``.to(self.device)`` again once they are real.
    Verified after loading this way: 443 real parameters, none left on meta.

    Scoped to the load call and restored on exit — a global patch on ``nn.Module.to``
    would silently mask real device errors everywhere else in the harness.
    """
    import torch

    original = torch.nn.Module.to

    def tolerant(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except NotImplementedError as exc:
            if "meta tensor" not in str(exc):
                raise
            logger.debug("Skipping .to() on a still-empty module (%s)",
                         type(self).__name__)
            return self

    torch.nn.Module.to = tolerant
    try:
        yield
    finally:
        torch.nn.Module.to = original


def _load():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _LOAD_LOCK:
        if _MODEL is not None:
            return _MODEL
        from transformers import AutoModel

        runtime.warn_if_gated_without_token(config.INDICF5_REPO)
        device = runtime.resolve_device()
        t0 = time.perf_counter()
        logger.info("Loading %s on %s ...", config.INDICF5_REPO, device)
        with _meta_tolerant_module_to():
            model = AutoModel.from_pretrained(config.INDICF5_REPO,
                                              trust_remote_code=True)
        try:
            model = model.to(device)
        except Exception:  # noqa: BLE001 — remote-code wrapper may not be an nn.Module
            logger.warning("IndicF5 does not support .to(%s); using its own placement.",
                           device)
        _MODEL = (model, device)
        logger.info("Loaded IndicF5 in %.1fs", time.perf_counter() - t0)
        return _MODEL


def _to_wav_bytes(audio) -> bytes:
    """Pack IndicF5's numpy output into WAV bytes at its native sample rate."""
    import numpy as np
    import soundfile as sf

    audio = np.asarray(audio)
    # IndicF5 may emit int16; scale to float32 in [-1, 1] as its model card does.
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    else:
        audio = audio.astype(np.float32)
    if audio.size == 0:
        raise TTSError("IndicF5 returned empty audio.")

    buf = io.BytesIO()
    sf.write(buf, audio, samplerate=config.INDICF5_SAMPLE_RATE, format="WAV")
    return buf.getvalue()


def synthesize(text: str, lang: str) -> tuple[bytes, float]:
    """Synthesize ``text`` in ``lang``. Returns (wav_bytes, elapsed_seconds).

    ``lang`` is accepted for validation and logging; IndicF5 infers the script from
    the text itself, so there is no per-language voice to select.
    """
    config.lang_cfg(lang)                      # validate early, clear error
    if not text.strip():
        raise TTSError("Refusing to synthesize empty text.")
    if len(text) > config.MAX_TTS_CHARS:
        text = text[: config.MAX_TTS_CHARS]

    model, _device = _load()
    ref_path = reference_clip()

    t0 = time.perf_counter()
    with _INFER_LOCK:
        audio = model(
            text,
            ref_audio_path=str(ref_path),
            ref_text=config.INDICF5_REF_TEXT,
        )
    elapsed = time.perf_counter() - t0
    return _to_wav_bytes(audio), elapsed


def _cache_paths(text: str, lang: str) -> tuple[Path, Path]:
    """Where a synthesis of ``text`` in ``lang`` is cached, keyed by content."""
    digest = hashlib.blake2b(f"{lang}\x00{text}".encode("utf-8"),
                             digest_size=12).hexdigest()
    base = config.CACHE_DIR / "tts" / lang
    return base / f"{digest}.wav", base / f"{digest}.json"


def synthesize_cached(text: str, lang: str) -> tuple[bytes, float, bool]:
    """Synthesize once per (text, language) and reuse the audio. Returns
    ``(wav_bytes, synthesis_seconds, was_cached)``.

    This is not only a speed-up, though it is a large one: Track A runs the same sentence
    under every acoustic condition, so without a cache a 10-condition matrix synthesizes
    each sentence ten times — at ~53 s per synthesis on CPU, most of the evaluation's
    runtime.

    It is also what makes the robustness measurement mean what section 9 says it means.
    That section compares each condition against the clean baseline and scores the
    *degradation slope*, which is only a property of the condition if every condition
    starts from **the same** clean recording. Re-synthesizing per condition would fold any
    run-to-run variation in the synthesizer into the slope, and IndicF5 is a
    diffusion-style model with no seed argument exposed, so that variation cannot be
    assumed away.

    ``synthesis_seconds`` is the time the audio actually took to produce, replayed from
    the sidecar on a cache hit rather than reported as ~0 — the number stays a real
    measurement of synthesis rather than a measurement of a file read.
    """
    wav_path, meta_path = _cache_paths(text, lang)
    if wav_path.exists() and wav_path.stat().st_size > 0:
        elapsed = 0.0
        try:
            elapsed = float(json.loads(meta_path.read_text(encoding="utf-8"))["seconds"])
        except (OSError, ValueError, KeyError):
            pass
        return wav_path.read_bytes(), elapsed, True

    wav, elapsed = synthesize(text, lang)
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path.write_bytes(wav)
    meta_path.write_text(json.dumps({"seconds": round(elapsed, 3), "lang": lang,
                                     "chars": len(text)}), encoding="utf-8")
    return wav, elapsed, False


def prewarm() -> str:
    """Load the model and fetch the reference clip before the worker pool starts."""
    _, device = _load()
    reference_clip()
    return device

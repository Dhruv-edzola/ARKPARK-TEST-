"""
whisper-large-v3-vaani-odia — ARTPARK's Whisper fine-tune.

`ARTPARK-IISc/whisper-large-v3-vaani-odia` is a ~2B-parameter fine-tune of
`openai/whisper-large-v3`, Apache 2.0, and — unlike the other two subjects — **not
gated**, so it downloads without a token.

Two deliberate departures from the card's example:

**We use the model directly, not `pipeline`.** The card's snippet returns
``{"text": ...}`` and nothing else. Confidence is a required part of this evaluation, and
the only way to get it from an autoregressive decoder is
``generate(output_scores=True, return_dict_in_generate=True)`` followed by a mean token
log-probability. A pipeline gives no access to that.

**We keep the card's `forced_decoder_ids = None`.** The card sets it on both the config
and the generation config; a fine-tune that has learned its target language does not need
the prompt tokens, and leaving them in place can make the model emit language/task tokens
as text.

Confidence caveat, which §7 of the report states explicitly: this is a mean per-token
log-probability squashed into 0–1. That is a *different quantity* from a transducer's
hypothesis score, so it is reported per model and never used to rank models against each
other on calibration.

Whisper is also known to hallucinate fluent text on silence and noise. `erroranalysis`
already detects runaway output, and §9/§10 are where that shows up if it happens.

Heavy imports are inside the functions so the offline suite stays torch-free.
"""

import logging
import math
import threading
import time
from typing import Optional

from . import config, runtime, sysmetrics

logger = logging.getLogger(__name__)

_MODEL = None
_LOAD_LOCK = threading.Lock()

# What the first real transcription revealed. Kept separate from capabilities() because
# these are observations, not declarations: whether generate() actually returns per-token
# scores depends on the installed transformers version, which warns that output_scores
# "may be ignored". None means the question has not been answered yet.
_OBSERVED: dict = {}

# Whisper's feature extractor is built for 16 kHz; anything else must be resampled.
SAMPLE_RATE = 16000
# The card's example chunks at 30 s, which is also Whisper's native window.
CHUNK_LENGTH_SEC = 30
MAX_NEW_TOKENS = 440


class WhisperError(RuntimeError):
    """Raised when the Whisper checkpoint cannot be loaded or driven."""


def _repo() -> str:
    return config.MODELS["whisper_odia"]["repo"]


def _load():
    """Lazy thread-locked singleton: processor + model on the resolved device."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _LOAD_LOCK:
        if _MODEL is not None:
            return _MODEL

        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        repo = _repo()
        device = runtime.resolve_device()
        token = runtime.hf_token()          # not required — this repo is public
        t0 = time.perf_counter()
        logger.info("Loading %s on %s ...", repo, device)

        processor = WhisperProcessor.from_pretrained(repo, token=token)
        model = WhisperForConditionalGeneration.from_pretrained(
            repo, token=token,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        )
        model = model.to(device).eval()

        # As the card directs. A fine-tune that has learned its language does not need
        # the prompt tokens, and leaving them set can surface them as output text.
        model.config.forced_decoder_ids = None
        model.generation_config.forced_decoder_ids = None

        elapsed = time.perf_counter() - t0
        sysmetrics.record_load("whisper_odia", elapsed)
        logger.info("Loaded Whisper in %.1fs on %s", elapsed, device)
        _MODEL = (processor, model, device)
        return _MODEL


def _load_audio(wav_path: str):
    """Read a WAV as mono float32 at 16 kHz."""
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if getattr(data, "ndim", 1) > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        from scipy import signal as sps

        data = sps.resample_poly(data, SAMPLE_RATE, sr).astype(np.float32)
    return np.ascontiguousarray(data, dtype=np.float32)


def _mean_logprob(scores, sequences, model) -> Optional[float]:
    """Mean log-probability of the generated tokens.

    ``scores`` is one logits array per generated step. We take the log-softmax at each
    step, pick the token that was actually emitted, and average — skipping special tokens
    so padding and end-of-sequence do not dominate a short utterance.

    Uses numpy rather than torch deliberately: torch tensors convert via ``__array__``, so
    this stays testable in the fast offline suite, which is torch-free by policy.

    Returns None rather than a fabricated value when nothing usable was generated.
    """
    import numpy as np

    if not scores:
        return None
    try:
        # sequences includes the decoder prompt; the generated part is the tail.
        gen = np.asarray(sequences[0])[-len(scores):]
        special = set(getattr(model.generation_config, "suppress_tokens", None) or [])
        for attr in ("eos_token_id", "pad_token_id", "decoder_start_token_id"):
            tok = getattr(model.generation_config, attr, None)
            if isinstance(tok, int):
                special.add(tok)

        total, count = 0.0, 0
        for step, logits in enumerate(scores):
            token = int(gen[step])
            if token in special:
                continue
            row = np.asarray(logits, dtype=np.float64)
            row = row[0] if row.ndim > 1 else row
            # log-softmax, shifted for numerical stability
            shifted = row - row.max()
            logprob = shifted[token] - np.log(np.exp(shifted).sum())
            total += float(logprob)
            count += 1
        if not count:
            return None
        return total / count
    except Exception as exc:  # noqa: BLE001 — a shape surprise must not kill the run
        logger.debug("Could not compute Whisper confidence: %s", exc)
        return None


def _to_confidence(mean_logprob: Optional[float]) -> Optional[float]:
    """Squash a mean token log-probability into 0-1.

    ``exp`` of the mean log-probability is the geometric-mean per-token probability, which
    is already in 0-1 and is the natural reading: "how likely was each token it chose, on
    average". No arbitrary scaling.
    """
    if mean_logprob is None:
        return None
    return round(min(1.0, max(0.0, math.exp(mean_logprob))), 4)


def transcribe(
    wav_path: str, lang: str, decoder: str = "default"
) -> tuple[str, Optional[float], float]:
    """Transcribe one WAV. Returns (text, confidence, seconds).

    ``decoder`` is accepted for interface parity with the other engines and ignored —
    Whisper has a single autoregressive decode path.
    """
    if lang not in config.MODELS["whisper_odia"]["languages"]:
        raise WhisperError(
            f"{_repo()} is published for "
            f"{', '.join(config.lang_name(l) for l in config.MODELS['whisper_odia']['languages'])}"
            f" and was not asked to transcribe {config.lang_name(lang)}."
        )

    import torch

    processor, model, device = _load()
    audio = _load_audio(wav_path)

    inputs = processor(
        audio, sampling_rate=SAMPLE_RATE, return_tensors="pt",
        # Whisper pads/truncates to its 30 s window internally.
        truncation=False, padding="longest", return_attention_mask=True,
    )
    features = inputs.input_features.to(device)
    if model.dtype != features.dtype:
        features = features.to(model.dtype)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            features,
            max_new_tokens=MAX_NEW_TOKENS,
            output_scores=True,
            return_dict_in_generate=True,
        )
    elapsed = time.perf_counter() - t0

    text = processor.batch_decode(out.sequences, skip_special_tokens=True)[0].strip()
    confidence = _to_confidence(
        _mean_logprob(list(getattr(out, "scores", []) or []), out.sequences, model)
    )
    # Record what generation actually yielded, the way sravaani.py does. `generate` warns
    # that `output_scores` "may be ignored" on some transformers versions, so whether a
    # score comes back is a runtime fact about this install, not something the card or
    # this module can promise. Without recording it, the report's capability table said
    # "unknown" for a question the very first transcription answers.
    caps = capabilities()
    if _OBSERVED.get("confidence_available") is None:
        _OBSERVED["confidence_available"] = confidence is not None
        _OBSERVED["confidence_field"] = (
            "generation_scores" if confidence is not None else None)
        if confidence is None:
            logger.warning(
                "%s returned no usable confidence: generate(output_scores=True) yielded "
                "no per-token scores. Confidence analysis will be reported as "
                "unavailable for this model.", caps["repo"])
    return text, confidence, elapsed


def capabilities() -> dict:
    """What this engine can do, for the report's appendix and the status matrix.

    ``confidence_available`` stays None until a transcription has actually run — an
    unanswered question, not a claim in either direction.
    """
    return {
        "repo": _repo(),
        "gated": False,
        "decoders": ["default"],
        "decoder_selectable": False,
        "decoder_note": "Whisper has a single autoregressive decode path; there is no "
                        "decoder to select.",
        "confidence_mechanism": "mean per-token log-probability from generation scores, "
                                "exponentiated to a geometric-mean token probability",
        "chunking": f"{CHUNK_LENGTH_SEC}s window (Whisper native)",
        "sample_rate": SAMPLE_RATE,
        "confidence_available": _OBSERVED.get("confidence_available"),
        "confidence_field": _OBSERVED.get("confidence_field"),
    }


def prewarm() -> str:
    """Load before the worker pool starts. Returns the device."""
    _processor, _model, device = _load()
    return device

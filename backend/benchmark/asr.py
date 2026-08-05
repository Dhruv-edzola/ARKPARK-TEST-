"""
ASR model registry — one uniform ``transcribe`` surface over every system under test.

Engines:
  * sravaani       — ARTPARK-IISc/SraVaani-1.0, the SUBJECT of the production
    evaluation. 430M FastConformer, hybrid TDT-CTC, 63 languages. Delegates to
    sravaani.py, which probes the wrapper's real capabilities rather than assuming
    them.
  * indicconformer — ai4bharat/indic-conformer-600m-multilingual, a single gated
    checkpoint covering all 22 Indic languages with a hybrid CTC/RNNT head. CTC is
    the default decoder because it is one forward pass rather than an
    autoregressive transducer loop, which is the real speed win on this model.
  * sarvam         — hosted Saaras STT, the comparator. Delegates to sarvam.stt.
  * vaani          — ARTPARK-IISc Vaani-FastConformer, one NeMo checkpoint PER
    language. `Vaani-FastConformer-Odia` is one of the three subjects; ARTPARK
    publishes no Assamese sibling, which is why Assamese is served by SraVaani alone.

``transcribe`` always returns ``(text, confidence, seconds)``. Only Vaani exposes a
usable score, so confidence is None elsewhere — the report does not chart it.

Everything heavy is imported inside functions, so the offline tests can import
this module without pulling in torch, transformers or nemo.
"""

import logging
import threading
import time
from typing import Optional

from . import config, runtime, sarvam

logger = logging.getLogger(__name__)

# The GPU is a shared, non-reentrant resource. One lock covers every local model
# (IndicConformer and Vaani both) because they contend for the same device, not
# merely for their own weights.
GPU_LOCK = threading.Lock()

_CONFORMER = None
_VAANI: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()


# ── IndicConformer ────────────────────────────────────────────────────────────
def _load_conformer():
    global _CONFORMER
    if _CONFORMER is not None:
        return _CONFORMER
    with _LOAD_LOCK:
        if _CONFORMER is not None:
            return _CONFORMER
        from transformers import AutoModel

        repo = config.MODELS["indicconformer"]["repo"]
        runtime.warn_if_gated_without_token(repo)
        device = runtime.resolve_device()
        t0 = time.perf_counter()
        logger.info("Loading %s on %s ...", repo, device)
        model = AutoModel.from_pretrained(repo, trust_remote_code=True)
        try:
            model = model.to(device)
        except Exception:  # noqa: BLE001 — some remote-code wrappers aren't nn.Module
            logger.warning("%s does not support .to(%s); using its own placement.",
                           repo, device)
        _CONFORMER = (model, device)
        logger.info("Loaded IndicConformer in %.1fs", time.perf_counter() - t0)
        return _CONFORMER


def _load_wav(wav_path: str):
    """Load a WAV as a mono (1, N) 16 kHz tensor, which is what IndicConformer wants."""
    import torch
    import torchaudio

    wav, sr = torchaudio.load(wav_path)
    wav = torch.mean(wav, dim=0, keepdim=True)      # → (1, num_samples)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(wav)
    return wav


def _transcribe_conformer(wav_path: str, lang: str, decoder: str) -> tuple[str, None, float]:
    model, _device = _load_conformer()
    lang_id = config.lang_cfg(lang)["conformer"]
    wav = _load_wav(wav_path)

    t0 = time.perf_counter()
    out = model(wav, lang_id, decoder)
    elapsed = time.perf_counter() - t0

    # The remote code returns either a string or a single-element list.
    if isinstance(out, (list, tuple)):
        out = out[0] if out else ""
    return str(out).strip(), None, elapsed


# ── Vaani (ARTPARK-IISc FastConformer) ────────────────────────────────────────
def _load_vaani(lang: str):
    if lang in _VAANI:
        return _VAANI[lang]
    with _LOAD_LOCK:
        if lang in _VAANI:
            return _VAANI[lang]
        repo = config.lang_cfg(lang)["vaani_repo"]
        if not repo:
            raise ValueError(
                f"No Vaani checkpoint exists for {config.lang_name(lang)}. "
                "ARTPARK-IISc publishes Vaani-FastConformer for Hindi, Kannada, "
                "Telugu, Odia and Malayalam only — there is no Assamese "
                "checkpoint."
            )
        import nemo.collections.asr as nemo_asr

        runtime.warn_if_gated_without_token(repo)
        device = runtime.resolve_device()
        logger.info("Loading %s on %s ...", repo, device)
        model = nemo_asr.models.ASRModel.from_pretrained(
            model_name=repo, map_location=device
        )
        model.eval()
        _disable_cuda_graph_decoder(model)
        _VAANI[lang] = model
        return model


def _disable_cuda_graph_decoder(model) -> None:
    """Windows-only workaround, carried over from backend/model.py.

    This TDT/RNNT model's CUDA-graph decoder fails with "CUDA error: invalid
    argument" during graph capture on Windows; the crash surfaces misleadingly as a
    WinError 32 on temp cleanup. Do not remove.
    """
    try:
        cfg = model.cfg.decoding
        if hasattr(cfg, "greedy"):
            cfg.greedy.use_cuda_graph_decoder = False
            cfg.greedy.loop_labels = True
        model.change_decoding_strategy(cfg)
    except Exception as exc:  # noqa: BLE001 — best-effort; only matters on Windows CUDA
        logger.debug("Could not disable CUDA graph decoder: %s", exc)


def _transcribe_vaani(wav_path: str, lang: str, _decoder: str) -> tuple[str, Optional[float], float]:
    import math

    import torch

    model = _load_vaani(lang)
    t0 = time.perf_counter()
    with torch.inference_mode():
        hyps = model.transcribe([wav_path], return_hypotheses=True, batch_size=1)
    elapsed = time.perf_counter() - t0

    if isinstance(hyps, tuple):          # some NeMo versions return (best, all)
        hyps = hyps[0]
    hyp = hyps[0]
    text = (getattr(hyp, "text", None) or str(hyp)).strip()

    confidence = None
    score = getattr(hyp, "score", None)
    if score is not None and text:
        confidence = round(1.0 / (1.0 + math.exp(-score / len(text))), 3)
    return text, confidence, elapsed


# ── Public surface ────────────────────────────────────────────────────────────
def transcribe(
    wav_path: str, lang: str, model_key: str, decoder: str = config.DEFAULT_DECODER
) -> tuple[str, Optional[float], float]:
    """Transcribe one WAV with one model. Returns (text, confidence, seconds).

    ``seconds`` times the inference call only — never the wait for GPU_LOCK, which
    the caller measures separately. Conflating the two would make ASR latency look
    worse purely because another worker was busy.
    """
    engine = config.model_cfg(model_key)["engine"]
    if lang not in config.model_cfg(model_key)["languages"]:
        raise ValueError(
            f"{config.model_cfg(model_key)['label']} does not support "
            f"{config.lang_name(lang)}."
        )

    if engine == "sarvam":
        text, elapsed = sarvam.stt(wav_path, lang)
        return text, None, elapsed
    if engine == "sravaani":
        from . import sravaani

        return sravaani.transcribe(wav_path, lang, decoder)
    if engine == "whisper":
        from . import whisper

        return whisper.transcribe(wav_path, lang, decoder)
    if engine == "indicconformer":
        return _transcribe_conformer(wav_path, lang, decoder)
    if engine == "vaani":
        return _transcribe_vaani(wav_path, lang, decoder)
    raise ValueError(f"Unknown ASR engine {engine!r} for model {model_key!r}")


def available_decoders(model_key: str) -> list[str]:
    """Which decoders ``model_key`` can genuinely be run with.

    Every engine is asked; none is assumed. Only SraVaani ships a hybrid head worth
    probing, and even it turned out not to expose a choice — the rest have exactly one
    decode path and *ignore* the decoder argument entirely. Trusting the requested list
    for them meant a run with the default ``--decoders tdt,ctc`` transcribed each of them
    twice and stored the two identical outputs as ``model:tdt`` and ``model:ctc``, which
    doubles the run's cost and hands the report two series to present as a decoder
    comparison that never happened.
    """
    engine = config.model_cfg(model_key)["engine"]
    if engine == "sravaani":
        from . import sravaani

        return list(sravaani.available_decoders())
    if engine == "vaani":
        # NeMo RNNT checkpoint: _transcribe_vaani takes the argument and discards it.
        return ["default"]
    if engine == "whisper":
        # A single autoregressive decode path; whisper.transcribe documents the argument
        # as accepted for interface parity and ignored.
        return ["default"]
    if engine == "indicconformer":
        # The remote code does take a decoder id and honours it (CTC vs RNNT heads).
        return list(config.DEFAULT_DECODERS)
    return ["default"]


def is_local(model_key: str) -> bool:
    """True if this model runs on our own device and must hold GPU_LOCK."""
    return config.model_cfg(model_key)["engine"] in (
        "sravaani", "whisper", "vaani", "indicconformer"
    )


def prewarm(model_keys: list[str], langs: list[str]) -> str:
    """Load every local model once before the worker pool starts.

    Returns the device the models actually landed on, so the startup banner
    reflects reality rather than merely whether CUDA exists.
    """
    device = "cpu"
    for key in model_keys:
        engine = config.model_cfg(key)["engine"]
        if engine == "sravaani":
            from . import sravaani

            device = sravaani.prewarm()
        elif engine == "whisper":
            from . import whisper

            device = whisper.prewarm()
        elif engine == "indicconformer":
            _, device = _load_conformer()
        elif engine == "vaani":
            for lang in langs:
                if config.lang_cfg(lang)["vaani_repo"]:
                    _load_vaani(lang)
            device = runtime.resolve_device()
    return device

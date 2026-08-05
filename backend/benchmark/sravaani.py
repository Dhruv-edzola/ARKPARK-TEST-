"""
SraVaani 1.0 — the subject model of this evaluation.

``ARTPARK-IISc/SraVaani-1.0`` is a ~430M FastConformer with a hybrid TDT-CTC
decoder, shipped as TorchScript (``model-asr.fp16.ts``) behind custom modeling code
loaded via ``trust_remote_code``. It covers 63 Indian languages including all three
under test. Gated: needs ``HF_TOKEN`` plus accepted terms.

    model = AutoModel.from_pretrained(repo, trust_remote_code=True, token=...)
    hyps = model.transcribe(fpath, return_hypotheses=True)

**This module probes rather than assumes.** Three things the model card does not
state decide what the report can claim. The repo's own source was read on 2026-07-29
with an accepted-gate token, which answers the first two on paper — but the probe still
runs, because what the loaded object does is the only thing worth reporting:

  1. **Whether the TDT and CTC heads are separately selectable.** The released
     ``modeling_sravaani.py`` is a TDT-only wrapper: class ``SraVaaniTDTModel``,
     ``model_type: sravaani_tdt``, greedy TDT decode over the exported TorchScript
     encoder + decoder_joint graphs, and ``transcribe(audio, batch_size,
     return_hypotheses, timestamps, **kwargs)`` with no decoder argument. **The card
     advertises a hybrid TDT-CTC decoder; the release exposes no way to reach the CTC
     head.** `capabilities()` still tries every mechanism a NeMo-derived wrapper
     plausibly exposes, and reports which, if any, worked.
  2. **Whether hypotheses carry a usable confidence.** They do not. ``Hypothesis``
     declares ``score: float = 0.0`` and ``transcribe`` never assigns it, so the field
     is always exactly zero — present, and therefore more dangerous than absent. See
     `_extract_confidence`, which treats an exact 0.0 as unset. §7 of the report and 10
     points of the readiness score depend on this, so it is a finding, not a workaround.
  3. **Whether transcribe takes a language argument at all**, or auto-detects. It takes
     none: the model identifies the language itself.

Whatever we find is recorded in `capabilities()` and surfaced in the report. If a
capability is absent it is reported as absent — a decoder comparison we could not
run is a documented limitation, not something to quietly paper over by running the
same decoder twice.

Note the model card's own example snippet says ``ARTPARK-IISc/SraVaani``, which does
not resolve. The correct id is in ``config.subject_cfg("sravaani")["repo"]``.
"""

import inspect
import logging
import math
import threading
import time
from typing import Optional

from . import config, runtime, sysmetrics

logger = logging.getLogger(__name__)

_MODEL = None
_CAPS: Optional[dict] = None
_LOAD_LOCK = threading.Lock()

# Attribute names a NeMo-derived hybrid wrapper might use to select the decoder,
# in the order we try them.
_DECODER_ATTRS = ("cur_decoder", "decoder_type", "decoding_type", "active_decoder")
_DECODER_METHODS = ("change_decoding_strategy", "set_decoder", "set_decoding")

# Fields a hypothesis object might carry a score in.
_SCORE_FIELDS = ("score", "confidence", "logprob", "log_prob", "avg_logprob",
                 "total_logprob")


class SraVaaniError(RuntimeError):
    """Raised when the subject model cannot be loaded or driven."""


# ── loading ──────────────────────────────────────────────────────────────────
def _load():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    with _LOAD_LOCK:
        if _MODEL is not None:
            return _MODEL

        from transformers import AutoModel

        repo = config.subject_cfg("sravaani")["repo"]
        token = runtime.hf_token()
        if not token:
            raise SraVaaniError(
                f"{repo} is gated and HF_TOKEN is not set. Add HF_TOKEN to "
                "backend/.env and accept the model terms on huggingface.co as that "
                "token's owner, or the download returns 401."
            )
        device = runtime.resolve_device()
        logger.info("Loading %s on %s ...", repo, device)
        t0 = time.perf_counter()
        model = AutoModel.from_pretrained(repo, trust_remote_code=True, token=token)
        try:
            model = model.to(device)
        except Exception:  # noqa: BLE001 — TorchScript wrappers may place themselves
            logger.warning("%s does not support .to(%s); using its own placement.",
                           repo, device)
        try:
            model = model.eval()
        except Exception:  # noqa: BLE001
            pass

        elapsed = time.perf_counter() - t0
        sysmetrics.record_load("sravaani", elapsed)
        logger.info("Loaded SraVaani in %.1fs on %s", elapsed, device)
        _MODEL = (model, device)
        return _MODEL


# ── capability probing ───────────────────────────────────────────────────────
def _transcribe_signature(model) -> set[str]:
    try:
        return set(inspect.signature(model.transcribe).parameters)
    except (TypeError, ValueError):
        return set()


_FRAMEWORK_MODULES = ("transformers.", "torch.", "torch_", "builtins")


def _defined_by_model_code(model, name: str) -> bool:
    """True only if ``name`` comes from the model's OWN class, not a framework base.

    Measured on 2026-07-30: ``transformers.PreTrainedModel`` defines ``set_decoder``,
    a generic accessor for encoder-decoder modules. SraVaani inherits it, accepts
    ``set_decoder("ctc")`` without complaint, returns None and changes nothing — so a
    bare ``callable(getattr(model, "set_decoder"))`` probe reported the TDT and CTC heads
    as separately selectable when they are not. The harness would then have transcribed
    every utterance twice and presented two identical result sets as a decoder
    comparison. A framework API a model merely inherits is not a capability.
    """
    cls = type(model)
    owner = next((k for k in cls.__mro__ if name in k.__dict__), None)
    if owner is None:
        return False
    module = getattr(owner, "__module__", "") or ""
    return not module.startswith(_FRAMEWORK_MODULES)


def _probe_decoders(model) -> tuple[list[str], Optional[str], str]:
    """Work out which decoders we can actually select, and how.

    Returns (available_decoders, mechanism, note). A single-element list means the
    heads are not separately addressable and no decoder comparison is possible.

    Every mechanism must be defined by the model's own modeling code — see
    `_defined_by_model_code`. Presence in the framework base class is not selectability.
    """
    params = _transcribe_signature(model)

    # 1. A decoder keyword on transcribe itself.
    for kw in ("decoder", "decoder_type", "cur_decoder", "decoding"):
        if kw in params:
            return (list(config.DEFAULT_DECODERS), f"transcribe(..., {kw}=)",
                    f"transcribe accepts a {kw!r} argument")

    # 2. A settable attribute the model's own class defines.
    for attr in _DECODER_ATTRS:
        if hasattr(model, attr) and _defined_by_model_code(model, attr):
            current = getattr(model, attr, None)
            return (list(config.DEFAULT_DECODERS), f"attribute:{attr}",
                    f"model.{attr} is present (currently {current!r})")

    # 3. A decoding-strategy method the model's own class defines.
    for meth in _DECODER_METHODS:
        if callable(getattr(model, meth, None)) and _defined_by_model_code(model, meth):
            return (list(config.DEFAULT_DECODERS), f"method:{meth}",
                    f"model.{meth}() is available")

    return (["default"], None,
            "No decoder-selection mechanism found on the wrapper. The artifact is "
            "TorchScript, so the decode path is most likely fixed in the trace. "
            "TDT-vs-CTC cannot be compared and is reported as a limitation.")


def _apply_decoder(model, decoder: str, mechanism: Optional[str]) -> bool:
    """Select a decoder. Returns whether the selection was actually applied."""
    if not mechanism or decoder == "default":
        return False
    try:
        if mechanism.startswith("attribute:"):
            setattr(model, mechanism.split(":", 1)[1], decoder)
            return True
        if mechanism.startswith("method:"):
            getattr(model, mechanism.split(":", 1)[1])(decoder)
            return True
    except Exception as exc:  # noqa: BLE001 — probe said it existed; it may still reject
        logger.warning("Could not select decoder %r via %s: %s", decoder, mechanism, exc)
    return False


def _extract_confidence(hyp, text: str):
    """Pull a 0-1 confidence out of a hypothesis object, or None.

    Scores may be raw log-probabilities (unbounded, negative) or already
    normalised. A value inside [0, 1] is taken as-is; anything else is treated as a
    length-normalised log-prob and squashed with a sigmoid, matching the approach
    in backend/model.py. Returns None rather than a fabricated number when nothing
    usable is present — a constant or invented confidence would silently corrupt
    the calibration analysis.

    An **exact** 0.0 is treated as unset, not as a confidence of zero. Verified against
    the released ``modeling_sravaani.py`` on 2026-07-29: its ``Hypothesis`` dataclass
    declares ``score: float = 0.0`` and ``transcribe`` constructs hypotheses as
    ``Hypothesis(text=..., y_sequence=...)`` without ever assigning ``score``. So the
    field is present and always zero. Reading that as a real measurement is what would
    put a constant into every calibration figure; as a log-prob it would also mean every
    token was predicted with probability exactly 1, which no ASR model does.
    """
    for field in _SCORE_FIELDS:
        raw = getattr(hyp, field, None)
        if raw is None and isinstance(hyp, dict):
            raw = hyp.get(field)
        if raw is None:
            continue
        try:
            val = float(raw)
        except (TypeError, ValueError):
            continue
        if val == 0.0:
            continue                     # an unassigned dataclass default, not a score
        if 0.0 <= val <= 1.0:
            return round(val, 4), field
        if text:
            return round(1.0 / (1.0 + math.exp(-val / max(1, len(text)))), 4), field
    return None, None


def capabilities() -> dict:
    """Load the model and report what it can actually do. Cached."""
    global _CAPS
    if _CAPS is not None:
        return _CAPS
    model, device = _load()
    params = _transcribe_signature(model)
    decoders, mechanism, note = _probe_decoders(model)

    # Does transcribe want a language hint, or does it auto-detect?
    lang_kw = next((k for k in ("language", "lang", "language_id", "lang_id")
                    if k in params), None)

    _CAPS = {
        "repo": config.subject_cfg("sravaani")["repo"],
        "device": device,
        "transcribe_params": sorted(params),
        "decoders": decoders,
        "decoder_mechanism": mechanism,
        "decoder_note": note,
        "decoder_selectable": mechanism is not None,
        "language_kwarg": lang_kw,
        "language_note": (f"transcribe accepts {lang_kw!r}" if lang_kw else
                          "transcribe takes no language argument — the model "
                          "auto-detects, so language accuracy is the model's own "
                          "identification working, not a hint we supplied"),
        # filled in on the first real transcription
        "confidence_field": None,
        "confidence_available": None,
    }
    logger.info("SraVaani capabilities: decoders=%s mechanism=%s lang_kwarg=%s",
                decoders, mechanism, lang_kw)
    return _CAPS


def available_decoders() -> list[str]:
    return list(capabilities()["decoders"])


# ── transcription ────────────────────────────────────────────────────────────
def transcribe(
    wav_path: str, lang: str, decoder: str = config.DEFAULT_DECODER
) -> tuple[str, Optional[float], float]:
    """Transcribe one WAV. Returns (text, confidence, seconds).

    ``seconds`` times the inference call only — never the wait for a device lock,
    which the caller measures separately.
    """
    caps = capabilities()
    model, _device = _load()
    config.lang_cfg(lang)                       # validate early

    _apply_decoder(model, decoder, caps["decoder_mechanism"])

    kwargs = {"return_hypotheses": True}
    if caps["language_kwarg"]:
        kwargs[caps["language_kwarg"]] = config.lang_cfg(lang)["conformer"]
    if caps["decoder_mechanism"] and caps["decoder_mechanism"].startswith("transcribe("):
        kw = caps["decoder_mechanism"].split("(..., ")[1].rstrip("=)")
        kwargs[kw] = decoder

    t0 = time.perf_counter()
    try:
        out = model.transcribe(wav_path, **kwargs)
    except TypeError:
        # The wrapper rejected return_hypotheses or a probed kwarg — retry bare so a
        # signature surprise degrades to a plain transcript instead of failing.
        logger.debug("transcribe(%s) rejected kwargs; retrying bare", kwargs)
        out = model.transcribe(wav_path)
    elapsed = time.perf_counter() - t0

    text, confidence = _unpack(out, caps)
    return text, confidence, elapsed


def _unpack(out, caps: dict) -> tuple[str, Optional[float]]:
    """Normalise whatever transcribe returned into (text, confidence)."""
    if isinstance(out, tuple):          # some NeMo versions return (best, all)
        out = out[0]
    if isinstance(out, (list, tuple)):
        out = out[0] if out else ""

    if isinstance(out, str):
        if caps.get("confidence_available") is None:
            caps["confidence_available"] = False
            caps["confidence_field"] = None
        return out.strip(), None

    text = getattr(out, "text", None)
    if text is None and isinstance(out, dict):
        text = out.get("text")
    text = (text if text is not None else str(out)).strip()

    conf, field = _extract_confidence(out, text)
    if caps.get("confidence_available") is None:
        caps["confidence_available"] = conf is not None
        caps["confidence_field"] = field
        if conf is None:
            logger.warning(
                "SraVaani hypotheses carry no usable confidence score (looked for "
                "%s). The confidence analysis will be reported as unavailable.",
                ", ".join(_SCORE_FIELDS),
            )
    return text, conf


def prewarm() -> str:
    """Load and probe before the worker pool starts. Returns the device."""
    caps = capabilities()
    return caps["device"]

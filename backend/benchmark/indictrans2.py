"""
IndicTrans2 translation — the benchmark's ground-truth source.

Two directions, each a lazily-loaded thread-locked singleton:
  * en→indic  (config.IT2_EN_INDIC) produces the REFERENCE text that gets
    synthesized into speech. This is the ground truth every ASR model is scored
    against, which is the whole reason it is not Sarvam any more: previously
    Sarvam authored the reference, voiced it, and then transcribed its own voice.
Using a translation model rather than an LLM to author the reference is deliberate: it
is deterministic, so the ground truth is identical on every rerun and adds no sampling
variance to the measurement.

The indic→en direction (config.IT2_INDIC_EN) is still configured but no longer used.
Back-translation existed to feed a semantic judge, and that judge was removed when the
evaluation moved to objective metrics; keeping the constant means a future
meaning-preservation section would not need to rediscover it.

IndicProcessor is mandatory — it applies script normalization and injects the
language tag tokens. Calling the tokenizer directly produces garbage output.

Heavy imports (torch / transformers / IndicTransToolkit) are all inside functions
so importing this module stays free and the offline tests never pull in torch.
"""

import logging
import threading
import time
from typing import Optional

from . import config, runtime

logger = logging.getLogger(__name__)

# repo_id → (tokenizer, model, processor). Guarded by _LOAD_LOCK.
_CACHE: dict[str, tuple] = {}
_LOAD_LOCK = threading.Lock()

# Translation itself is serialized: a single HF model instance is not safe to call
# from several threads, and the benchmark runs --workers>1 for the network stages.
_INFER_LOCK = threading.Lock()


def _import_processor():
    """IndicProcessor moved modules between releases — try both paths."""
    try:
        from IndicTransToolkit.processor import IndicProcessor  # noqa: N813
    except ImportError:
        try:
            from IndicTransToolkit import IndicProcessor  # type: ignore  # noqa: N813
        except ImportError as exc:
            raise ImportError(
                "IndicTransToolkit is required for IndicTrans2 translation.\n"
                "  pip install IndicTransToolkit\n"
                "(source: https://github.com/VarunGumma/IndicTransToolkit — note it "
                "is no longer under the AI4Bharat org, and the older "
                "IndicTransTokenizer package is deprecated.)"
            ) from exc
    return IndicProcessor


def _load(repo_id: str):
    """Load and cache a tokenizer/model/processor triple for one direction."""
    if repo_id in _CACHE:
        return _CACHE[repo_id]
    with _LOAD_LOCK:
        if repo_id in _CACHE:                       # another thread won the race
            return _CACHE[repo_id]

        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        IndicProcessor = _import_processor()
        device = runtime.resolve_device()
        t0 = time.perf_counter()
        logger.info("Loading IndicTrans2 %s on %s ...", repo_id, device)

        tokenizer = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        # float16 and flash_attention_2 are CUDA-only; on CPU they either error or
        # silently destroy throughput, so only request them on a GPU.
        kwargs = {"trust_remote_code": True}
        if device == "cuda":
            kwargs["torch_dtype"] = torch.float16
        model = AutoModelForSeq2SeqLM.from_pretrained(repo_id, **kwargs)
        model = model.to(device).eval()

        entry = (tokenizer, model, IndicProcessor(inference=True), device)
        _CACHE[repo_id] = entry
        logger.info("Loaded %s in %.1fs", repo_id, time.perf_counter() - t0)
        return entry


# Whether the KV cache can be used. Flipped to False, once, if the remote modeling code
# turns out to predate the transformers Cache refactor — see _generate.
_USE_CACHE = True


def _generate(model, inputs):
    """Run generation, falling back to an uncached decode if the remote code needs it.

    IndicTrans2's `modeling_indictrans.py` reads `past_key_values[0][0].shape[2]`, which
    assumes the legacy tuple cache. transformers 4.45+ passes an `EncoderDecoderCache`
    whose first entry is None on the opening step, so that line raises
    ``AttributeError: 'NoneType' object has no attribute 'shape'`` — measured here on
    transformers 4.57.6 with the current released remote code.

    ``use_cache=False`` keeps `past_key_values` None, which the remote code's own
    ``if past_key_values is not None else 0`` guard handles correctly. It costs decode
    speed, not translation content: the text produced is the same, so the reference this
    harness scores against is unaffected. Only `latency.reference_sec` gets slower, and
    that is a pipeline-stage timing the report keeps separate from ASR inference.

    The fallback is attempted once and then latched, so the cost of discovering it is paid
    on a single utterance rather than on every one.
    """
    global _USE_CACHE
    kwargs = dict(min_length=0, max_length=config.IT2_MAX_LENGTH,
                  num_beams=config.IT2_NUM_BEAMS, num_return_sequences=1)
    try:
        return model.generate(**inputs, use_cache=_USE_CACHE, **kwargs)
    except AttributeError as exc:
        if not _USE_CACHE or "shape" not in str(exc):
            raise
        logger.warning(
            "IndicTrans2's remote modeling code is incompatible with this transformers "
            "version's cache objects (%s). Retrying with use_cache=False and using that "
            "for the rest of the run — slower to decode, identical output.", exc)
        _USE_CACHE = False
        return model.generate(**inputs, use_cache=False, **kwargs)


def translate_batch(
    texts: list[str], src_tag: str, tgt_tag: str, repo_id: Optional[str] = None
) -> tuple[list[str], float]:
    """Translate a batch of texts. Returns (translations, elapsed_seconds)."""
    if not texts:
        return [], 0.0
    if repo_id is None:
        repo_id = config.IT2_EN_INDIC if src_tag == config.SRC_TAG else config.IT2_INDIC_EN

    tokenizer, model, processor, device = _load(repo_id)

    import torch

    t0 = time.perf_counter()
    with _INFER_LOCK:
        batch = processor.preprocess_batch(texts, src_lang=src_tag, tgt_lang=tgt_tag)
        inputs = tokenizer(
            batch, truncation=True, padding="longest",
            return_tensors="pt", return_attention_mask=True,
        ).to(device)
        with torch.no_grad():
            tokens = _generate(model, inputs)
        decoded = tokenizer.batch_decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        out = processor.postprocess_batch(decoded, lang=tgt_tag)
    return [s.strip() for s in out], time.perf_counter() - t0


def to_indic(text: str, lang: str) -> tuple[str, float]:
    """English → target language. This produces the benchmark's ground truth."""
    tgt = config.lang_cfg(lang)["indictrans2"]
    out, elapsed = translate_batch([text], config.SRC_TAG, tgt)
    result = out[0] if out else ""
    if not result:
        raise RuntimeError(f"IndicTrans2 returned empty {lang} text for: {text[:80]!r}")
    return result, elapsed


def prewarm(*, backtranslate: bool = False) -> str:
    """Load the reference direction before the worker pool starts. Returns the device.

    IndicTrans2 is multilingual, so this is language-independent — one load covers every
    target language in the run. ``backtranslate=True`` additionally loads the indic→en
    direction, which nothing currently needs.
    """
    _, _, _, device = _load(config.IT2_EN_INDIC)
    if backtranslate:
        _load(config.IT2_INDIC_EN)
    return device

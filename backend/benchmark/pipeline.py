"""
Per-utterance orchestration for both evaluation tracks.

**Track A — controlled.** We author the English text, so domain and content-stressor
coverage is guaranteed:

    English source
      → indictrans2.to_indic     reference text (exact ground truth)
      → tts.synthesize           clean WAV
      → augment.apply_condition  the acoustic/channel degradation under test
      → model.preprocess_audio   one 16 kHz mono file
      → sravaani.transcribe      once per decoder
      → metrics + confidence

**Track B — real.** ARTPARK's own transcribed field recordings. No reference
generation and no synthesis: the human transcript *is* the reference, and the audio is
already real. Everything downstream is identical, so the two tracks are directly
comparable in structure even though their ground truth differs in kind.

Every inference is wrapped in ``sysmetrics.measure``, and time spent waiting for the
shared device is recorded separately from inference time — with more than one worker,
folding contention into the ASR timing would corrupt the very number §5 exists to
report.

Backend modules (model, audio_utils) are imported lazily inside the functions so
importing this module does not pull in torch.
"""

import os
import time
from pathlib import Path

from . import asr, augment, config, indictrans2, metrics, sysmetrics, tts


def prewarm(model_keys: list[str], langs: list[str], *,
            need_synthesis: bool = True, backtranslate: bool = False) -> dict:
    """Load everything the run needs before the worker pool starts.

    Returns a stage → device map so the startup banner reflects what is actually
    loaded where rather than guessing.
    """
    info: dict = {}
    if need_synthesis:
        info["translate"] = indictrans2.prewarm(backtranslate=backtranslate)
        info["tts"] = tts.prewarm()
    info["asr"] = asr.prewarm(model_keys, langs)
    return info


def _transcribe_all(
    processed: str, lang: str, model_keys: list[str], decoders: list[str],
) -> tuple[dict, float]:
    """Transcribe one prepared file with every (model, decoder) pair.

    Results are keyed ``model`` for a single decoder and ``model:decoder`` when more
    than one is in play, so the single-decoder case stays readable while the decoder
    comparison in §11 has distinct series.
    """
    results: dict[str, dict] = {}
    gpu_wait = 0.0

    for key in model_keys:
        # Ask the engine, never assume. An engine that ignores the decoder argument would
        # otherwise be transcribed once per requested decoder, storing identical output
        # under "model:tdt" and "model:ctc" — double the cost, and a decoder comparison
        # in the report that never took place.
        usable = asr.available_decoders(key)
        available = [d for d in decoders if d in usable] or usable[:1]

        for decoder in available:
            # One decoder → plain model key, so the common single-decoder run reads
            # cleanly. Two or more → "model:decoder", giving §11 distinct series.
            label = key if len(available) == 1 else f"{key}:{decoder}"

            with sysmetrics.measure(key, decoder) as res:
                if asr.is_local(key):
                    t_wait = time.perf_counter()
                    with asr.GPU_LOCK:
                        gpu_wait += time.perf_counter() - t_wait
                        text, conf, secs = asr.transcribe(processed, lang, key, decoder)
                else:
                    text, conf, secs = asr.transcribe(processed, lang, key, decoder)

            results[label] = {
                "model": key, "decoder": decoder,
                "text": text, "confidence": conf,
                "asr_sec": round(secs, 4),
                "resources": res,
            }
    return results, gpu_wait


def _score(results: dict, reference: str, lang: str) -> None:
    """Attach per-utterance metrics to every model result, in place."""
    for entry in results.values():
        entry.update(metrics.score_pair(reference, entry["text"], lang))


def run_one_controlled(
    record: dict,
    lang: str,
    audio_dir: Path,
    model_keys: list[str],
    *,
    decoders: list[str] | None = None,
    condition: str = config.BASELINE_CONDITION,
    disfluency: str | None = None,
    interrupter_text: str | None = None,
) -> dict:
    """Track A: synthesize the reference and transcribe it under one condition."""
    import audio_utils
    import model

    decoders = decoders or config.DEFAULT_DECODERS
    english = record["english"]
    sentence_id = record["id"]
    t_start = time.perf_counter()

    # 1. Ground truth.
    reference, reference_sec = indictrans2.to_indic(english, lang)

    # 2. Synthesis. The disfluency goes into the SPOKEN text only — the reference stays
    #    clean, because a filler is something a speaker produces and a good ASR system
    #    should not transcribe as content.
    spoken = reference
    if disfluency:
        spoken = augment.insert_disfluency(
            reference, disfluency, lang, seed=augment.seed_for(sentence_id, disfluency)
        )
    # Cached per (spoken text, language): every condition for this sentence must degrade
    # the SAME clean recording, or the degradation slope §9 scores would include the
    # synthesizer's own run-to-run variation. See tts.synthesize_cached.
    wav_raw, tts_sec, tts_cached = tts.synthesize_cached(spoken, lang)

    # 3. Degradation.
    cond_dir = audio_dir / condition
    cond_dir.mkdir(parents=True, exist_ok=True)
    wav_path = cond_dir / f"{sentence_id:04d}.wav"

    t0 = time.perf_counter()
    samples, sr = _bytes_to_samples(wav_raw)
    other = None
    if config.CONDITIONS[condition]["kind"] == "overlay":
        # An overlapping-speaker condition needs a DIFFERENT utterance. Falling back to
        # this sentence's own text overlays the recording with itself, which is not the
        # condition the report scores — and now that synthesis is cached it would be a
        # byte-identical copy rather than even a second rendering. Refusing is consistent
        # with augment.apply_condition, which raises rather than quietly returning clean
        # audio for a condition it cannot apply.
        if not interrupter_text or interrupter_text.strip() == reference.strip():
            raise ValueError(
                f"Condition {condition!r} overlays a second speaker and needs a distinct "
                "interrupter utterance. Pass interrupter_text with different content; "
                "overlaying this sentence with itself would be scored as an overlapping "
                "speaker without being one."
            )
        other_bytes, _, _ = tts.synthesize_cached(interrupter_text, lang)
        other, _osr = _bytes_to_samples(other_bytes)
    degraded, cond_info = augment.apply_condition(
        condition, samples, sr, utterance_id=sentence_id, other=other
    )
    augment.save_wav(str(wav_path), degraded, sr)
    augment_sec = time.perf_counter() - t0

    # 4. Preprocess once; every model transcribes the same file.
    processed = audio_utils.make_temp_path(suffix=".wav")
    try:
        t0 = time.perf_counter()
        duration_sec = model.preprocess_audio(str(wav_path), processed)
        preprocess_sec = time.perf_counter() - t0
        results, gpu_wait = _transcribe_all(processed, lang, model_keys, decoders)
    finally:
        if os.path.exists(processed):
            os.unlink(processed)

    _score(results, reference, lang)

    return {
        "id": sentence_id,
        "track": "A",
        "condition": condition,
        "disfluency": disfluency,
        "language": lang,
        "english": english,
        "reference": reference,
        "spoken_text": spoken if spoken != reference else None,
        "categories": record.get("categories", []),
        "domain": record.get("domain", "general"),
        "stressors": record.get("stressors", []),
        "audio_path": str(wav_path.relative_to(audio_dir.parent)).replace("\\", "/"),
        "audio_duration_sec": round(duration_sec, 3),
        "condition_info": cond_info,
        "models": results,
        "latency": {
            "reference_sec": round(reference_sec, 3),
            # Time THIS row spent synthesizing: zero on a cache hit. Reporting the
            # replayed figure here made total_sec smaller than tts_sec, which reads as
            # incoherent in the results file.
            "tts_sec": 0.0 if tts_cached else round(tts_sec, 3),
            # What producing this sentence's audio actually cost, carried on every row so
            # the per-sentence synthesis cost stays visible even where it was reused.
            "tts_synthesis_sec": round(tts_sec, 3),
            # True when this condition reused the sentence's cached clean audio, which is
            # what guarantees every condition degraded an identical recording.
            "tts_cached": tts_cached,
            "augment_sec": round(augment_sec, 3),
            "preprocess_sec": round(preprocess_sec, 3),
            "gpu_wait_sec": round(gpu_wait, 3),
            "total_sec": round(time.perf_counter() - t_start, 3),
        },
    }


def run_one_real(
    record: dict,
    lang: str,
    model_keys: list[str],
    *,
    decoders: list[str] | None = None,
) -> dict:
    """Track B: transcribe a real field recording against its human transcript."""
    import audio_utils
    import model

    decoders = decoders or config.DEFAULT_DECODERS
    reference = record["reference"]
    t_start = time.perf_counter()

    processed = audio_utils.make_temp_path(suffix=".wav")
    try:
        t0 = time.perf_counter()
        duration_sec = model.preprocess_audio(record["audio_path"], processed)
        preprocess_sec = time.perf_counter() - t0
        results, gpu_wait = _transcribe_all(processed, lang, model_keys, decoders)
    finally:
        if os.path.exists(processed):
            os.unlink(processed)

    _score(results, reference, lang)

    return {
        "id": record["id"],
        "source_index": record.get("source_index"),
        "track": "B",
        "condition": "real",
        "disfluency": None,
        "language": lang,
        "english": None,
        "reference": reference,
        "categories": [],
        "domain": "field_recording",
        "stressors": [],
        "audio_path": record["audio_path"],
        "audio_duration_sec": round(duration_sec, 3),
        # Speaker context — the only basis for the accent/dialect analysis in §8.
        "district": record.get("district"),
        "state": record.get("state"),
        "speaker_gender": record.get("speaker_gender"),
        "models": results,
        "latency": {
            "preprocess_sec": round(preprocess_sec, 3),
            "gpu_wait_sec": round(gpu_wait, 3),
            "total_sec": round(time.perf_counter() - t_start, 3),
        },
    }


def _bytes_to_samples(data: bytes):
    """Decode WAV bytes into (float32 mono samples, sample rate)."""
    import io

    import soundfile as sf

    samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=False)
    if getattr(samples, "ndim", 1) > 1:
        samples = samples.mean(axis=1)
    return samples, int(sr)

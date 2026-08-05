"""
Track B — real field audio from ARTPARK's own transcribed corpus.

``ARTPARK-IISc/Vaani-transcription-part`` holds human-transcribed spontaneous speech,
which is the domain SraVaani was actually trained on. Track A's synthetic speech can
target content precisely but cannot tell us how the model behaves on real recordings;
this can.

Coverage (verified 2026-07-29) — official ``test`` split sizes:

    Odia       52.6 h transcribed, 2,959 test utterances
    Assamese   30.4 h transcribed, 2,461 test utterances

Two things worth knowing about this source:

**There ARE official splits.** train / validation / test per language, so we sample
from ``test`` rather than inventing a holdout. That matters for defensibility — an
evaluation on a self-chosen slice invites the question of how it was chosen.

**The schema carries speaker context**: ``district``, ``state`` and ``gender``
alongside ``audio`` and ``transcript``. That is what makes the accent and dialect
analysis in §8 possible at all, and it comes for free.

Do not switch this to ``Vaani-Benchmark-V1.0``. That dataset looks like the obvious
choice — it is ARTPARK's own published ASR benchmark with three independent human
transcriptions per clip — but it is **Hindi only** and cannot serve these languages.

The reference here is a single human transcript of spontaneous speech, not a clean
machine translation. It will contain disfluencies, inconsistent numerals and no
punctuation guarantees, so Track B WER reads higher than Track A even where the model
behaves identically. The report must not compare the two tracks' absolute WER as if
they were the same measurement.

``datasets`` is imported lazily so the offline suite stays light.
"""

import json
import logging
import re
from pathlib import Path

from . import config, metrics, runtime

logger = logging.getLogger(__name__)


class RealDataError(RuntimeError):
    """Raised when the real-audio corpus cannot be loaded."""


def coverage(lang: str) -> dict:
    try:
        return config.REAL_DATA_COVERAGE[lang]
    except KeyError:
        raise RealDataError(
            f"No real-audio coverage recorded for {lang!r}. Available: "
            f"{', '.join(config.REAL_DATA_COVERAGE)}"
        ) from None


def cache_dir(lang: str) -> Path:
    return config.DATA_DIR / "real" / lang


def manifest_path(lang: str) -> Path:
    return cache_dir(lang) / "manifest.json"


# Transcriber annotation, verified against 120 test-split transcripts on 2026-07-30.
#
# The corpus marks the acoustic environment with paired SGML-style tags wrapping the
# speech — <noise>…</noise>, <pause>, <static>, <talking>, <bird_sound>,
# <children_yelling>, <vehicle_sound>, <music> — and glosses code-mixed English words in
# braces after the Odia/Assamese spelling, e.g. "ଗ୍ୟାରେଜ {garage}".
#
# Neither is spoken content. Left in the reference they would charge every model for
# failing to transcribe an annotation: "noise" and "garage" would count as reference words
# no acoustic model can produce. The error is silent and identical across models, so it
# would not even look like a bug — just uniformly worse accuracy.
#
# The brace gloss is dropped rather than unwrapped on purpose. The word was spoken once
# and is already written in the target script immediately before the gloss; keeping the
# Latin spelling too would make every occurrence a guaranteed insertion error.
# One definition, in metrics, because the SAME stripping must apply to the hypothesis:
# whisper-large-v3-vaani-odia was fine-tuned on these targets and reproduces the tags, so
# cleaning only the reference penalised it for matching its training convention.
_ANNOTATION_RE = metrics._ANNOTATION_RE
# Trailing "--" marks speech the transcriber cut off mid-word.
_TRUNCATION_RE = re.compile(r"\s--\s*$|\s--\s")
_WS_RE = re.compile(r"\s+")


def clean_transcript(text: str) -> str:
    """Strip transcriber annotation from a human reference, keeping the speech.

    Returns "" when nothing but annotation was present, which the caller treats as an
    unusable row rather than as a model failure. The verbatim original is kept alongside
    the cleaned text in every record, so this step is auditable and reversible.
    """
    if not text:
        return ""
    out = _ANNOTATION_RE.sub(" ", text)
    out = _TRUNCATION_RE.sub(" ", out)
    return _WS_RE.sub(" ", out).strip()


def _decode_audio(audio: dict, sf):
    """(samples, sample_rate) from a `datasets` audio cell, decoded or not.

    Handles both shapes so the loader keeps working if the column is ever decoded
    upstream: {"bytes", "path"} when decoding is off, {"array", "sampling_rate"} when on.
    """
    if audio.get("array") is not None and audio.get("sampling_rate"):
        return audio["array"], audio["sampling_rate"]
    raw = audio.get("bytes")
    if not raw:
        return None, None
    import io

    try:
        samples, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as exc:  # noqa: BLE001 — an undecodable clip is a skip, not a crash
        logger.warning("Could not decode %s: %s", audio.get("path"), exc)
        return None, None
    return samples.mean(axis=1), int(sr)


def _pick_indices(total: int, n: int, seed: int) -> list[int]:
    """Deterministically choose ``n`` of ``total`` utterances.

    A seeded shuffle rather than the first N: the test split is ordered, and taking a
    prefix would likely draw one district or a handful of speakers, quietly turning a
    multi-district corpus into a single-accent sample.
    """
    import random

    idx = list(range(total))
    random.Random(seed).shuffle(idx)
    return sorted(idx[: min(n, total)])


def sample_real(
    lang: str,
    n: int = config.DEFAULT_REAL_N,
    seed: int = config.SAMPLE_SEED,
    force: bool = False,
) -> list[dict]:
    """Fetch (or reuse) a deterministic sample of real utterances for ``lang``.

    Returns records shaped like Track A's so the pipeline can treat both alike:
    ``{id, language, track, reference, audio_path, audio_duration_sec, speaker...}``.
    The ``reference`` is the human transcript.

    Writes ``manifest.json`` recording the dataset, split, seed and the exact source
    indices drawn, so the sample is auditable and reproducible rather than "150
    utterances we happened to get".
    """
    cov = coverage(lang)
    out_dir = cache_dir(lang)
    manifest = manifest_path(lang)

    if manifest.exists() and not force:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
        if saved.get("n") >= n and saved.get("seed") == seed:
            logger.info("Reusing cached %s real-audio sample (%d utterances)",
                        lang, len(saved["records"]))
            return saved["records"][:n]

    token = runtime.hf_token()
    if not token:
        raise RealDataError(
            f"{config.REAL_DATA_REPO} is gated and HF_TOKEN is not set. Add HF_TOKEN "
            "to backend/.env and accept the dataset terms on huggingface.co as that "
            "token's owner."
        )

    try:
        from datasets import Audio, load_dataset
    except ImportError as exc:
        raise RealDataError("pip install datasets to use the real-audio track") from exc

    import soundfile as sf

    logger.info("Loading %s config=%s split=%s ...", config.REAL_DATA_REPO,
                cov["config"], config.REAL_DATA_SPLIT)
    ds = load_dataset(config.REAL_DATA_REPO, cov["config"],
                      split=config.REAL_DATA_SPLIT, token=token)
    # Decode the audio bytes ourselves rather than letting `datasets` do it. datasets 4.x
    # delegates decoding to torchcodec, which needs FFmpeg shared libraries present at
    # import time and fails with a bare DLL-load error where they are not (Windows here).
    # The payload is already 16 kHz WAV, so soundfile reads it directly and the harness
    # gains no system dependency on this laptop or on Colab.
    ds = ds.cast_column("audio", Audio(decode=False))

    indices = _pick_indices(len(ds), n, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    skipped = 0
    annotation_only = 0

    for slot, src_idx in enumerate(indices):
        row = ds[src_idx]
        raw_transcript = (row.get("transcript") or "").strip()
        transcript = clean_transcript(raw_transcript)
        audio = row.get("audio") or {}
        samples, sr = _decode_audio(audio, sf)
        if not raw_transcript or samples is None or not sr:
            # An untranscribed or unreadable row is not a model failure and must not
            # be scored as one — drop it and say how many were dropped.
            skipped += 1
            continue
        if not transcript:
            # The transcript was nothing but annotation (e.g. "<noise></noise>"): there
            # is no speech to recognise, so scoring it would charge a model for silence.
            annotation_only += 1
            skipped += 1
            continue

        wav_path = out_dir / f"{slot:04d}.wav"
        sf.write(str(wav_path), samples, samplerate=int(sr), format="WAV",
                 subtype="PCM_16")
        records.append({
            "id": slot,
            "source_index": src_idx,
            "language": lang,
            "track": "B",
            "condition": "real",
            "english": None,             # real speech has no English source
            "reference": transcript,
            # Verbatim, so the annotation stripping above can be audited or redone.
            "reference_raw": raw_transcript,
            "reference_annotated": raw_transcript != transcript,
            "audio_path": str(wav_path.resolve()),
            "audio_duration_sec": round(len(samples) / float(sr), 3),
            "sampling_rate": int(sr),
            "speaker_gender": row.get("gender"),
            "state": row.get("state"),
            "district": row.get("district"),
            "categories": [],
            "domain": "field_recording",
            "stressors": [],
        })

    if not records:
        raise RealDataError(
            f"No usable utterances for {lang} — every sampled row lacked a "
            "transcript or readable audio."
        )
    if skipped:
        logger.warning("Skipped %d %s rows: no transcript, unreadable audio, or nothing "
                       "but transcriber annotation (%d of those)", skipped, lang,
                       annotation_only)
    stripped = sum(1 for r in records if r["reference_annotated"])
    if stripped:
        logger.info("Stripped transcriber annotation from %d of %d %s references",
                    stripped, len(records), lang)

    manifest.write_text(json.dumps({
        "dataset": config.REAL_DATA_REPO,
        "config": cov["config"],
        "split": config.REAL_DATA_SPLIT,
        "seed": seed,
        "n": n,
        "requested": n,
        "returned": len(records),
        "skipped": skipped,
        "annotation_only_dropped": annotation_only,
        "annotation_stripped": sum(1 for r in records if r["reference_annotated"]),
        "split_total": len(ds),
        "source_indices": [r["source_index"] for r in records],
        "records": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("Cached %d real %s utterances (%d skipped) in %s",
                len(records), lang, skipped, out_dir)
    return records


def describe(records: list[dict]) -> dict:
    """Corpus statistics for §4, plus the speaker spread §8 depends on."""
    import collections
    import statistics

    if not records:
        return {"utterances": 0}

    durations = [r["audio_duration_sec"] for r in records
                 if r.get("audio_duration_sec")]
    words = [len((r.get("reference") or "").split()) for r in records]
    districts = collections.Counter(r.get("district") or "unknown" for r in records)
    states = collections.Counter(r.get("state") or "unknown" for r in records)
    genders = collections.Counter(r.get("speaker_gender") or "unknown" for r in records)

    return {
        "utterances": len(records),
        "total_hours": round(sum(durations) / 3600.0, 3) if durations else 0.0,
        "duration_sec": {
            "mean": round(statistics.fmean(durations), 2) if durations else None,
            "median": round(statistics.median(durations), 2) if durations else None,
            "min": round(min(durations), 2) if durations else None,
            "max": round(max(durations), 2) if durations else None,
        },
        "words_per_utterance": {
            "mean": round(statistics.fmean(words), 1) if words else None,
            "min": min(words) if words else None,
            "max": max(words) if words else None,
        },
        # The accent/dialect axis. If these collapse to one value the report must say
        # accent variation was not assessed rather than implying coverage.
        "districts": dict(districts.most_common()),
        "district_count": len([d for d in districts if d != "unknown"]),
        "states": dict(states.most_common()),
        "state_count": len([s for s in states if s != "unknown"]),
        "genders": dict(genders),
        "speaker_metadata_available": bool(
            len([d for d in districts if d != "unknown"]) > 1
        ),
    }

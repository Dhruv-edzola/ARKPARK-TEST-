"""
Per-sentence round-trip orchestration.

English → Sarvam translate (reference Telugu) → Sarvam TTS (saved WAV) → scored
through BOTH our NeMo pipeline and Sarvam STT. Both Telugu transcripts are turned
into English by the SAME llm.translate_and_answer step, so the English comparison
isolates ASR quality.

Backend modules (model, llm, audio_utils) are imported lazily inside the function
so importing this module doesn't pull in torch / nemo (keeps offline tests fast).
"""

import os
import threading
import time
from pathlib import Path

from . import judge as judge_mod
from . import metrics, sarvam

# A single NeMo model instance is shared across worker threads. Its GPU
# transcribe path is not safe to call concurrently, so serialize just that step
# — every other stage (Sarvam / GPT calls, disk I/O) still overlaps freely.
_GPU_LOCK = threading.Lock()


def prewarm_model():
    """Load the NeMo singleton once before the worker pool starts, so threads
    don't stampede the lazy loader. Returns the device the model ACTUALLY loaded
    on (honouring ASR_DEVICE), not merely whether CUDA is available — so the
    printed label reflects reality."""
    import model
    import torch

    m = model.get_model()
    try:
        return str(next(m.parameters()).device)
    except StopIteration:  # no parameters (shouldn't happen) — fall back
        return "cuda" if torch.cuda.is_available() else "cpu"


def run_one(record: dict, audio_dir: Path, use_llm_judge: bool = True) -> dict:
    """
    Execute the full round-trip for one sentence record
    ({"id", "english", "categories"}). Returns a flat result dict. Raises on
    hard failure — the caller decides whether to record it and continue.
    """
    import audio_utils  # backend top-level modules
    import llm
    import model

    english = record["english"]
    sentence_id = record["id"]
    t0 = time.time()

    # 1. Reference Telugu (ground truth) via Sarvam Translate.
    reference_telugu = sarvam.translate(english)

    # 2. Synthesize Telugu speech and keep the WAV on disk.
    wav_bytes = sarvam.tts(reference_telugu)
    audio_dir.mkdir(parents=True, exist_ok=True)
    wav_path = audio_dir / f"{sentence_id:04d}.wav"
    wav_path.write_bytes(wav_bytes)

    # 3a. OUR pipeline: preprocess → NeMo ASR → GPT-4o English.
    # Preprocess (CPU/torchaudio) runs concurrently; the GPU transcribe is
    # serialized so only one thread touches the shared model at a time.
    processed = audio_utils.make_temp_path(suffix=".wav")
    try:
        duration_sec = model.preprocess_audio(str(wav_path), processed)
        with _GPU_LOCK:
            nemo_telugu, confidence = model.transcribe(processed)
    finally:
        if os.path.exists(processed):
            os.unlink(processed)
    nemo_english, _ = llm.translate_and_answer(nemo_telugu) if nemo_telugu else ("", "")

    # 3b. COMPETITOR: Sarvam STT → same GPT-4o English step.
    sarvam_telugu = sarvam.stt(str(wav_path))
    sarvam_english, _ = llm.translate_and_answer(sarvam_telugu) if sarvam_telugu else ("", "")

    # 4. Objective Telugu ASR metrics vs the reference.
    nemo_scores = metrics.score_pair(reference_telugu, nemo_telugu)
    sarvam_scores = metrics.score_pair(reference_telugu, sarvam_telugu)

    result = {
        "id": sentence_id,
        "english": english,
        "categories": record["categories"],
        "reference_telugu": reference_telugu,
        "audio_path": str(wav_path.relative_to(audio_dir.parent)),
        "audio_duration_sec": round(duration_sec, 2),
        "nemo": {
            "telugu": nemo_telugu,
            "english": nemo_english,
            "confidence": confidence,
            **nemo_scores,
        },
        "sarvam": {
            "telugu": sarvam_telugu,
            "english": sarvam_english,
            **sarvam_scores,
        },
        "processing_time_sec": round(time.time() - t0, 2),
    }

    # 5. Semantic judge (meaning preservation + failure category).
    if use_llm_judge:
        verdict = judge_mod.judge(english, reference_telugu, nemo_english, sarvam_english)
        result["judge"] = verdict
    else:
        result["judge"] = None

    return result

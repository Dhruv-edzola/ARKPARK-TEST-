"""
NeMo model loading, audio preprocessing, and ASR inference.

Design notes:
- Lazy singleton: model loads on first request, not at startup, to avoid
  blocking uvicorn for 30-60s during startup.
- Model is downloaded from HuggingFace (gated repo) via hf_hub_download and
  cached in ../models/. If MODEL_PATH is set in .env, that path is used directly.
- Audio is hard-trimmed to 120s before preprocessing. FastConformer handles
  2 min in a single GPU pass on a 16 GB card without chunking.
- torchaudio handles resample + mono conversion for WAV inputs.
- pydub+ffmpeg handles MP3/M4A/OGG decode before passing to torchaudio.
"""

import logging
import math
import os
import threading
import time
from pathlib import Path
from typing import Optional

# Disable hf_xet — its chunk-assembly temp files (manifest.json) trigger
# WinError 32 (file-in-use) during cleanup on Windows. Standard HTTP download
# is reliable. Must be set before huggingface_hub is imported.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import torch
import torchaudio

logger = logging.getLogger(__name__)

_model = None
_model_lock = threading.Lock()

_MODEL_SAMPLE_RATE = 16_000
_MAX_DURATION_SEC = 120


_HF_REPO = "ARTPARK-IISc/Vaani-FastConformer-Telugu"


def _ensure_hf_auth() -> None:
    """
    The repo is gated (auto-approval). huggingface_hub reads HF_TOKEN from the
    environment automatically, but we log a clear message if it's missing so the
    failure is obvious rather than a cryptic 401.
    """
    if not os.getenv("HF_TOKEN", "").strip():
        logger.warning(
            "HF_TOKEN not set. The model repo is gated — if it is not already "
            "cached, download will fail with 401. Set HF_TOKEN in backend/.env "
            "or run: huggingface-cli login"
        )


def get_model():
    """Thread-safe lazy singleton — loads the NeMo ASR model once."""
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        logger.info("Loading NeMo ASR model (first request) ...")
        t0 = time.time()

        import nemo.collections.asr as nemo_asr  # deferred — slow to import

        # Device selection. ASR_DEVICE in .env forces "cpu" or "cuda"; anything
        # else (or unset) auto-detects. Forcing "cpu" avoids the GPU power-draw
        # spikes that can hard-reboot machines with a marginal PSU / cooling.
        requested = os.getenv("ASR_DEVICE", "").strip().lower()
        if requested in ("cpu", "cuda"):
            device = requested
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            logger.warning("ASR_DEVICE=cuda requested but CUDA is unavailable; using CPU.")
            device = "cpu"

        # Optional CPU-thread cap so inference doesn't peg every core (keeps the
        # desktop responsive; also reduces heat/load on stressed systems).
        if device == "cpu":
            cpu_threads = os.getenv("ASR_CPU_THREADS", "").strip()
            if cpu_threads.isdigit() and int(cpu_threads) > 0:
                torch.set_num_threads(int(cpu_threads))
                logger.info("Capped CPU inference to %s threads.", cpu_threads)

        # 1. Explicit local .nemo file wins (offline / pre-downloaded).
        env_path = os.getenv("MODEL_PATH", "").strip()
        if env_path and Path(env_path).exists():
            logger.info("Restoring model from MODEL_PATH: %s", env_path)
            _model = nemo_asr.models.ASRModel.restore_from(
                restore_path=env_path,
                map_location=device,
            )
        else:
            # 2. Pull from HuggingFace hub (cached after first download).
            #    from_pretrained reads HF_TOKEN from the environment for gated repos.
            _ensure_hf_auth()
            logger.info("Downloading/loading %s from HuggingFace (~1.75 GB first time) ...", _HF_REPO)
            _model = nemo_asr.models.ASRModel.from_pretrained(
                model_name=_HF_REPO,
                map_location=device,
            )

        _model.eval()
        _disable_cuda_graph_decoder(_model)
        logger.info("Model loaded in %.1fs on %s", time.time() - t0, device)
        return _model


def _disable_cuda_graph_decoder(model) -> None:
    """
    This TDT/RNNT model uses a CUDA-graph decoder by default, which fails with
    'CUDA error: invalid argument' during graph capture on Windows. Switch the
    greedy decoder to the plain (non-graph) loop, which is reliable everywhere.
    """
    try:
        from omegaconf import open_dict

        decoding_cfg = model.cfg.decoding
        with open_dict(decoding_cfg):
            if "greedy" not in decoding_cfg:
                decoding_cfg.greedy = {}
            decoding_cfg.greedy.use_cuda_graph_decoder = False
            # loop_labels uses the graph path too; force the safe label-looping kernel off
            decoding_cfg.greedy.loop_labels = True
        model.change_decoding_strategy(decoding_cfg)
        logger.info("CUDA graph decoder disabled (Windows-safe decoding).")
    except Exception as exc:  # never let this break model loading
        logger.warning("Could not disable CUDA graph decoder: %s", exc)


def preprocess_audio(input_path: str, output_path: str) -> float:
    """
    Convert audio to 16 kHz mono 16-bit PCM WAV.
    Returns actual duration in seconds (after trim).
    """
    ext = Path(input_path).suffix.lower()

    if ext in (".mp3", ".m4a", ".ogg", ".flac", ".webm"):
        from pydub import AudioSegment

        audio = AudioSegment.from_file(input_path)
        # Trim before expensive resample
        audio = audio[: _MAX_DURATION_SEC * 1000]
        tmp_wav = output_path + ".tmp.wav"
        audio.export(tmp_wav, format="wav")
        waveform, sr = torchaudio.load(tmp_wav)
        os.unlink(tmp_wav)
    else:
        waveform, sr = torchaudio.load(input_path)
        max_samples = _MAX_DURATION_SEC * sr
        waveform = waveform[:, :max_samples]

    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Resample to 16 kHz
    if sr != _MODEL_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(
            orig_freq=sr, new_freq=_MODEL_SAMPLE_RATE
        )
        waveform = resampler(waveform)

    duration_sec = waveform.shape[1] / _MODEL_SAMPLE_RATE
    torchaudio.save(
        output_path,
        waveform,
        _MODEL_SAMPLE_RATE,
        encoding="PCM_S",
        bits_per_sample=16,
    )
    return duration_sec


def transcribe(wav_path: str) -> tuple[str, Optional[float]]:
    """
    Run NeMo ASR inference.
    Returns (telugu_transcript, confidence_0_to_1_or_None).
    """
    model = get_model()
    with torch.inference_mode():
        hypotheses = model.transcribe(
            [wav_path],
            return_hypotheses=True,
            batch_size=1,
        )

    hyp = hypotheses[0]
    text: str = hyp.text if hasattr(hyp, "text") else str(hyp)

    # Sigmoid-normalize log-prob score to [0, 1]
    score = getattr(hyp, "score", None)
    confidence: Optional[float] = None
    if score is not None and len(text) > 0:
        confidence = round(1.0 / (1.0 + math.exp(-score / len(text))), 3)

    return text, confidence

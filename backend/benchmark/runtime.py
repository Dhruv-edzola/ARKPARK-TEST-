"""
Shared runtime helpers for the model-backed benchmark modules.

Exists so indictrans2.py, asr.py and tts.py resolve their device identically
rather than each re-deriving it. torch is imported lazily inside the functions so
the offline tests can import these modules without pulling in torch.
"""

import logging
import os

logger = logging.getLogger(__name__)


def resolve_device() -> str:
    """Return "cuda" or "cpu", honouring the ASR_DEVICE env var.

    ASR_DEVICE is authoritative when it names a valid device. On the dev laptop it
    is deliberately pinned to cpu: running these models on CUDA there can spike GPU
    power draw enough to hard-reboot the machine (see CLAUDE.md). A cuda request on
    a machine without CUDA warns and downgrades rather than raising, so a Colab
    notebook and a laptop can share one .env.
    """
    import torch

    forced = (os.getenv("ASR_DEVICE") or "").strip().lower()
    if forced in ("cpu", "cuda"):
        if forced == "cuda" and not torch.cuda.is_available():
            logger.warning("ASR_DEVICE=cuda but CUDA is unavailable — falling back to CPU.")
            return "cpu"
        return forced
    return "cuda" if torch.cuda.is_available() else "cpu"


def hf_token() -> str | None:
    """The HuggingFace token, if set. IndicConformer, IndicF5 and Vaani are gated."""
    return (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip() or None


def warn_if_gated_without_token(repo_id: str) -> None:
    if not hf_token():
        logger.warning(
            "%s is a gated repository and no HF_TOKEN is set — the download will "
            "fail with 401/403. Set HF_TOKEN in backend/.env and accept the model "
            "terms on huggingface.co first.", repo_id,
        )

"""
Objective ASR metrics: Word Error Rate and Character Error Rate, computed
against the reference Telugu text with Telugu-aware normalization.

Normalization: Unicode NFC, strip punctuation (Latin + Devanagari/Telugu danda
and common marks), collapse whitespace. Both hypothesis and reference are
normalized identically so scores are comparable across NeMo and Sarvam.
"""

import re
import unicodedata

import jiwer

# Punctuation to drop before scoring: ASCII punctuation plus Indic dandas and a
# few full-width / quote marks that show up in Telugu output.
_PUNCT_RE = re.compile(r"[.,!?;:\"'`()\[\]{}<>/\\|@#$%^&*_+=~—–\-।॥‘’“”…]")
_WS_RE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFC-normalize, strip punctuation, collapse whitespace, lowercase Latin."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text.lower()


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate in [0, ∞). 0.0 = perfect. Empty reference → 0/1 by rule."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate in [0, ∞). 0.0 = perfect."""
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.cer(ref, hyp))


def score_pair(reference: str, hypothesis: str) -> dict:
    """Return {wer, cer} for a reference/hypothesis pair, rounded to 4 dp."""
    return {
        "wer": round(wer(reference, hypothesis), 4),
        "cer": round(cer(reference, hypothesis), 4),
    }

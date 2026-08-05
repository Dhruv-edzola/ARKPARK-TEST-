"""
Objective ASR metrics: Word Error Rate and Character Error Rate, computed against
the reference text with script-aware normalization for every supported language.

Normalization pipeline (``normalize``), applied to reference and hypothesis alike:
  1. Unicode NFC
  2. strip transcriber annotation: <tags>, {glosses}, [markers]
  3. strip zero-width joiners/non-joiners and BOM-ish invisibles
  4. fold composition-excluded nukta letters (Odia/Bengali) to base + nukta
  5. fold native numerals to ASCII digits (Odia ୦-୯, Assamese ০-৯)
  6. strip punctuation (ASCII + Indic dandas + currency/quote marks)
  7. collapse whitespace, lowercase Latin

Steps 2-5 are not cosmetic; each one was worth several WER points in a real run. A ZWNJ
difference or a numeral in native digits is a *rendering* difference, not a transcription
error. So is writing ଯ଼ as U+0B5F rather than U+0B2F U+0B3C — the same letter, which NFC
leaves distinct because Unicode excludes it from composition, and which IndicTrans2 and
every ASR model here happen to write differently. And annotation a model reproduces from
its own fine-tuning targets is not content it invented. This module is the single implementation — report.py and
the report's client-side table filter both build on it rather than re-deriving it
(there used to be three subtly different normalizers, which is why the reported
WER and the report's "surface noise" classification disagreed).
"""

import re
import unicodedata

import jiwer

from . import config

# Invisible characters that carry no phonetic content: ZWSP, ZWNJ, ZWJ, word
# joiner, BOM. Indic scripts use ZWNJ/ZWJ to control ligature formation, so two
# transcripts can render identically and still differ by these bytes.
_ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿]")

# Punctuation to drop before scoring: ASCII punctuation plus Indic dandas and the
# quote / currency marks that show up in translated and transcribed output.
_PUNCT_RE = re.compile(r"[.,!?;:\"'`()\[\]{}<>/\\|@#$%^&*_+=~—–\-।॥‘’“”…₹€$]")
_WS_RE = re.compile(r"\s+")

# Transcriber annotation, stripped from BOTH sides. The Vaani corpus writes acoustic
# events as paired tags and glosses code-mixed English in braces, and
# whisper-large-v3-vaani-odia was fine-tuned on those targets — so it reproduces them
# (`ଅଫିସ୍ {office} ଟା`, `[unintelligible]`). Cleaning only the reference charged that model
# for having learned its training corpus's convention: measured on this run, it cost it
# ~0.2 WER and a third of its script-accuracy score. Reference and hypothesis must be
# normalised identically, which is what §2 of the report claims.
_ANNOTATION_RE = re.compile(r"</?[a-z_]{2,30}>|\{[^}]{0,40}\}|\[[^\]]{0,40}\]",
                            re.IGNORECASE)

# Precomposed nukta letters that Unicode EXCLUDES from composition, so NFC leaves them
# distinct from the base + U+0B3C/U+09BC sequence that means the same letter. IndicTrans2
# emits the decomposed form and every ASR model here emits the precomposed one, so without
# this fold each occurrence is a word error for every model — measured as the reason Odia
# scored 34% WER against Assamese's 9%, an artefact and not a property of the models.
# Written with explicit escapes, never as literals: this source file is saved in NFC, which
# turns a precomposed nukta character into the decomposed sequence — silently making the
# mapping an identity and the fold a no-op. Five of six entries were dead that way on the
# first attempt, which is exactly the kind of bug that leaves a metric quietly wrong.
_NUKTA_FOLD = {
    "ଡ଼": "ଡ଼",   # Odia    RRA
    "ଢ଼": "ଢ଼",   # Odia    RHA
    "ୟ": "ଯ଼",   # Odia    YYA
    "ড়": "ড়",   # Bengali RRA
    "ঢ়": "ঢ়",   # Bengali RHA
    "য়": "য়",   # Bengali YYA
}
_NUKTA_TABLE = {ord(k): v for k, v in _NUKTA_FOLD.items()}

# lang → str.translate table mapping that script's digits onto ASCII, built once.
_DIGIT_TABLES: dict[str, dict] = {}


def _digit_table(lang: str | None) -> dict:
    """Translation table folding a language's native numerals to ASCII digits.

    Passing lang=None builds a table covering every configured language, so
    callers that do not know the language still get correct folding.
    """
    key = lang or "*"
    if key not in _DIGIT_TABLES:
        langs = [lang] if lang else list(config.LANGUAGES)
        mapping: dict[int, str] = {}
        for lg in langs:
            zero = ord(config.lang_cfg(lg)["digit_zero"])
            for offset in range(10):
                mapping[zero + offset] = str(offset)
        _DIGIT_TABLES[key] = mapping
    return _DIGIT_TABLES[key]


def normalize(text: str, lang: str | None = None) -> str:
    """NFC, drop annotation and invisibles, fold nuktas and native digits, strip
    punctuation, collapse, lower.

    Applied to reference and hypothesis alike — every step here has to be, or the two
    sides are not being compared on equal terms.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    # Before punctuation stripping, which would otherwise turn "{office}" into the bare
    # word "office" and leave it in the transcript as content.
    text = _ANNOTATION_RE.sub(" ", text)
    text = _ZERO_WIDTH_RE.sub("", text)
    text = text.translate(_NUKTA_TABLE)
    text = text.translate(_digit_table(lang))
    text = _PUNCT_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text.lower()


def surface_key(text: str, lang: str | None = None) -> str:
    """Normalized text with ALL whitespace removed.

    Two transcripts with the same surface_key differ only in ways a reader would
    not consider errors — word-boundary placement, invisibles, punctuation or
    numeral rendering. report.py uses this to separate genuine meaning loss from
    surface-form measurement noise.
    """
    return normalize(text, lang).replace(" ", "")


def wer(reference: str, hypothesis: str, lang: str | None = None) -> float:
    """Word Error Rate in [0, ∞). 0.0 = perfect. Empty reference → 0/1 by rule."""
    ref, hyp = normalize(reference, lang), normalize(hypothesis, lang)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.wer(ref, hyp))


def cer(reference: str, hypothesis: str, lang: str | None = None) -> float:
    """Character Error Rate in [0, ∞). 0.0 = perfect."""
    ref, hyp = normalize(reference, lang), normalize(hypothesis, lang)
    if not ref:
        return 0.0 if not hyp else 1.0
    return float(jiwer.cer(ref, hyp))


def _round_or_none(v, dp: int = 4):
    return None if v is None else round(v, dp)


def score_pair(reference: str, hypothesis: str, lang: str | None = None) -> dict:
    """Per-utterance metrics for one reference/hypothesis pair.

    Corpus-level metrics (BLEU, chrF) are deliberately NOT here — see
    ``corpus_scores``.
    """
    return {
        "wer": round(wer(reference, hypothesis, lang), 4),
        "cer": round(cer(reference, hypothesis, lang), 4),
        "word_accuracy": round(word_accuracy(reference, hypothesis, lang), 4),
        "exact_match": exact_match(reference, hypothesis, lang),
        "script_accuracy": _round_or_none(script_accuracy(hypothesis, lang)) if lang else None,
        "unk_rate": round(unk_rate(hypothesis), 4),
    }


# ── per-utterance additions ──────────────────────────────────────────────────
def word_accuracy(reference: str, hypothesis: str, lang: str | None = None) -> float:
    """Fraction of reference words correctly recognised, in [0, 1].

    Deliberately not ``1 - WER``: WER can exceed 1 when the model inserts words,
    which would make that expression negative and meaningless. This counts hits
    against the reference length, so it stays bounded and answers a different
    question — "how much of what was said did we get?" rather than "how much
    editing would fix the output?".
    """
    ref, hyp = normalize(reference, lang), normalize(hypothesis, lang)
    if not ref:
        return 1.0 if not hyp else 0.0
    out = jiwer.process_words(ref, hyp)
    denom = out.hits + out.substitutions + out.deletions
    return (out.hits / denom) if denom else 0.0


def exact_match(reference: str, hypothesis: str, lang: str | None = None) -> bool:
    """True when the normalized transcript equals the normalized reference."""
    return normalize(reference, lang) == normalize(hypothesis, lang)


def script_accuracy(text: str, lang: str) -> float | None:
    """Fraction of a transcript's letters that fall in the expected script block.

    Catches a specific and serious failure a WER of 1.0 would not explain: the
    model transcribing into the wrong script entirely (Devanagari for Assamese,
    Latin transliteration instead of Indic). Digits, punctuation and whitespace
    are excluded from the denominator — only letters vote.

    Returns None when the transcript contains no letters at all (a digits-only
    utterance such as a phone number, or an empty output). That is "not
    applicable", not "wrong script" — scoring it zero would penalise a perfectly
    correct numeric transcription, and every aggregate here skips None.

    Measured on the same normalised text as every other metric, so transcriber annotation
    a model reproduces from its training targets does not read as a script failure. Left on
    the raw string, the Latin inside `{office}` and `[unintelligible]` dragged
    whisper-large-v3-vaani-odia's score to 0.63 on utterances whose actual Odia was
    correct, and raised a spurious "emitted in the wrong script" finding against it.
    """
    lo, hi = (ord(c) for c in config.lang_cfg(lang)["script"])
    letters = [c for c in normalize(text, lang) if c.isalpha()]
    if not letters:
        return None
    return sum(1 for c in letters if lo <= ord(c) <= hi) / len(letters)


_UNK_RE = re.compile(r"<unk>|\[unk\]|\bunk\b|⁇|�", re.IGNORECASE)


def unk_rate(text: str) -> float:
    """Unknown/unrepresentable tokens per word. Non-zero means vocabulary or
    encoding trouble rather than a mishearing."""
    words = (text or "").split()
    if not words:
        return 0.0
    return len(_UNK_RE.findall(text)) / len(words)


# ── corpus-level metrics ─────────────────────────────────────────────────────
def corpus_scores(
    references: list[str], hypotheses: list[str], lang: str | None = None
) -> dict:
    """BLEU and chrF over a whole set of utterances.

    These are computed at corpus level on purpose. Sentence-level BLEU is
    notoriously unstable on short strings — a single missed word can swing it tens
    of points — so reporting a per-utterance BLEU would invite false conclusions.
    chrF is the more informative of the two for these languages: it scores
    character n-grams, which suits morphologically rich Indic scripts and does not
    depend on word segmentation.

    Both operate on normalized text and BLEU uses ``tokenize="none"`` because
    ``normalize`` has already produced whitespace-delimited tokens; sacrebleu's
    default 13a tokenizer is Latin-oriented and would mangle Indic input.

    ``use_effective_order=True`` is required, not cosmetic. Standard BLEU-4 takes
    the geometric mean over 1..4-gram precisions, so an utterance shorter than four
    words has no 4-grams and scores a flat 0 even when transcribed perfectly. The
    corpus deliberately includes short commands, and any per-category breakdown can
    isolate short utterances, so without this a correct transcription would be
    reported as a total failure. Verified: a perfect 3-word set scores 0.0 by
    default and 100.0 with it, while longer sets are unchanged either way.

    Returns BLEU and chrF on sacrebleu's native 0-100 scale, not 0-1.
    """
    pairs = [
        (normalize(r, lang), normalize(h, lang))
        for r, h in zip(references, hypotheses)
        if normalize(r, lang)
    ]
    if not pairs:
        return {"bleu": None, "chrf": None, "n": 0}

    refs = [p[0] for p in pairs]
    hyps = [p[1] for p in pairs]
    import sacrebleu

    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize="none",
                                 use_effective_order=True)
    chrf = sacrebleu.corpus_chrf(hyps, [refs])
    return {"bleu": round(bleu.score, 2), "chrf": round(chrf.score, 2), "n": len(pairs)}


def sentence_accuracy(
    references: list[str], hypotheses: list[str], lang: str | None = None
) -> float | None:
    """Fraction of utterances transcribed exactly right after normalization."""
    pairs = list(zip(references, hypotheses))
    if not pairs:
        return None
    return round(
        sum(1 for r, h in pairs if exact_match(r, h, lang)) / len(pairs), 4
    )

import unicodedata

import pytest

from benchmark import config, metrics


def test_normalize_strips_punct_and_collapses_ws():
    assert metrics.normalize("Hello,   world!!") == "hello world"
    assert metrics.normalize("ନମସ୍କାର।  କେମିତି?") == "ନମସ୍କାର କେମିତି"


def test_normalize_nfc():
    # A decomposed sequence normalizes to the same string as its composed form.
    decomposed = unicodedata.normalize("NFD", "café")
    assert metrics.normalize(decomposed) == metrics.normalize("café")


def test_normalize_strips_zero_width_joiners():
    """Indic scripts use ZWNJ/ZWJ for ligature control — invisible, so not an error."""
    assert metrics.normalize("ଅ‌କ", "or") == metrics.normalize("ଅକ", "or")
    assert metrics.normalize("a‍b", "or") == "ab"


@pytest.mark.parametrize("lang,native,ascii_form", [
        ("or", "୨୦", "20"),
    ("as", "২০", "20"),
])
def test_native_numerals_fold_to_ascii(lang, native, ascii_form):
    """A numeral written in the language's own digits is a rendering choice, not
    a transcription error, so WER must not punish it."""
    assert metrics.normalize(native, lang) == ascii_form
    assert metrics.wer(f"x {native} y", f"x {ascii_form} y", lang) == 0.0


def test_digit_folding_works_without_a_language():
    """Callers that do not know the language still get correct folding."""
    assert metrics.normalize("୨୦") == "20"
    assert metrics.normalize("২০") == "20"


def test_every_configured_language_has_a_working_digit_table():
    for lang, cfg in config.LANGUAGES.items():
        zero = cfg["digit_zero"]
        native = "".join(chr(ord(zero) + i) for i in range(10))
        assert metrics.normalize(native, lang) == "0123456789"


def test_wer_identical_is_zero():
    assert metrics.wer("ଏକ ଦୁଇ ତିନି నాలుగు", "ଏକ ଦୁଇ ତିନି నాలుగు") == 0.0


def test_wer_one_substitution_of_four():
    assert metrics.wer("a b c d", "a b c x") == 0.25


def test_wer_ignores_punctuation():
    assert metrics.wer("hello, world!", "hello world") == 0.0


def test_genuine_word_error_is_still_counted():
    """Folding must not be so aggressive that real errors vanish."""
    assert metrics.wer("ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", "ମୁଁ କାଲି ବିଦ୍ୟାଳୟ ଯାଉଛି", "or") > 0


def test_cer_basic_substitution():
    # one char differs out of four → 0.25
    assert metrics.cer("abcd", "abcx") == 0.25


def test_empty_reference_rules():
    assert metrics.wer("", "") == 0.0
    assert metrics.wer("", "something") == 1.0
    assert metrics.wer("something", "") == 1.0


def test_score_pair_shape():
    out = metrics.score_pair("a b c", "a b c")
    assert set(out) == {"wer", "cer", "word_accuracy", "exact_match",
                        "script_accuracy", "unk_rate"}
    assert out["wer"] == 0.0 and out["cer"] == 0.0
    assert out["word_accuracy"] == 1.0 and out["exact_match"] is True


# ── word accuracy ────────────────────────────────────────────────────────────
def test_word_accuracy_counts_hits_against_the_reference():
    assert metrics.word_accuracy("a b c d e", "a b c d e") == 1.0
    assert metrics.word_accuracy("a b c d e", "a b c d x") == 0.8


def test_word_accuracy_stays_bounded_when_the_model_inserts():
    """The reason this is not 1 - WER: WER exceeds 1 on heavy insertion, which
    would make 1 - WER negative and meaningless."""
    assert metrics.word_accuracy("a b", "a b c d e f") == 1.0
    assert metrics.wer("a b", "a b c d e f") > 1.0


def test_word_accuracy_empty_reference():
    assert metrics.word_accuracy("", "") == 1.0
    assert metrics.word_accuracy("", "something") == 0.0


# ── script accuracy ──────────────────────────────────────────────────────────
def test_script_accuracy_detects_right_and_wrong_script():
    assert metrics.script_accuracy("ମୁଁ କାଲି", "or") == 1.0
    assert metrics.script_accuracy("hello world", "or") == 0.0
    # Assamese text scored as Odia — a wrong-script failure that WER alone hides, and a
    # real risk for a multilingual model serving both.
    assert metrics.script_accuracy("মই কাইলৈ", "or") == 0.0
    assert metrics.script_accuracy("মই কাইলৈ", "as") == 1.0
    assert metrics.script_accuracy("ମୁଁ କାଲି", "as") == 0.0


def test_script_accuracy_is_not_applicable_without_letters():
    """A digits-only transcript is not a wrong-script failure. Scoring it zero
    would penalise a correct phone-number readout."""
    assert metrics.script_accuracy("20 20", "or") is None
    assert metrics.script_accuracy("", "or") is None
    assert metrics.score_pair("20", "20", "or")["script_accuracy"] is None


def test_script_accuracy_partial_for_code_mixed():
    """Code-mixed English is one of the named feedback axes, so a partial score is the
    correct answer rather than a failure."""
    rate = metrics.script_accuracy("ମୁଁ office କୁ ଯାଉଛି", "or")
    assert 0.0 < rate < 1.0


# ── unk rate ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("text,expected_hits", [
    ("hello <unk> world", 1), ("a [UNK] b [unk] c", 2),
    ("clean text here", 0), ("broken ⁇ token", 1),
])
def test_unk_rate(text, expected_hits):
    words = len(text.split())
    assert metrics.unk_rate(text) == pytest.approx(expected_hits / words)


def test_unk_rate_empty():
    assert metrics.unk_rate("") == 0.0


# ── exact match ──────────────────────────────────────────────────────────────
def test_exact_match_ignores_punctuation_and_numeral_form():
    assert metrics.exact_match("୨୦ ମିନିଟ୍!", "20 ମିନିଟ୍", "or") is True
    assert metrics.exact_match("ଏକ", "ଦୁଇ", "or") is False


# ── corpus metrics ───────────────────────────────────────────────────────────
def test_corpus_scores_perfect_and_degraded():
    refs = ["ମୁଁ କାଲି ఉదయం ఆఫీసుకు వెళ్తున్నాను మరియు అక్కడ କୋଡ଼ିଏ నిమిషాలు ఉంటాను"] * 4
    perfect = metrics.corpus_scores(refs, refs, "or")
    assert perfect["bleu"] == 100.0 and perfect["chrf"] == 100.0
    assert perfect["n"] == 4

    degraded = metrics.corpus_scores(refs, ["ସମ୍ପୂର୍ଣ୍ଣ ଭିନ୍ନ"] * 4, "or")
    assert degraded["bleu"] < perfect["bleu"]
    assert degraded["chrf"] < perfect["chrf"]


def test_bleu_does_not_collapse_on_short_utterances():
    """Standard BLEU-4 scores a perfect sub-4-word utterance as 0 because it has
    no 4-grams. The corpus includes short commands, so effective-order handling is
    required or correct transcriptions would report as total failures."""
    short = ["ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି"] * 4
    assert metrics.corpus_scores(short, short, "or")["bleu"] == 100.0


def test_corpus_scores_on_empty_input():
    assert metrics.corpus_scores([], [], "or") == {"bleu": None, "chrf": None, "n": 0}


def test_corpus_scores_skips_rows_with_no_reference():
    refs = ["ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", ""]
    hyps = ["ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", "anything"]
    assert metrics.corpus_scores(refs, hyps, "or")["n"] == 1


def test_sentence_accuracy():
    refs = ["a b", "c d", "e f", "g h"]
    hyps = ["a b", "c d", "e f", "WRONG"]
    assert metrics.sentence_accuracy(refs, hyps) == 0.75
    assert metrics.sentence_accuracy([], []) is None


def test_surface_key_ignores_word_boundaries():
    """surface_key is how the report tells spacing noise from meaning loss."""
    assert metrics.surface_key("ଅ କ", "or") == metrics.surface_key("ଅକ", "or")
    assert metrics.surface_key("ଏକ ଦୁଇ", "or") != metrics.surface_key("ଏକ మూడు", "or")


def test_surface_key_folds_invisibles_and_digits_too():
    assert metrics.surface_key("୨୦ ମିନି‌ଟ୍", "or") == \
           metrics.surface_key("20 ମିନିଟ୍", "or")


# ── annotation and nukta folding: both sides, identically ────────────────────
# Found by reading a completed run: whisper-large-v3-vaani-odia is fine-tuned on the Vaani
# corpus WITH its transcriber annotation, so it emits `{gloss}` and `[unintelligible]`.
# Cleaning only the reference charged it for reproducing its own training convention.
def test_annotation_a_model_reproduces_costs_it_nothing():
    ref = "ଆଉ ଝରକା ମାନେ ବି ଅଛି ଅଫିସ୍ ଟା"
    hyp = "ଆଉ ଝରକା ମାନେ ବି ଅଛି ଅଫିସ୍ {office} ଟା।"
    assert metrics.wer(ref, hyp, "or") == 0.0


def test_bracketed_markers_are_dropped_from_both_sides():
    assert metrics.normalize("[unintelligible] ଲାଗିଛି", "or") == "ଲାଗିଛି"
    assert metrics.normalize("<noise> ଲାଗିଛି </noise>", "or") == "ଲାଗିଛି"


def test_annotation_does_not_become_a_bare_word():
    """Punctuation stripping alone would turn "{office}" into the word "office" and score
    it as content the model invented."""
    assert "office" not in metrics.normalize("ଅଫିସ୍ {office}", "or")


# Unicode excludes these nukta letters from composition, so NFC leaves the precomposed
# form distinct from base+nukta. IndicTrans2 writes one, every ASR model writes the other.
def test_odia_yya_written_either_way_compares_equal():
    decomposed = "ପର୍ଯ୍ଯ଼ନ୍ତ"   # as IndicTrans2 emits
    precomposed = "ପର୍ଯ୍ୟନ୍ତ"        # as the models emit
    assert decomposed != precomposed                      # genuinely different bytes
    assert metrics.normalize(decomposed, "or") == metrics.normalize(precomposed, "or")
    assert metrics.wer(decomposed, precomposed, "or") == 0.0


@pytest.mark.parametrize("pre,base", [
    ("ଡ଼", "ଡ଼"), ("ଢ଼", "ଢ଼"), ("ୟ", "ଯ଼"),
    ("ড়", "ড়"), ("ঢ়", "ঢ়"), ("য়", "য়"),
])
def test_every_excluded_nukta_pair_folds(pre, base):
    assert pre != base
    assert metrics.normalize(pre) == metrics.normalize(base)


def test_script_accuracy_ignores_reproduced_annotation():
    """The Latin inside a gloss is not the model transcribing into the wrong script."""
    assert metrics.script_accuracy("ଅଫିସ୍ {office} ଟା", "or") == 1.0
    assert metrics.script_accuracy("[unintelligible] ଲାଗିଛି", "or") == 1.0


def test_script_accuracy_still_catches_genuine_wrong_script():
    """The guard must not swallow the failure it exists to detect."""
    assert metrics.script_accuracy("office building", "or") == 0.0
    assert metrics.script_accuracy("मैं कल", "or") == 0.0        # Devanagari, not Odia


def test_annotation_stripping_does_not_swallow_a_hallucination():
    """The line between a convention and a failure.

    Measured on a real run: whisper-large-v3-vaani-odia emitted
    `{stay_baby_baby_..._baby_` — a repetition loop inside a brace it never closed. The
    rule strips only CLOSED braces under 40 characters, so the corpus convention the model
    was fine-tuned on costs it nothing while degenerate output is still counted against it.
    Loosening this to an unbounded `{.*` would hide exactly the failure the report exists
    to surface.
    """
    runaway = "ଆକାଶ {stay_" + "baby_" * 36 + "ଅକି"
    normalised = metrics.normalize(runaway, "or")
    assert "baby" in normalised, "a runaway hallucination must survive normalisation"
    assert metrics.script_accuracy(runaway, "or") < 0.5

    closed_gloss = "ଆକାଶ {bus} ଷ୍ଟାଣ୍ଡ"
    assert "bus" not in metrics.normalize(closed_gloss, "or")
    assert metrics.script_accuracy(closed_gloss, "or") == 1.0

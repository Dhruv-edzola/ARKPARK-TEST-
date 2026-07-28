import unicodedata

from benchmark import metrics


def test_normalize_strips_punct_and_collapses_ws():
    assert metrics.normalize("Hello,   world!!") == "hello world"
    assert metrics.normalize("నమస్తే।  బాగున్నారా?") == "నమస్తే బాగున్నారా"


def test_normalize_nfc():
    # A decomposed sequence normalizes to the same string as its composed form.
    decomposed = unicodedata.normalize("NFD", "café")
    assert metrics.normalize(decomposed) == metrics.normalize("café")


def test_wer_identical_is_zero():
    assert metrics.wer("ఒక రెండు మూడు నాలుగు", "ఒక రెండు మూడు నాలుగు") == 0.0


def test_wer_one_substitution_of_four():
    assert metrics.wer("a b c d", "a b c x") == 0.25


def test_wer_ignores_punctuation():
    assert metrics.wer("hello, world!", "hello world") == 0.0


def test_cer_basic_substitution():
    # one char differs out of four → 0.25
    assert metrics.cer("abcd", "abcx") == 0.25


def test_empty_reference_rules():
    assert metrics.wer("", "") == 0.0
    assert metrics.wer("", "something") == 1.0


def test_score_pair_shape():
    out = metrics.score_pair("a b c", "a b c")
    assert set(out) == {"wer", "cer"}
    assert out["wer"] == 0.0 and out["cer"] == 0.0

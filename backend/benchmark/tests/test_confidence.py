"""Confidence analysis is pure arithmetic over result rows, so it is tested
directly with hand-built rows rather than through a run."""

import pytest

from benchmark import confidence, config

KEY = "sravaani"


def _row(id, conf, wer, cer=None, lang="or"):
    return {
        "id": id, "language": lang, "track": "A", "condition": "clean",
        "reference": "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି",
        "models": {KEY: {"text": "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", "confidence": conf,
                         "wer": wer, "cer": cer if cer is not None else wer / 2}},
    }


# ── availability: the guard that stops us plotting a bug ──────────────────────
def test_constant_confidence_is_reported_unusable():
    """A previous ARTPARK integration returned 0.0 for every utterance. A
    histogram of a constant is a bug being rendered as a finding."""
    rows = [_row(i, 0.0, 0.1 * i) for i in range(8)]
    a = confidence.availability(rows, KEY)
    assert a["usable"] is False
    assert "same confidence" in a["reason"]
    assert a["distinct_values"] == 1


def test_missing_confidence_is_reported_unusable():
    rows = [_row(i, None, 0.1) for i in range(5)]
    a = confidence.availability(rows, KEY)
    assert a["usable"] is False
    assert "no confidence" in a["reason"]
    assert a["reported"] == 0


def test_varied_confidence_is_usable():
    rows = [_row(i, i / 10, 0.05) for i in range(10)]
    a = confidence.availability(rows, KEY)
    assert a["usable"] is True and a["reason"] == ""
    assert a["distinct_values"] == 10


def test_analyse_short_circuits_when_unusable():
    rows = [_row(i, 0.5, 0.1) for i in range(6)]
    out = confidence.analyse(rows, KEY)
    assert out["availability"]["usable"] is False
    # nothing else computed, so nothing downstream can plot a constant
    assert set(out) == {"availability"}


def test_analyse_full_payload_when_usable():
    rows = [_row(i, i / 20, 0.5 if i < 10 else 0.0) for i in range(20)]
    out = confidence.analyse(rows, KEY)
    assert set(out) == {"availability", "distribution", "separation",
                        "calibration", "vs_error", "tails"}


# ── separation ───────────────────────────────────────────────────────────────
def test_separation_detects_a_discriminating_score():
    """High confidence on correct rows, low on wrong ones."""
    rows = [_row(i, 0.95, 0.0) for i in range(10)]
    rows += [_row(100 + i, 0.20, 0.8) for i in range(10)]
    s = confidence.separation(rows, KEY)
    assert s["mean_confidence_correct"] > s["mean_confidence_incorrect"]
    assert s["gap"] == pytest.approx(0.75, abs=0.01)
    assert s["discriminates"] is True
    assert s["correlation"] > 0.9


def test_separation_detects_a_useless_score():
    """Same confidence regardless of correctness — the gap must be ~0 and the
    verdict must not claim discrimination."""
    rows = [_row(i, 0.7 + (i % 3) * 0.01, 0.0) for i in range(10)]
    rows += [_row(100 + i, 0.7 + (i % 3) * 0.01, 0.9) for i in range(10)]
    s = confidence.separation(rows, KEY)
    assert abs(s["gap"]) < 0.05
    assert s["discriminates"] is False


def test_separation_detects_an_inverted_score():
    """Confident when wrong — worse than useless, and must not read as passing."""
    rows = [_row(i, 0.2, 0.0) for i in range(10)]
    rows += [_row(100 + i, 0.95, 0.9) for i in range(10)]
    s = confidence.separation(rows, KEY)
    assert s["gap"] < 0
    assert s["discriminates"] is False
    assert s["correlation"] < 0


def test_separation_no_data():
    assert confidence.separation([], KEY) == {"available": False}


# ── calibration ──────────────────────────────────────────────────────────────
def test_perfectly_calibrated_scores_near_zero_ece():
    """In each bin, accuracy matches mean confidence."""
    rows = []
    n = 0
    for b in range(10):
        conf = (b + 0.5) / 10
        for k in range(10):
            correct = k < round(conf * 10)
            rows.append(_row(n, conf, 0.0 if correct else 0.9))
            n += 1
    cal = confidence.calibration(rows, KEY)
    assert cal["ece"] < 0.06
    assert cal["verdict"] in ("well calibrated", "acceptably calibrated")


def test_overconfident_model_is_flagged():
    """Claims 0.95, is right 20% of the time."""
    rows = [_row(i, 0.95, 0.0 if i < 4 else 0.9) for i in range(20)]
    cal = confidence.calibration(rows, KEY)
    assert cal["ece"] > 0.5
    assert cal["overconfident"] is True
    assert cal["signed_error"] > 0
    assert cal["verdict"] == "poorly calibrated"


def test_underconfident_model_is_flagged_the_other_way():
    rows = [_row(i, 0.15, 0.0) for i in range(20)]     # always right, never sure
    cal = confidence.calibration(rows, KEY)
    assert cal["overconfident"] is False
    assert cal["signed_error"] < 0


def test_calibration_curve_covers_every_bin():
    rows = [_row(i, i / 40, 0.0 if i % 2 else 0.9) for i in range(40)]
    cal = confidence.calibration(rows, KEY)
    assert len(cal["curve"]) == config.CONFIDENCE_BINS
    assert sum(b["count"] for b in cal["curve"]) == 40
    for b in cal["curve"]:
        if b["count"] == 0:
            assert b["accuracy"] is None      # empty bins are explicit, not zero


def test_calibration_no_data():
    assert confidence.calibration([], KEY) == {"available": False}


# ── distribution ─────────────────────────────────────────────────────────────
def test_distribution_splits_correct_from_incorrect():
    rows = [_row(i, 0.95, 0.0) for i in range(6)]      # correct, top bin
    rows += [_row(100 + i, 0.05, 0.9) for i in range(4)]  # wrong, bottom bin
    d = confidence.distribution(rows, KEY)
    assert d["n"] == 10
    assert d["correct"][-1] == 6
    assert d["incorrect"][0] == 4
    assert sum(d["correct"]) + sum(d["incorrect"]) == 10


def test_distribution_clamps_confidence_of_one():
    """conf == 1.0 must land in the last bin, not out of range."""
    d = confidence.distribution([_row(0, 1.0, 0.0)], KEY)
    assert d["correct"][-1] == 1


# ── tails ────────────────────────────────────────────────────────────────────
def test_high_confidence_failures_are_surfaced_with_examples():
    rows = [_row(i, 0.97, 0.85) for i in range(3)]     # confidently wrong
    rows += [_row(50 + i, 0.99, 0.0) for i in range(5)]  # confidently right
    t = confidence.tails(rows, KEY)
    assert t["high_confidence_failure_count"] == 3
    assert t["high_confidence_failure_rate"] == pytest.approx(3 / 8)
    ex = t["high_confidence_failures"][0]
    assert {"id", "reference", "hypothesis", "confidence", "wer"} <= set(ex)


def test_low_confidence_correct_are_surfaced():
    rows = [_row(i, 0.2, 0.0) for i in range(4)]       # right but unsure
    rows += [_row(50 + i, 0.9, 0.0) for i in range(6)]
    t = confidence.tails(rows, KEY)
    assert t["low_confidence_correct_count"] == 4
    assert t["low_confidence_correct_rate"] == pytest.approx(4 / 10)


def test_tails_respects_limit():
    rows = [_row(i, 0.99, 0.9) for i in range(40)]
    assert len(confidence.tails(rows, KEY, limit=5)["high_confidence_failures"]) == 5


def test_high_confidence_failures_sorted_most_confident_first():
    rows = [_row(0, 0.85, 0.9), _row(1, 0.99, 0.9), _row(2, 0.92, 0.9)]
    t = confidence.tails(rows, KEY)
    confs = [e["confidence"] for e in t["high_confidence_failures"]]
    assert confs == sorted(confs, reverse=True)


# ── confidence vs error ──────────────────────────────────────────────────────
def test_confidence_vs_error_curve_is_monotone_for_a_good_model():
    """Low confidence should coincide with high WER."""
    rows = [_row(i, i / 20, 1.0 - i / 20) for i in range(20)]
    curve = [b for b in confidence.confidence_vs_error(rows, KEY)["curve"]
             if b["count"]]
    wers = [b["wer"] for b in curve]
    assert wers == sorted(wers, reverse=True)


def test_error_rows_are_ignored_everywhere():
    rows = [_row(i, 0.9, 0.0) for i in range(4)]
    rows.append({"id": 99, "language": "or", "error": "RuntimeError: boom"})
    assert confidence.availability(rows, KEY)["reported"] == 4
    assert confidence.distribution(rows, KEY)["n"] == 4

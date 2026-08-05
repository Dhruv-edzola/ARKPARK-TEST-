"""Offline tests for the error taxonomy.

Hand-built rows, so every attribution rule is checked directly. The properties that
matter most: a category the run never exercised must be reported as *not exercised*
rather than as passing, surface artefacts must not be counted as recognition errors,
and accent/dialect must report "not assessed" when the metadata cannot support it.
"""

import pytest

from benchmark import config, erroranalysis as ea

KEY = "sravaani"
REF = "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି ଏବଂ ସେଠାରେ 20 ମିନିଟ୍ ରହିବି"


def _row(id, wer, *, hyp=None, stressors=(), condition="clean", track="A",
         district=None, gender=None, ref=REF, lang="or", script_acc=1.0,
         disfluency=None, conf=0.8):
    return {
        "id": id, "language": lang, "track": track, "condition": condition,
        "domain": "general", "stressors": list(stressors),
        "disfluency": disfluency, "english": "source sentence",
        "reference": ref, "district": district, "speaker_gender": gender,
        "audio_duration_sec": 5.0,
        "models": {KEY: {
            "text": ref if hyp is None else hyp,
            "wer": wer, "cer": wer / 2, "confidence": conf,
            "script_accuracy": script_acc,
        }},
    }


# ── attribution ──────────────────────────────────────────────────────────────
def test_content_stressors_come_from_the_corpus_not_a_guess():
    row = _row(0, 0.4, stressors=["currency", "numbers"])
    assert set(ea.categories_for(row)) == {"currency", "numbers"}


def test_condition_maps_to_its_error_category():
    assert "background_noise" in ea.categories_for(_row(0, 0.3, condition="noise_10db"))
    assert "telephone_quality" in ea.categories_for(_row(0, 0.3, condition="telephone"))
    assert "fast_speech" in ea.categories_for(_row(0, 0.3, condition="fast_1_25x"))
    assert "clipped_audio" in ea.categories_for(_row(0, 0.3, condition="clipped"))
    assert "speaker_interruptions" in ea.categories_for(
        _row(0, 0.3, condition="interruption"))


def test_disfluency_maps_to_its_error_category():
    assert "hesitations" in ea.categories_for(_row(0, 0.2, disfluency="hesitation"))
    assert "false_starts" in ea.categories_for(_row(0, 0.2, disfluency="false_start"))
    assert "long_pauses" in ea.categories_for(_row(0, 0.2, disfluency="long_pause"))


def test_accent_and_dialect_only_attach_to_real_rows_with_district():
    assert "accent_variation" in ea.categories_for(
        _row(0, 0.3, track="B", district="Guntur"))
    assert "accent_variation" not in ea.categories_for(_row(0, 0.3, track="B"))
    assert "accent_variation" not in ea.categories_for(
        _row(0, 0.3, track="A", district="Guntur"))


def test_short_command_is_a_shape_not_an_error_category():
    assert ea.categories_for(_row(0, 0.3, stressors=["short_command"])) == []


# ── per-category reporting ───────────────────────────────────────────────────
def test_untested_categories_are_marked_not_exercised():
    """Critical: 'we never tested this' must not read as 'this passed'."""
    rows = [_row(i, 0.0, stressors=["currency"]) for i in range(5)]
    out = ea.analyse(rows, KEY)
    assert out["per_category"]["currency"]["exercised"] is True
    assert out["per_category"]["echo"]["exercised"] is False
    assert out["per_category"]["echo"]["failure_rate"] is None
    assert "echo" in out["not_exercised"]
    assert "accent_variation" in out["not_exercised"]


def test_failure_rate_and_delta_against_baseline():
    rows = [_row(i, 0.02) for i in range(10)]                    # clean baseline
    rows += [_row(100 + i, 0.6, stressors=["currency"]) for i in range(5)]
    out = ea.analyse(rows, KEY)
    cur = out["per_category"]["currency"]
    assert cur["count"] == 5
    assert cur["failures"] == 5
    assert cur["failure_rate"] == 1.0
    assert cur["mean_wer"] == 0.6
    assert cur["delta_vs_baseline"] > 0.5


def test_every_category_carries_worked_examples():
    """A category without examples is an assertion, not evidence."""
    rows = [_row(i, 0.7, hyp="ଭୁଲ", stressors=["dates"]) for i in range(6)]
    cat = ea.analyse(rows, KEY, examples=3)["per_category"]["dates"]
    assert len(cat["examples"]) == 3
    for ex in cat["examples"]:
        assert ex["reference"] and ex["hypothesis"]
        assert ex["wer"] is not None


def test_examples_are_the_worst_offenders_first():
    rows = [_row(0, 0.3, hyp="a", stressors=["numbers"]),
            _row(1, 0.9, hyp="b", stressors=["numbers"]),
            _row(2, 0.5, hyp="c", stressors=["numbers"])]
    ex = ea.analyse(rows, KEY)["per_category"]["numbers"]["examples"]
    assert [e["wer"] for e in ex] == [0.9, 0.5, 0.3]


def test_categories_are_ranked_worst_first():
    rows = [_row(i, 0.9, hyp="x", stressors=["currency"]) for i in range(4)]
    rows += [_row(50 + i, 0.0, stressors=["dates"]) for i in range(4)]
    out = ea.analyse(rows, KEY)
    assert out["ranked_categories"][0] == "currency"
    assert out["worst_category"] == "currency"


# ── surface artefacts are not recognition errors ─────────────────────────────
def test_word_boundary_difference_is_a_surface_artefact():
    """Character-identical once spacing is removed: nothing was misheard."""
    ref = "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି"
    row = _row(0, 0.33, hyp="ମୁଁକାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", ref=ref)
    assert ea.surface_kind(row, KEY) == "word_boundary"


def test_digit_written_as_words_is_a_surface_artefact():
    row = _row(0, 0.2, ref="ମୁଁ 20 ମିନିଟ୍", hyp="ମୁଁ କୋଡ଼ିଏ ମିନିଟ୍")
    assert ea.surface_kind(row, KEY) == "digit_format"


def test_native_numerals_are_not_an_artefact_at_all():
    """They fold to ASCII in normalisation, so WER is already 0."""
    row = _row(0, 0.0, ref="ମୁଁ 20 ମିନିଟ୍", hyp="ମୁଁ ୨୦ ମିନିଟ୍")
    assert ea.surface_kind(row, KEY) is None


def test_a_genuine_mishearing_is_not_an_artefact():
    row = _row(0, 0.5, ref="ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", hyp="ମୁଁ କାଲି ବିଦ୍ୟାଳୟ ଯାଉଛି")
    assert ea.surface_kind(row, KEY) is None


def test_surface_artefacts_are_counted_and_exampled_separately():
    rows = [_row(i, 0.33, ref="ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି",
                 hyp="ମୁଁକାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି") for i in range(3)]
    out = ea.analyse(rows, KEY)
    assert out["surface_artefacts"]["counts"]["word_boundary"] == 3
    assert out["surface_artefacts"]["rate"] == 1.0
    assert len(out["surface_artefacts"]["examples"]["word_boundary"]) > 0


# ── catastrophic failures ────────────────────────────────────────────────────
def test_empty_output_is_catastrophic():
    out = ea.analyse([_row(0, 1.0, hyp="")], KEY)
    assert out["catastrophic"]["empty"]["count"] == 1
    assert out["catastrophic"]["empty"]["rate"] == 1.0


def test_wrong_script_is_catastrophic():
    out = ea.analyse([_row(0, 1.0, hyp="hello world", script_acc=0.0)], KEY)
    assert out["catastrophic"]["wrong_script"]["count"] == 1


def test_truncation_is_catastrophic():
    out = ea.analyse([_row(0, 0.7, hyp="ମୁଁ କାଲି")], KEY)
    assert out["catastrophic"]["truncated"]["count"] == 1


def test_runaway_generation_is_catastrophic():
    out = ea.analyse([_row(0, 3.0, ref="ଏକ ଦୁଇ ତିନି",
                           hyp="ଏକ ଦୁଇ ତିନି " * 12)], KEY)
    assert out["catastrophic"]["hallucinated"]["count"] == 1


def test_clean_run_has_no_catastrophic_failures():
    out = ea.analyse([_row(i, 0.02) for i in range(6)], KEY)
    assert out["catastrophic_rate"] == 0.0


# ── robustness curve ─────────────────────────────────────────────────────────
def test_robustness_measures_degradation_against_clean():
    rows = [_row(i, 0.10, condition="clean") for i in range(5)]
    rows += [_row(20 + i, 0.30, condition="noise_10db") for i in range(5)]
    rows += [_row(40 + i, 0.50, condition="telephone") for i in range(5)]
    rb = ea.robustness(rows, KEY)
    assert rb["baseline_wer"] == 0.10
    assert rb["worst_condition"] == "telephone"
    assert rb["worst_wer"] == 0.50
    # 0.10 -> 0.50 is a 4x relative increase
    assert rb["worst_relative_increase"] == pytest.approx(4.0)
    noise = next(c for c in rb["curve"] if c["condition"] == "noise_10db")
    assert noise["delta"] == pytest.approx(0.20)


def test_robustness_curve_follows_config_order():
    rows = [_row(i, 0.1, condition=c) for i, c in enumerate(
        ["telephone", "clean", "noise_10db"])]
    order = [c["condition"] for c in ea.robustness(rows, KEY)["curve"]]
    assert order == [c for c in config.CONDITIONS if c in order]
    assert order[0] == "clean"


def test_robustness_with_only_clean_audio():
    rb = ea.robustness([_row(i, 0.1) for i in range(4)], KEY)
    assert rb["worst_condition"] is None
    assert rb["worst_relative_increase"] is None


# ── speaker analysis ─────────────────────────────────────────────────────────
def test_district_spread_is_reported_when_metadata_supports_it():
    rows = [_row(i, 0.10, track="B", district="Guntur", gender="male")
            for i in range(4)]
    rows += [_row(20 + i, 0.40, track="B", district="Nellore", gender="female")
             for i in range(4)]
    sp = ea.by_speaker(rows, KEY)
    assert sp["available"] is True
    assert sp["district_count"] == 2
    assert sp["best_district"] == "Guntur"
    assert sp["worst_district"] == "Nellore"
    assert sp["spread"] == pytest.approx(0.30)
    assert sp["gender_gap"] == pytest.approx(0.30)
    assert "proxy" in sp["note"]


def test_single_district_reports_not_assessed():
    """Must not imply accent coverage we do not have."""
    rows = [_row(i, 0.2, track="B", district="Guntur") for i in range(6)]
    sp = ea.by_speaker(rows, KEY)
    assert sp["available"] is False
    assert "NOT assessed" in sp["reason"]


def test_missing_district_metadata_reports_not_assessed():
    rows = [_row(i, 0.2, track="B") for i in range(6)]
    assert ea.by_speaker(rows, KEY)["available"] is False


def test_thin_groups_are_excluded_from_the_spread():
    rows = [_row(i, 0.1, track="B", district="Big") for i in range(5)]
    rows += [_row(90, 0.9, track="B", district="Tiny")]      # only 1 utterance
    sp = ea.by_speaker(rows, KEY, min_per_group=3)
    assert sp["available"] is False          # only one group qualified


def test_speaker_analysis_ignores_synthetic_rows():
    rows = [_row(i, 0.1, track="A", district="Guntur") for i in range(6)]
    sp = ea.by_speaker(rows, KEY)
    assert sp["available"] is False
    assert "no real-audio rows" in sp["reason"]


# ── robustness to bad input ──────────────────────────────────────────────────
def test_error_rows_are_ignored():
    rows = [_row(i, 0.1) for i in range(4)]
    rows.append({"id": 99, "language": "or", "error": "RuntimeError: boom"})
    assert ea.analyse(rows, KEY)["scored_rows"] == 4


def test_analyse_on_no_rows():
    out = ea.analyse([], KEY)
    assert out["scored_rows"] == 0
    assert out["baseline_wer"] is None
    assert out["worst_category"] is None
    assert len(out["not_exercised"]) == len(config.ERROR_CATEGORIES)

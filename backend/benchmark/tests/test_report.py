"""Offline tests for aggregation, evidence assembly and the triage dashboard.

``build_evidence`` is the single source every downstream consumer reads — the readiness
score, the findings, and every table in the PDF — so most of these tests are about it
producing a complete and internally consistent payload.
"""

import json

from benchmark import config, report

KEY = config.SUBJECT_KEYS[0]
REF = "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି ଏବଂ ସେଠାରେ 20 ମିନିଟ୍ ରହିବି"


def _row(id, wer, *, track="A", condition="clean", lang="or", hyp=None, conf=0.8,
         stressors=(), district=None, gender=None, dur=5.0, decoder="tdt",
         script_acc=1.0, asr_sec=0.5):
    text = REF if hyp is None else hyp
    row = {
        "id": id, "track": track, "condition": condition, "language": lang,
        "reference": REF, "english": "source sentence",
        "categories": ["has_number"], "domain": "general",
        "stressors": list(stressors), "disfluency": None,
        "audio_path": f"audio/{condition}/{id:04d}.wav",
        "audio_duration_sec": dur,
        "models": {KEY: {
            "model": KEY, "decoder": decoder, "text": text, "confidence": conf,
            "wer": wer, "cer": wer / 2, "word_accuracy": max(0.0, 1 - wer),
            "exact_match": wer == 0, "script_accuracy": script_acc, "unk_rate": 0.0,
            "asr_sec": asr_sec,
            "resources": {"model": KEY, "decoder": decoder, "cold": False,
                          "inference_sec": asr_sec, "rss_after_mb": 2000.0,
                          "cuda_peak_mb": 1800.0, "gpu_util_mean": 60.0,
                          "gpu_available": True, "cpu_percent": 50.0},
        }},
        "latency": {"reference_sec": 0.4, "tts_sec": 2.0, "augment_sec": 0.02,
                    "preprocess_sec": 0.05, "gpu_wait_sec": 0.0, "total_sec": 5.0},
    }
    if district:
        row["district"] = district
    if gender:
        row["speaker_gender"] = gender
    return row


def _fixture():
    rows = [_row(i, 0.05) for i in range(6)]
    rows += [_row(20 + i, 0.30, condition="noise_10db") for i in range(6)]
    rows += [_row(40 + i, 0.20, track="B", condition="real", district="Guntur",
                  gender="male") for i in range(5)]
    rows += [_row(60 + i, 0.45, track="B", condition="real", district="Nellore",
                  gender="female") for i in range(5)]
    rows.append({"id": 99, "track": "A", "condition": "clean", "language": "or",
                 "error": "TTSError: nope"})
    return rows


# ── aggregate (triage dashboard) ─────────────────────────────────────────────
def test_aggregate_counts_and_means():
    agg = report.aggregate(_fixture(), lang="or")
    assert agg["succeeded"] == 22 and agg["errored"] == 1
    assert agg["language_name"] == "Odia"
    assert agg["per_model"][KEY]["mean_wer"] is not None


def test_aggregate_adds_the_new_metric_fields():
    m = report.aggregate(_fixture(), lang="or")["per_model"][KEY]
    for field in ("word_accuracy", "script_accuracy", "unk_rate",
                  "exact_match_rate", "per_condition"):
        assert field in m, field


def test_per_condition_breakdown_follows_config_order():
    agg = report.aggregate(_fixture(), lang="or")
    conds = list(agg["per_model"][KEY]["per_condition"])
    assert conds[0] == "clean"
    assert "noise_10db" in conds and "real" in conds
    assert agg["per_model"][KEY]["per_condition"]["noise_10db"]["wer"] == 0.30


def test_aggregate_on_only_error_rows():
    agg = report.aggregate([{"id": 0, "language": "or", "error": "boom"}], lang="or")
    assert agg["succeeded"] == 0 and agg["errored"] == 1
    assert agg["model_keys"] == []


# ── build_evidence ───────────────────────────────────────────────────────────
def test_evidence_has_every_block_the_paper_needs():
    ev = report.build_evidence(_fixture(), KEY)
    for block in ("accuracy", "overall", "languages", "latency", "resources",
                  "confidence", "confidence_detail", "errors", "robustness",
                  "speakers", "failure_modes", "score", "findings"):
        assert block in ev, block
    assert ev["scored"] == 22 and ev["errored"] == 1


def test_evidence_splits_by_track():
    ev = report.build_evidence(_fixture(), KEY)
    assert set(ev["accuracy"]) == {"A", "B"}
    assert ev["accuracy"]["A"]["n"] == 12
    assert ev["accuracy"]["B"]["n"] == 10
    # Track B rows are worse here, so it must show a higher error rate
    assert ev["accuracy"]["B"]["mean_wer"] > ev["accuracy"]["A"]["mean_wer"]


def test_evidence_includes_corpus_level_metrics():
    ev = report.build_evidence(_fixture(), KEY)
    for block in (ev["overall"], ev["accuracy"]["A"]):
        assert block["bleu"] is not None
        assert block["chrf"] is not None
        assert block["sentence_accuracy"] is not None


def test_evidence_per_language_carries_its_own_analysis():
    rows = _fixture() + [_row(200 + i, 0.5, lang="as") for i in range(6)]
    ev = report.build_evidence(rows, KEY)
    assert set(ev["languages"]) == {"or", "as"}
    for block in ev["languages"].values():
        for sub in ("latency", "confidence", "errors", "robustness", "speakers"):
            assert sub in block


def test_score_is_computed_and_bounded():
    ev = report.build_evidence(_fixture(), KEY)
    score = ev["score"]
    assert 0 <= score["total"] <= 100
    assert score["recommendation"] in [b[1] for b in config.READINESS_BANDS]
    assert set(score["dimensions"]) == set(config.READINESS_WEIGHTS)


def test_findings_cite_evidence():
    ev = report.build_evidence(_fixture(), KEY)
    for f in ev["findings"]:
        assert f["id"].startswith("F-")
        assert f["evidence"] and f["recommendation"]


def test_language_gap_is_detected_in_the_score():
    """Odia good, Assamese bad — the coverage dimension must notice."""
    rows = [_row(i, 0.05, lang="or") for i in range(8)]
    rows += [_row(50 + i, 0.55, lang="as") for i in range(8)]
    ev = report.build_evidence(rows, KEY)
    cov = ev["score"]["dimensions"]["language_coverage"]
    assert cov["measured"] is True
    assert cov["fraction"] == 0.0          # spread far beyond the zero point
    assert any(f["area"] == "Language coverage" for f in ev["findings"])


def test_robustness_degradation_is_carried_into_the_evidence():
    ev = report.build_evidence(_fixture(), KEY)
    rb = ev["robustness"]
    assert rb["baseline_condition"] == "clean"
    assert rb["worst_relative_increase"] is not None
    assert rb["worst_condition"] != "clean"


def test_speaker_analysis_uses_the_real_rows():
    ev = report.build_evidence(_fixture(), KEY)
    sp = ev["speakers"]
    assert sp["available"] is True
    assert sp["district_count"] == 2
    assert sp["spread"] > 0


def test_constant_confidence_is_reported_unusable_end_to_end():
    """The single most important defensive path: a constant score must not be plotted."""
    rows = [_row(i, 0.1 * (i % 5), conf=0.0) for i in range(12)]
    ev = report.build_evidence(rows, KEY)
    assert ev["confidence"]["available"] is False
    assert "same confidence" in ev["confidence"]["reason"]
    d = ev["score"]["dimensions"]["confidence_calibration"]
    assert d["measured"] is False
    assert "confidence_calibration" in ev["score"]["excluded_dimensions"]
    # Renormalised rather than docked. These rows are also single-language and
    # single-condition, so coverage and robustness drop out as well — assert the
    # weight actually removed rather than hardcoding a total.
    excluded = ev["score"]["excluded_dimensions"]
    expected = 100 - sum(config.READINESS_WEIGHTS[k] for k in excluded)
    assert ev["score"]["available_weight"] == expected
    assert ev["score"]["renormalised"] is True
    assert any("no usable per-utterance confidence" in f["finding"].lower()
               for f in ev["findings"])


def test_missing_confidence_field_is_also_handled():
    rows = [_row(i, 0.1, conf=None) for i in range(8)]
    ev = report.build_evidence(rows, KEY)
    assert ev["confidence"]["available"] is False


def test_catastrophic_failures_reach_the_score():
    rows = [_row(i, 0.05) for i in range(10)]
    rows += [_row(50 + i, 1.0, hyp="") for i in range(3)]
    ev = report.build_evidence(rows, KEY)
    assert ev["failure_modes"]["breakdown"]["empty"] == 3
    assert ev["failure_modes"]["catastrophic_rate"] > 0
    assert any("empty transcripts" in f["finding"] for f in ev["findings"])


def test_evidence_on_only_error_rows_does_not_crash():
    ev = report.build_evidence([{"id": 0, "language": "or", "error": "boom"}], KEY)
    assert ev["scored"] == 0
    assert ev["score"]["total"] == 0.0


# ── dashboard rendering ──────────────────────────────────────────────────────
def test_write_report_is_self_contained(tmp_path):
    meta = {"run_id": "testrun", "created": "2026-07-29 10:00"}
    agg = report.write_report(_fixture(), tmp_path, meta, lang="or")
    assert agg["succeeded"] == 22

    saved = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert saved["meta"]["run_id"] == "testrun"

    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    low = text.lower()
    assert "<!doctype html>" in low
    for bad in ("http://", "https://", "cdn.", "@import"):
        assert bad not in low
    assert "const RESULTS =" in text


def test_dashboard_renders_its_four_sections(tmp_path):
    report.write_report(_fixture(), tmp_path, {"run_id": "r", "created": "now"},
                        lang="or")
    text = (tmp_path / "report.html").read_text(encoding="utf-8")
    for n in ("01", "02", "03", "04"):
        assert f">{n} — <span>" in text


def test_write_index_across_languages(tmp_path):
    aggs = {}
    for lang in ("or", "as"):
        rows = [dict(r, language=lang) for r in _fixture()]
        aggs[lang] = report.aggregate(rows, lang=lang)
    report.write_index(aggs, tmp_path, {"run_id": "r", "created": "now"})
    text = (tmp_path / "index.html").read_text(encoding="utf-8")
    for name in ("Odia", "Assamese"):
        assert name in text
    for lang in ("or", "as"):
        assert f"{lang}/report.html" in text
    assert "http://" not in text.lower()


def test_bar_path_is_square_at_the_baseline():
    p = report._bar_path(10, 0, 100, 14, r=4)
    assert p.startswith("M10.0,0.0") and "a4.0,4.0" in p
    assert report._bar_path(0, 0, 0, 14) == ""

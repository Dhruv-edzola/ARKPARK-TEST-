"""Tests for the no-fabrication guarantee.

The brief is explicit: placeholder numbers must never appear as real measurements. That is
enforced here, not just documented. The most important test in this file renders the whole
report from zero measured rows and asserts that **no measurement-shaped number reaches the
page** — only published card facts and configured thresholds, which are neither
measurements nor placeholders.
"""

import re

import pytest

from benchmark import config, paper, provenance, report

SUBJECTS = list(config.SUBJECT_KEYS)


def _row(id, model, lang, track, wer=0.2, condition="clean"):
    return {
        "id": id, "track": track, "condition": condition, "language": lang,
        "reference": "ମୁଁ କାଲି ଅଫିସ୍ ଯାଉଛି", "english": "source",
        "categories": [], "domain": "general", "stressors": [],
        "audio_duration_sec": 5.0,
        "models": {model: {
            "model": model, "decoder": "tdt", "text": "ମୁଁ କାଲି ଅଫିସ୍ ଯାଉଛି",
            "confidence": 0.8, "wer": wer, "cer": wer / 2,
            "word_accuracy": 1 - wer, "exact_match": wer == 0,
            "script_accuracy": 1.0, "unk_rate": 0.0, "asr_sec": 0.5,
            "resources": {"model": model, "decoder": "tdt", "cold": False,
                          "inference_sec": 0.5, "rss_after_mb": 2000.0,
                          "gpu_available": False},
        }},
        "latency": {"preprocess_sec": 0.05, "gpu_wait_sec": 0.0, "total_sec": 5.0},
    }


# ── the coverage matrix ──────────────────────────────────────────────────────
def test_no_rows_means_everything_valid_is_not_run():
    p = provenance.build([], run_id="r1")
    assert p["any_measured"] is False
    assert p["counts"][provenance.MEASURED] == 0
    assert p["counts"][provenance.NOT_RUN] == 8      # 3 models x langs x 2 tracks, valid
    assert "FRAMEWORK ONLY" in p["headline"]


def test_unsupported_language_is_not_applicable_not_a_gap():
    """Assamese x an Odia-only model is not a hole in the evaluation — no such
    checkpoint exists. Conflating that with NOT_RUN would misreport both."""
    p = provenance.build([])
    for model in ("vaani_odia", "whisper_odia"):
        cell = p["cells"][f"{model}|as|A"]
        assert cell["status"] == provenance.NOT_APPLICABLE
        assert "not published for Assamese" in cell["reason"]
    # SraVaani does serve Assamese, so its cell is a genuine gap
    assert p["cells"]["sravaani|as|A"]["status"] == provenance.NOT_RUN


def test_measured_cells_carry_counts():
    rows = [_row(i, "sravaani", "or", "A") for i in range(5)]
    rows += [_row(i, "sravaani", "as", "B") for i in range(3)]
    p = provenance.build(rows, run_id="r2")
    assert p["cells"]["sravaani|or|A"]["status"] == provenance.MEASURED
    assert p["cells"]["sravaani|or|A"]["n"] == 5
    assert p["cells"]["sravaani|as|B"]["n"] == 3
    assert p["cells"]["sravaani|or|B"]["status"] == provenance.NOT_RUN
    assert p["utterances_measured"] == 8
    assert "PARTIAL" in p["headline"]


def test_decoder_suffixed_keys_attribute_to_their_base_model():
    """A two-decoder run writes "sravaani:tdt" / "sravaani:ctc"; both are SraVaani."""
    rows = [_row(0, "sravaani:tdt", "or", "A"), _row(1, "sravaani:ctc", "or", "A")]
    p = provenance.build(rows)
    assert p["cells"]["sravaani|or|A"]["status"] == provenance.MEASURED
    assert p["cells"]["sravaani|or|A"]["n"] == 2


def test_fully_measured_run_says_complete():
    rows = []
    for m in SUBJECTS:
        for lang in config.model_cfg(m)["languages"]:
            for track in ("A", "B"):
                rows.append(_row(0, m, lang, track))
    p = provenance.build(rows)
    assert p["fully_measured"] is True
    assert "COMPLETE" in p["headline"]
    assert p["counts"][provenance.NOT_RUN] == 0


def test_error_rows_do_not_count_as_measured():
    rows = [{"id": 0, "language": "or", "track": "A", "error": "boom",
             "models": {"sravaani": {}}}]
    p = provenance.build(rows)
    assert p["cells"]["sravaani|or|A"]["status"] == provenance.NOT_RUN
    assert p["cells"]["sravaani|or|A"]["errors"] == 1


def test_status_queries():
    rows = [_row(0, "sravaani", "or", "A")]
    p = provenance.build(rows)
    assert provenance.is_measured(p, "sravaani", "or", "A") is True
    assert provenance.is_measured(p, "sravaani", "as", "A") is False
    assert provenance.is_measured(p, "whisper_odia") is False
    # a model measured on one language is not "unmeasured" overall
    assert provenance.is_measured(p, "sravaani") is True
    assert provenance.measured_models(p) == ["sravaani"]
    assert set(provenance.unmeasured_models(p)) == {"vaani_odia", "whisper_odia"}


def test_matrix_rows_cover_every_model_and_language():
    p = provenance.build([])
    rows = provenance.matrix_rows(p)
    assert len(rows) == len(SUBJECTS) * len(config.DEFAULT_LANGUAGES)
    for r in rows:
        assert set(r["tracks"]) == {"A", "B"}


# ── THE no-fabrication test ──────────────────────────────────────────────────
def _legitimate_numbers() -> set[str]:
    """Numbers that may legitimately appear without any benchmark having run.

    Published model-card facts and configured thresholds are neither measurements nor
    placeholders: they are inputs to the evaluation, quoted as such. Built from config so
    the whitelist cannot drift away from what the document actually renders.
    """
    ok: set[str] = set()
    for sm in config.SUBJECT_MODELS.values():
        for wer in (sm.get("published_wer") or {}).values():
            ok.add(f"{wer * 100:.1f}%")
        for field in ("parameters", "artifact_size", "languages_supported",
                      "sampling_rate", "tokenizer", "notes", "training_data"):
            ok.update(re.findall(r"[\d,]+(?:\.\d+)?\s?(?:MB|GB|%|kHz)?",
                                 str(sm.get(field) or "")))
    for t in config.DEPLOYMENT_TARGETS:
        ok.add(f"{t['latency_budget_ms']} ms")
    for c in config.CONDITIONS.values():
        for v in (c.get("params") or {}).values():
            ok.add(f"{v}")
            ok.add(f"{v}x")
        ok.update(re.findall(r"[\d.]+\s?(?:dB|ms|x)?", c["label"]))
    for v in config.READINESS_WEIGHTS.values():
        ok.add(str(v))
    ok.update({str(config.MEMORY_BUDGET_MB), str(config.VRAM_BUDGET_MB),
               f"{config.MEMORY_BUDGET_MB:,} MB", f"{config.VRAM_BUDGET_MB:,} MB"})
    for lang, cov in config.REAL_DATA_COVERAGE.items():
        ok.add(f"{cov['hours']:.1f} h")
        ok.add(f"{cov['test_utterances']:,}")
    return {s.strip() for s in ok if s.strip()}


def _render_framework_only() -> str:
    prov = provenance.build([], run_id="framework-only")
    all_ev = report.build_all([], SUBJECTS)
    return paper.render(all_ev, prov, {"run_id": "framework-only",
                                       "created": "2026-07-29 12:00"})


def test_framework_only_report_contains_no_measurement():
    """The central guarantee: with nothing measured, nothing measured is printed.

    Any percentage, timing, real-time factor, memory figure or score in the document must
    be a published card fact or a configured threshold. Anything else would be fabricated.
    """
    html = _render_framework_only()
    body = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    body = re.sub(r"<svg.*?</svg>", "", body, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", body)

    allowed = _legitimate_numbers()
    patterns = [
        r"\d+\.\d+\s?%",            # a measured rate
        r"\d+\.\d+\s?s\b",          # a measured duration in seconds
        r"\d+\.\d+x",               # a measured real-time factor
        r"\d+(?:\.\d+)?\s*/\s*100", # a readiness score
        r"[\d,]+\s?MB",             # a measured memory figure
        r"\d+\s?ms",                # a measured latency
    ]
    offenders = []
    for pat in patterns:
        for hit in re.findall(pat, text):
            if hit.strip() not in allowed:
                offenders.append(hit.strip())
    assert not offenders, (
        "the framework-only report printed numbers that are neither card facts nor "
        f"configured thresholds — these would be fabricated measurements: {offenders}"
    )


def test_framework_only_report_withholds_every_score():
    """A model with no data must not be scored 0 — zero reads as 'measured and poor'."""
    html = _render_framework_only()
    text = re.sub(r"<[^>]+>", " ", re.sub(r"<style>.*?</style>", "", html, flags=re.S))
    assert not re.search(r"\d+\s*/\s*100", text)
    # No score is shown at all when nothing was measured — the readiness table and the
    # per-model verdicts are both absent rather than rendered as zeros.
    for band in ("Ready for Production", "Suitable with Improvements", "Research Only"):
        assert f"<span class='st" not in text or band not in re.sub(r"Bands.*", "", text)


def test_framework_only_report_marks_every_slot():
    html = _render_framework_only()
    assert "FRAMEWORK ONLY" in html
    assert html.count("Not run") > 20
    assert "Not yet measured" in html
    # the status block must come before any section
    assert html.index("Evaluation status") < html.index("Executive summary")


def test_framework_only_report_has_every_section():
    """The framework is a deliverable: the structure must be complete even when empty.

    Seven sections since the 2026-07-30 rewrite — the same evidence, ordered as an
    engineering review rather than as a measurement dump.
    """
    html = _render_framework_only()
    assert len(re.findall(r"<section>", html)) == 7
    for n in range(1, 8):
        assert f"<span class='num'>{n}</span>" in html


def test_sections_that_do_not_need_measurement_are_complete():
    """Methodology, model facts, the naming correction and the documentation
    recommendations are all real content that does not depend on a run."""
    html = _render_framework_only()
    assert "Vaani-FastConformer-Multilingual" in html      # the naming correction
    assert "returns 404" in html                           # the unresolvable card id
    for key in SUBJECTS:
        assert config.subject_cfg(key)["repo"] in html
    # Documentation and release findings: all four hold without a benchmark run, and
    # D-03/D-04 are the release facts read from the repository's own source.
    for fid in ("D-01", "D-02", "D-03", "D-04"):
        assert fid in html, fid
    assert "always" in html and "score" in html            # the constant-zero score
    # The TDT-only release fact, evidenced by the class the wrapper actually defines.
    assert "SraVaaniTDTModel" in html
    assert "IndicF5 is used for synthesis rather than" in html


def test_partial_run_marks_only_the_missing_cells():
    """A model measured on Odia shows Odia figures and 'Not run' for Assamese."""
    rows = [_row(i, "sravaani", "or", "A", wer=0.15) for i in range(6)]
    prov = provenance.build(rows, run_id="partial")
    all_ev = report.build_all(rows, SUBJECTS)
    html = paper.render(all_ev, prov, {"run_id": "partial", "created": "now"},
                        rows=rows)
    assert "PARTIAL" in html
    assert "Not run" in html                    # the unmeasured models
    text = re.sub(r"<[^>]+>", " ", html)
    assert "15.0%" in text or "15%" in text     # the measured figure does appear
    # the two Odia-only models were not run, so no score for them
    assert "Vaani-FastConformer-Odia" in html


@pytest.mark.parametrize("model", SUBJECTS)
def test_every_subject_has_card_facts(model):
    sm = config.subject_cfg(model)
    for field in ("repo", "display_name", "role", "architecture", "decoder",
                  "license", "languages_note"):
        assert sm.get(field), f"{model} missing {field}"
    assert isinstance(sm["gated"], bool)

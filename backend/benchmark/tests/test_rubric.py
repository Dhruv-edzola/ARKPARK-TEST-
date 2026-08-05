"""Production readiness scoring is pure arithmetic over an evidence dict, so it is
tested directly. The properties that matter: every dimension is justified, an
unmeasurable dimension is EXCLUDED rather than scored zero, and the findings cite real
numbers."""

import pytest

from benchmark import config, rubric


def _evidence(**over):
    """Evidence for a model that scores full marks, before overrides."""
    ev = {
        "accuracy": {"A": {"mean_wer": 0.0}, "B": {"mean_wer": 0.0}},
        "robustness": {"baseline_wer": 0.05, "worst_wer": 0.05,
                       "worst_condition": "noise_10db", "worst_relative_increase": 0.0},
        "latency": {"rtf": {"median": 0.1, "p95": 0.2}, "bottleneck": "inference",
                    "model_load_sec": 5.0, "inference_total_sec": 60.0},
        "failure_modes": {"catastrophic_rate": 0.0, "breakdown": {}},
        "confidence": {"available": True, "ece": 0.0, "verdict": "well calibrated",
                       "strength": "strong", "gap": 0.5,
                       "high_confidence_failure_rate": 0.0},
        "languages": {"or": {"mean_wer": 0.05}, "as": {"mean_wer": 0.05}},
        "resources": {"rss_mb": {"max": 100.0}, "cuda_peak_mb": {"max": 100.0},
                      "gpu_util_percent": {"mean": 90.0}, "gpu_available": True},
        "errors": {"ranked_categories": [], "per_category": {}},
    }
    ev.update(over)
    return ev


# ── overall shape ────────────────────────────────────────────────────────────
def test_perfect_evidence_scores_100_and_is_ready():
    s = rubric.score_readiness(_evidence())
    assert s["total"] == 100.0
    assert s["recommendation"] == "Ready for Production"
    assert s["ready"] is True
    assert s["renormalised"] is False
    assert "full 100 points" in s["basis_note"]


def test_worst_evidence_scores_zero_and_is_research_only():
    s = rubric.score_readiness(_evidence(
        accuracy={"A": {"mean_wer": 1.0}, "B": {"mean_wer": 1.0}},
        robustness={"baseline_wer": 0.5, "worst_wer": 2.0,
                    "worst_condition": "noise_5db", "worst_relative_increase": 5.0},
        latency={"rtf": {"median": 9.0, "p95": 12.0}},
        failure_modes={"catastrophic_rate": 0.5, "breakdown": {"empty": 20}},
        confidence={"available": True, "ece": 0.9, "strength": "none", "gap": 0.0},
        languages={"or": {"mean_wer": 0.05}, "as": {"mean_wer": 0.95}},
        resources={"rss_mb": {"max": 99999.0}, "cuda_peak_mb": {"max": 99999.0},
                   "gpu_util_percent": {"mean": 0.0}, "gpu_available": True},
    ))
    assert s["total"] == 0.0
    assert s["recommendation"] == "Research Only"
    assert s["ready"] is False


def test_every_dimension_is_present_and_justified():
    s = rubric.score_readiness(_evidence())
    assert set(s["dimensions"]) == set(config.READINESS_WEIGHTS)
    for key, d in s["dimensions"].items():
        assert d["label"]
        assert d["justification"], f"{key} has no justification"
        assert len(d["justification"]) > 20, f"{key} justification is too thin"
        assert d["weight"] == config.READINESS_WEIGHTS[key]


def test_points_never_exceed_the_dimension_weight():
    s = rubric.score_readiness(_evidence(
        accuracy={"B": {"mean_wer": -1.0}},          # nonsense input
        languages={"or": {"mean_wer": 0.0}, "as": {"mean_wer": 0.0}},
    ))
    for key, d in s["dimensions"].items():
        if d["measured"]:
            assert 0 <= d["points"] <= config.READINESS_WEIGHTS[key], key


@pytest.mark.parametrize("total,expected", [
    (100, "Ready for Production"), (80, "Ready for Production"),
    (79.9, "Suitable with Improvements"), (60, "Suitable with Improvements"),
    (59.9, "Research Only"), (0, "Research Only"),
])
def test_band_boundaries(total, expected):
    assert rubric.band(total) == expected


# ── exclusion rather than zero ───────────────────────────────────────────────
def test_cpu_only_run_excludes_gpu_utilisation_instead_of_scoring_zero():
    """Scoring an unmeasurable dimension zero would report the model as worse than it
    is — the opposite of useful."""
    s = rubric.score_readiness(_evidence(
        resources={"rss_mb": {"max": 100.0}, "cuda_peak_mb": {"max": None},
                   "gpu_util_percent": None, "gpu_available": False},
    ))
    assert s["dimensions"]["gpu_utilisation"]["measured"] is False
    assert s["dimensions"]["gpu_utilisation"]["points"] is None
    assert "gpu_utilisation" in s["excluded_dimensions"]
    assert s["renormalised"] is True
    assert s["available_weight"] == 100 - config.READINESS_WEIGHTS["gpu_utilisation"]
    # everything else was perfect, so the renormalised total is still 100
    assert s["total"] == 100.0
    assert "could not be measured" in s["basis_note"]


def test_absent_confidence_excludes_calibration_with_the_reason():
    s = rubric.score_readiness(_evidence(
        confidence={"available": False, "reason": "every utterance returned 0.000"},
    ))
    d = s["dimensions"]["confidence_calibration"]
    assert d["measured"] is False
    assert "0.000" in d["justification"]
    assert "confidence_calibration" in s["excluded_dimensions"]


def test_single_condition_excludes_robustness():
    s = rubric.score_readiness(_evidence(
        robustness={"baseline_wer": 0.1, "worst_relative_increase": None},
    ))
    assert s["dimensions"]["robustness"]["measured"] is False
    assert "one acoustic condition" in s["dimensions"]["robustness"]["justification"]


def test_single_language_excludes_coverage():
    s = rubric.score_readiness(_evidence(languages={"or": {"mean_wer": 0.1}}))
    assert s["dimensions"]["language_coverage"]["measured"] is False


def test_nothing_measurable_scores_zero_without_crashing():
    s = rubric.score_readiness({})
    assert s["total"] == 0.0
    assert len(s["excluded_dimensions"]) == len(config.READINESS_WEIGHTS)


# ── individual dimension behaviour ───────────────────────────────────────────
def test_accuracy_weights_real_speech_above_synthetic():
    """Track B is the deployment reality, so it must dominate."""
    b_good = rubric.score_readiness(_evidence(
        accuracy={"A": {"mean_wer": 0.4}, "B": {"mean_wer": 0.0}}))
    a_good = rubric.score_readiness(_evidence(
        accuracy={"A": {"mean_wer": 0.0}, "B": {"mean_wer": 0.4}}))
    assert (b_good["dimensions"]["recognition_accuracy"]["points"]
            > a_good["dimensions"]["recognition_accuracy"]["points"])


def test_robustness_scores_degradation_not_the_clean_baseline():
    """Two models with identical clean WER but different degradation must differ."""
    steady = rubric.score_readiness(_evidence(
        robustness={"baseline_wer": 0.10, "worst_wer": 0.12,
                    "worst_condition": "echo", "worst_relative_increase": 0.2}))
    fragile = rubric.score_readiness(_evidence(
        robustness={"baseline_wer": 0.10, "worst_wer": 0.30,
                    "worst_condition": "echo", "worst_relative_increase": 2.0}))
    assert (steady["dimensions"]["robustness"]["points"]
            > fragile["dimensions"]["robustness"]["points"])
    assert fragile["dimensions"]["robustness"]["points"] == 0.0


def test_language_coverage_scores_spread_not_mean():
    """Same mean WER, different spread — the uneven model must score worse."""
    even = rubric.score_readiness(_evidence(
        languages={"or": {"mean_wer": 0.20}, "as": {"mean_wer": 0.20}}))
    uneven = rubric.score_readiness(_evidence(
        languages={"or": {"mean_wer": 0.05}, "as": {"mean_wer": 0.35}}))
    assert (even["dimensions"]["language_coverage"]["points"]
            > uneven["dimensions"]["language_coverage"]["points"])


def test_latency_tail_is_penalised_even_when_the_median_passes():
    clean = rubric.score_readiness(_evidence(
        latency={"rtf": {"median": 0.2, "p95": 0.3}}))
    tailed = rubric.score_readiness(_evidence(
        latency={"rtf": {"median": 0.2, "p95": 1.8}}))
    assert (clean["dimensions"]["latency"]["points"]
            > tailed["dimensions"]["latency"]["points"])
    assert "tail" in tailed["dimensions"]["latency"]["justification"]


def test_non_discriminating_confidence_is_heavily_penalised():
    """Perfectly calibrated but useless for ranking is still a failure."""
    good = rubric.score_readiness(_evidence())
    useless = rubric.score_readiness(_evidence(
        confidence={"available": True, "ece": 0.0, "strength": "none", "gap": 0.0}))
    assert (useless["dimensions"]["confidence_calibration"]["points"]
            < good["dimensions"]["confidence_calibration"]["points"])
    assert "separate" in useless["dimensions"]["confidence_calibration"]["justification"]


def test_memory_scores_the_worse_of_ram_and_vram():
    s = rubric.score_readiness(_evidence(
        resources={"rss_mb": {"max": 100.0},
                   "cuda_peak_mb": {"max": config.VRAM_BUDGET_MB},
                   "gpu_util_percent": {"mean": 90.0}, "gpu_available": True}))
    assert s["dimensions"]["memory_usage"]["points"] == 0.0


def test_low_gpu_utilisation_with_slow_inference_names_the_bottleneck():
    s = rubric.score_readiness(_evidence(
        latency={"rtf": {"median": 0.9, "p95": 1.0}},
        resources={"rss_mb": {"max": 100.0}, "cuda_peak_mb": {"max": 100.0},
                   "gpu_util_percent": {"mean": 15.0}, "gpu_available": True}))
    assert "bottleneck" in s["dimensions"]["gpu_utilisation"]["justification"]


# ── findings ─────────────────────────────────────────────────────────────────
def test_clean_run_produces_no_findings():
    ev = _evidence()
    assert rubric.derive_findings(ev, rubric.score_readiness(ev)) == []


def test_findings_are_numbered_and_severity_sorted():
    ev = _evidence(
        confidence={"available": False, "reason": "constant 0.0"},
        failure_modes={"catastrophic_rate": 0.2, "breakdown": {"empty": 5}},
        latency={"rtf": {"median": 0.2, "p95": 1.5}, "bottleneck": "model_loading",
                 "model_load_sec": 30.0, "inference_total_sec": 5.0},
    )
    findings = rubric.derive_findings(ev, rubric.score_readiness(ev))
    assert [f["id"] for f in findings] == [f"F-{i:02d}" for i in range(1, len(findings) + 1)]
    order = [rubric.SEVERITY_ORDER[f["severity"]] for f in findings]
    assert order == sorted(order)


def test_every_finding_cites_evidence_and_recommends_an_action():
    ev = _evidence(
        confidence={"available": True, "ece": 0.4, "strength": "none", "gap": 0.01,
                    "overconfident": True, "high_confidence_failure_rate": 0.2,
                    "mean_confidence_correct": 0.8, "mean_confidence_incorrect": 0.79},
        robustness={"baseline_wer": 0.1, "worst_wer": 0.5,
                    "worst_condition": "telephone", "worst_relative_increase": 4.0},
    )
    findings = rubric.derive_findings(ev, rubric.score_readiness(ev))
    assert findings
    for f in findings:
        assert f["evidence"] and len(f["evidence"]) > 10
        assert f["recommendation"] and len(f["recommendation"]) > 20
        assert f["area"] and f["severity"] in rubric.SEVERITY_ORDER


def test_missing_confidence_is_the_highest_value_finding():
    ev = _evidence(confidence={"available": False, "reason": "no score field"})
    findings = rubric.derive_findings(ev, rubric.score_readiness(ev))
    conf = [f for f in findings if f["area"] == "Confidence"]
    assert conf and conf[0]["severity"] == "High"
    assert "review" in conf[0]["recommendation"].lower()


def test_language_gap_finding_names_both_languages():
    ev = _evidence(languages={"or": {"mean_wer": 0.08}, "as": {"mean_wer": 0.42}})
    findings = rubric.derive_findings(ev, rubric.score_readiness(ev))
    gap = [f for f in findings if f["area"] == "Language coverage"]
    assert gap
    assert "Assamese" in gap[0]["evidence"] and "Odia" in gap[0]["evidence"]


def test_loading_bottleneck_recommends_a_serving_pattern_not_kernel_work():
    ev = _evidence(latency={"rtf": {"median": 0.2, "p95": 0.3},
                            "bottleneck": "model_loading",
                            "model_load_sec": 40.0, "inference_total_sec": 3.0})
    findings = rubric.derive_findings(ev, rubric.score_readiness(ev))
    lat = [f for f in findings if f["area"] == "Latency"]
    assert lat and "warm" in lat[0]["recommendation"]


def test_excluded_dimensions_are_reported_as_our_gap_not_a_model_defect():
    ev = _evidence(resources={"rss_mb": {"max": 100.0}, "gpu_available": False,
                              "gpu_util_percent": None, "cuda_peak_mb": {"max": None}})
    findings = rubric.derive_findings(ev, rubric.score_readiness(ev))
    cov = [f for f in findings if f["area"] == "Evaluation coverage"]
    assert cov and cov[0]["severity"] == "N/A"
    assert "not a model defect" in cov[0]["recommendation"]


def test_category_verdicts():
    assert rubric.category_verdict(1.0) == "Pass"
    assert rubric.category_verdict(config.CATEGORY_PARTIAL) == "Partial"
    assert rubric.category_verdict(0.0) == "Fail"
    assert rubric.category_verdict(None) == "n/a"


def test_weakly_discriminating_confidence_is_penalised_but_less_than_useless():
    """A gap in the right direction but too narrow to act on sits between the two."""
    strong = rubric.score_readiness(_evidence())
    weak = rubric.score_readiness(_evidence(
        confidence={"available": True, "ece": 0.0, "strength": "weak", "gap": 0.08}))
    useless = rubric.score_readiness(_evidence(
        confidence={"available": True, "ece": 0.0, "strength": "none", "gap": 0.0}))
    s_pts = strong["dimensions"]["confidence_calibration"]["points"]
    w_pts = weak["dimensions"]["confidence_calibration"]["points"]
    u_pts = useless["dimensions"]["confidence_calibration"]["points"]
    assert s_pts > w_pts > u_pts
    assert "too narrow" in weak["dimensions"]["confidence_calibration"]["justification"]


# ── memory attribution ───────────────────────────────────────────────────────
def test_memory_is_excluded_when_several_models_share_the_process():
    """Resident-set size is process-wide. A run holding three models reported 14,176 /
    14,179 / 14,507 MB for a 900 MB, a 1.7 GB and a 2 B-parameter model — the same total
    three times. Charging that to one model would score it as a 14 GB model."""
    ev = {"resources": {"rss_mb": {"max": 14176.0}, "cuda_peak_mb": {"max": None},
                        "rss_attributable": False, "models_resident": 3}}
    frac, note = rubric._score_memory(ev)
    assert frac is None
    assert "could not be attributed" in note
    assert "3 models were resident" in note


def test_memory_is_scored_when_one_model_owns_the_process():
    ev = {"resources": {"rss_mb": {"max": 1500.0}, "cuda_peak_mb": {"max": None},
                        "rss_attributable": True, "models_resident": 1}}
    frac, note = rubric._score_memory(ev)
    assert frac is not None and frac > 0
    assert "MB budget" in note


def test_vram_still_scores_when_rss_cannot_be_attributed():
    """A per-process VRAM peak is attributable even when RSS is not, so the dimension
    should survive on the GPU figure rather than being dropped."""
    ev = {"resources": {"rss_mb": {"max": 14176.0}, "cuda_peak_mb": {"max": 2000.0},
                        "rss_attributable": False, "models_resident": 3}}
    frac, note = rubric._score_memory(ev)
    assert frac is not None
    assert "VRAM" in note


def test_the_band_agrees_with_the_printed_score_at_a_boundary():
    """59.6 prints as "60/100"; banding the unrounded value labelled it Research Only
    beside a legend saying 60-79 is Suitable with Improvements."""
    assert rubric.band(round(59.6)) == rubric.band(60)
    assert rubric.band(round(79.5)) == rubric.band(80)

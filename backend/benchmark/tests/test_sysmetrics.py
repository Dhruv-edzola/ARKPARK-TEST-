"""Offline tests for the latency/resource instrumentation.

No GPU and no pynvml on the dev machine, so the tests also pin down the *degraded*
behaviour: an unmeasured quantity must report None, never 0, because a zero would
read as "the GPU was idle" rather than "we did not measure it".
"""

import time

import pytest

from benchmark import config, sysmetrics

KEY = "sravaani"


@pytest.fixture(autouse=True)
def _fresh():
    sysmetrics.reset()
    yield
    sysmetrics.reset()


def _run(n=8, decoder="tdt", sleep=0.005, duration=5.0):
    rows = []
    for i in range(n):
        with sysmetrics.measure(KEY, decoder) as m:
            time.sleep(sleep)
        rows.append({
            "id": i, "audio_duration_sec": duration,
            "models": {KEY: {"asr_sec": m["inference_sec"], "resources": m}},
        })
    return rows


# ── cold vs warm ─────────────────────────────────────────────────────────────
def test_only_the_first_call_per_pair_is_cold():
    """Averaging the first call into the mean would inflate every latency figure —
    lazy CUDA context creation and kernel autotuning all land on it."""
    rows = _run(6)
    flags = [r["models"][KEY]["resources"]["cold"] for r in rows]
    assert flags == [True] + [False] * 5


def test_each_decoder_gets_its_own_cold_call():
    a = _run(3, decoder="tdt")
    b = _run(3, decoder="ctc")
    assert a[0]["models"][KEY]["resources"]["cold"] is True
    assert b[0]["models"][KEY]["resources"]["cold"] is True


def test_cold_is_excluded_from_warm_statistics():
    rows = _run(6)
    s = sysmetrics.summarise(rows, KEY)
    assert s["latency"]["n"] == 6          # everything
    assert s["warm_latency"]["n"] == 5     # minus the cold call
    assert s["cold_latency_sec"] is not None


def test_reset_clears_cold_state():
    _run(2)
    sysmetrics.reset()
    assert _run(2)[0]["models"][KEY]["resources"]["cold"] is True


# ── the full statistics block ────────────────────────────────────────────────
def test_every_requested_latency_measure_is_present():
    s = sysmetrics.summarise(_run(10), KEY)
    for field in ("mean", "median", "p90", "p95", "min", "max", "n"):
        assert s["latency"][field] is not None, field
    assert s["latency"]["min"] <= s["latency"]["median"] <= s["latency"]["max"]
    assert s["latency"]["p90"] <= s["latency"]["p95"] <= s["latency"]["max"]


def test_percentiles_name_a_real_observation():
    """Nearest-rank, not interpolated — so a reported p95 is a measurement that
    actually happened."""
    vals = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert sysmetrics._pctl(vals, 0.95) in vals
    assert sysmetrics._pctl(vals, 0.5) in vals
    assert sysmetrics._pctl([], 0.95) is None


def test_real_time_factor_uses_audio_duration():
    rows = _run(5, sleep=0.01, duration=2.0)
    s = sysmetrics.summarise(rows, KEY)
    assert s["rtf"]["median"] == pytest.approx(
        s["latency"]["median"] / 2.0, rel=0.3
    )
    assert s["audio_seconds_processed"] == pytest.approx(10.0)


def test_throughput_is_reported_both_ways():
    s = sysmetrics.summarise(_run(6), KEY)
    assert s["throughput_utt_per_min"] > 0
    assert s["throughput_audio_x_realtime"] > 0


# ── bottleneck attribution ───────────────────────────────────────────────────
def test_loading_dominated_run_is_attributed_to_loading():
    """The number that tells an engineer what to fix: if loading dominates, the
    action is process reuse, not kernel optimisation."""
    sysmetrics.record_load(KEY, 30.0)
    s = sysmetrics.summarise(_run(4, sleep=0.002), KEY)
    assert s["bottleneck"] == "model_loading"
    assert s["model_load_sec"] == 30.0
    assert s["load_amortised_per_utterance_sec"] == pytest.approx(30.0 / 4, rel=0.01)


def test_inference_dominated_run_is_attributed_to_inference():
    sysmetrics.record_load(KEY, 0.001)
    s = sysmetrics.summarise(_run(6, sleep=0.01), KEY)
    assert s["bottleneck"] == "inference"


def test_bottleneck_is_none_without_a_load_measurement():
    s = sysmetrics.summarise(_run(3), KEY)
    assert s["bottleneck"] is None
    assert s["model_load_sec"] is None


def test_load_times_are_recorded_per_model():
    sysmetrics.record_load("a", 1.5)
    sysmetrics.record_load("b", 2.5)
    assert sysmetrics.load_times() == {"a": 1.5, "b": 2.5}


# ── graceful degradation ─────────────────────────────────────────────────────
def test_unmeasured_gpu_is_none_not_zero():
    """A zero would read as 'the GPU was idle'."""
    rows = _run(4)
    res = rows[0]["models"][KEY]["resources"]
    if not res["gpu_available"]:
        assert res["gpu_util_mean"] is None
        assert res["gpu_util_peak"] is None
        assert sysmetrics.summarise(rows, KEY)["gpu_util_percent"] is None


def test_memory_is_measured():
    res = _run(2)[0]["models"][KEY]["resources"]
    assert res["rss_after_mb"] and res["rss_after_mb"] > 0


def test_summarise_on_no_usable_rows():
    s = sysmetrics.summarise([{"id": 0, "error": "boom"}], KEY)
    assert s["latency"]["n"] == 0
    assert s["latency"]["median"] is None
    assert s["throughput_utt_per_min"] is None


def test_summarise_falls_back_to_asr_sec_without_resources():
    """--report-only over rows written before instrumentation existed."""
    rows = [{"id": i, "audio_duration_sec": 4.0,
             "models": {KEY: {"asr_sec": 0.5}}} for i in range(4)]
    s = sysmetrics.summarise(rows, KEY)
    assert s["latency"]["n"] == 4
    assert s["rtf"]["median"] == pytest.approx(0.125)


def test_summarise_filters_by_decoder():
    rows = _run(4, decoder="tdt") + _run(4, decoder="ctc")
    assert sysmetrics.summarise(rows, KEY, decoder="tdt")["latency"]["n"] == 4
    assert sysmetrics.summarise(rows, KEY, decoder="ctc")["latency"]["n"] == 4
    assert sysmetrics.summarise(rows, KEY)["latency"]["n"] == 8


def test_budgets_are_carried_through_for_scoring():
    s = sysmetrics.summarise(_run(2), KEY)
    assert s["memory_budget_mb"] == config.MEMORY_BUDGET_MB
    assert s["vram_budget_mb"] == config.VRAM_BUDGET_MB


# ── environment capture ──────────────────────────────────────────────────────
def test_environment_captures_what_the_appendix_needs():
    """probe_torch=False so the offline suite stays torch-free; a real run has
    torch resident already because the models load first."""
    env = sysmetrics.environment(probe_torch=False)
    for field in ("python", "platform", "cpu_count_logical", "torch",
                  "cuda_available", "asr_device_setting"):
        assert field in env
    assert env["python"] and env["platform"]
    assert env["torch"] is None          # not probed, so reported as unknown
    assert env["sacrebleu"] is not None  # cheap imports are still captured


def test_measure_records_even_when_the_body_raises():
    """A crashed inference must still leave a timing behind for triage."""
    with pytest.raises(RuntimeError):
        with sysmetrics.measure(KEY, "tdt") as m:
            raise RuntimeError("inference exploded")
    assert m["inference_sec"] >= 0
    assert m["model"] == KEY

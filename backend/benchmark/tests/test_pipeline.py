"""Offline coverage for the two-track orchestration.

Every boundary — IndicTrans2, IndicF5, the ASR model, and the backend audio helpers — is
stubbed, so this runs with no keys, no network, no GPU, and never imports torch.
"""

import sys
import types

import numpy as np
import pytest

from benchmark import asr, augment, config, indictrans2, pipeline, sysmetrics, tts

KEY = config.SUBJECT_KEYS[0]
REFERENCE = "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି ଏବଂ ସେଠାରେ 20 ମିନିଟ୍ ରହିବି"
SR = 16000


def _tone(seconds=0.4):
    t = np.arange(int(seconds * SR)) / SR
    return (0.5 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)


@pytest.fixture
def stub(monkeypatch, tmp_path):
    """Install fakes for every boundary the pipeline crosses."""
    calls = {"transcribe": [], "tts": 0, "reference": 0}

    # Synthesis is cached on disk per (text, language). Without redirecting the cache the
    # suite would write into the repo's real data/cache/tts and — worse — one test's
    # cached audio would satisfy the next test's synthesis, making call counts meaningless.
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")

    def _to_indic(text, lang):
        calls["reference"] += 1
        return REFERENCE, 0.4
    monkeypatch.setattr(indictrans2, "to_indic", _to_indic)

    def _synth(text, lang):
        calls["tts"] += 1
        calls.setdefault("spoken", []).append(text)
        return augment.wav_bytes(_tone(), SR), 1.5
    monkeypatch.setattr(tts, "synthesize", _synth)

    def _transcribe(wav_path, lang, key, decoder):
        calls["transcribe"].append((lang, key, decoder))
        text = REFERENCE if decoder == "tdt" else "ମୁଁ କାଲି ଅଫିସ୍"
        return text, 0.8, 0.5
    monkeypatch.setattr(asr, "transcribe", _transcribe)
    monkeypatch.setattr(asr, "is_local", lambda k: True)

    # Patch the attribute on the real module rather than swapping the module in
    # sys.modules: `from . import sravaani` resolves the package attribute, so a
    # sys.modules substitution silently misses AND leaks into later tests.
    from benchmark import sravaani as _srv
    monkeypatch.setattr(_srv, "available_decoders", lambda: ["tdt", "ctc"])
    calls["srv"] = _srv

    fake_audio = types.ModuleType("audio_utils")
    fake_audio.make_temp_path = lambda suffix=".wav": str(tmp_path / f"tmp{suffix}")
    fake_model = types.ModuleType("model")

    def _preprocess(src, dst):
        import shutil
        shutil.copyfile(src, dst)
        return 4.0
    fake_model.preprocess_audio = _preprocess
    monkeypatch.setitem(sys.modules, "audio_utils", fake_audio)
    monkeypatch.setitem(sys.modules, "model", fake_model)

    sysmetrics.reset()
    return calls


def _record():
    return {"id": 7, "english": "I will reach home in 20 minutes.",
            "categories": ["has_number"], "domain": "conversation",
            "stressors": ["numbers"]}


# ── Track A ──────────────────────────────────────────────────────────────────
def test_controlled_row_shape(stub, tmp_path):
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "audio", [KEY],
                                      decoders=["tdt"])
    assert row["track"] == "A"
    assert row["condition"] == "clean"
    assert row["language"] == "or"
    assert row["reference"] == REFERENCE
    assert row["domain"] == "conversation"
    assert row["stressors"] == ["numbers"]
    assert row["audio_duration_sec"] == 4.0
    entry = row["models"][KEY]
    assert set(entry) >= {"text", "confidence", "wer", "cer", "asr_sec", "resources",
                          "word_accuracy", "script_accuracy", "exact_match"}
    assert entry["wer"] == 0.0                  # tdt stub returns the reference


def test_audio_is_written_under_its_condition(stub, tmp_path):
    audio = tmp_path / "audio"
    row = pipeline.run_one_controlled(_record(), "or", audio, [KEY],
                                      decoders=["tdt"], condition="noise_10db")
    assert (audio / "noise_10db" / "0007.wav").exists()
    assert row["audio_path"] == "audio/noise_10db/0007.wav"


def test_every_condition_runs_and_records_what_it_did(stub, tmp_path):
    for cond in ("clean", "noise_10db", "telephone", "fast_1_25x", "echo", "clipped"):
        row = pipeline.run_one_controlled(_record(), "or", tmp_path / cond, [KEY],
                                          decoders=["tdt"], condition=cond)
        assert row["condition"] == cond
        info = row["condition_info"]
        assert info["condition"] == cond
        assert info["duration_sec"] > 0
        if cond.startswith("noise"):
            assert info["measured_snr_db"] == pytest.approx(
                info["requested_snr_db"], abs=1.0)


def test_interruption_condition_synthesizes_a_second_voice(stub, tmp_path):
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt"], condition="interruption",
                                      interrupter_text="ଅନ୍ୟ ବକ୍ତା କଥା କହୁଛନ୍ତି")
    assert row["condition_info"]["kind"] == "overlay"
    assert stub["tts"] == 2                     # the utterance plus the interrupter


@pytest.mark.parametrize("interrupter", [None, "", f"  {REFERENCE}  "])
def test_overlay_without_a_distinct_second_utterance_raises(stub, tmp_path, interrupter):
    """Mixing a recording with itself is not an overlapping speaker. Before this check the
    runner passed None and the condition silently overlaid the sentence on itself, while
    the report scored it as competing speech."""
    with pytest.raises(ValueError, match="distinct interrupter"):
        pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                    decoders=["tdt"], condition="interruption",
                                    interrupter_text=interrupter)


def test_disfluency_changes_the_spoken_text_not_the_reference(stub, tmp_path):
    """A filler is something a speaker produces; a good ASR should not transcribe it as
    content, so the reference must stay clean or the test would be meaningless."""
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt"], disfluency="hesitation")
    assert row["reference"] == REFERENCE
    assert row["spoken_text"] and row["spoken_text"] != REFERENCE
    assert row["disfluency"] == "hesitation"
    assert stub["spoken"][0] != REFERENCE


def test_all_latency_stages_recorded(stub, tmp_path):
    lat = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt"])["latency"]
    assert set(lat) == {"reference_sec", "tts_sec", "tts_synthesis_sec", "tts_cached",
                        "augment_sec", "preprocess_sec", "gpu_wait_sec", "total_sec"}
    assert lat["reference_sec"] == 0.4 and lat["tts_sec"] == 1.5
    assert lat["tts_synthesis_sec"] == 1.5 and lat["tts_cached"] is False
    assert lat["gpu_wait_sec"] >= 0


def test_resources_are_captured_per_inference(stub, tmp_path):
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt"])
    res = row["models"][KEY]["resources"]
    # A stubbed call finishes faster than the 4-decimal rounding can express, so this
    # asserts the field was measured rather than asserting a magnitude.
    assert isinstance(res["inference_sec"], float) and res["inference_sec"] >= 0
    assert res["decoder"] == "tdt"
    assert "cold" in res and "rss_after_mb" in res


# ── decoders ─────────────────────────────────────────────────────────────────
def test_two_decoders_produce_two_labelled_series(stub, tmp_path):
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt", "ctc"])
    assert set(row["models"]) == {f"{KEY}:tdt", f"{KEY}:ctc"}
    assert row["models"][f"{KEY}:tdt"]["wer"] == 0.0
    assert row["models"][f"{KEY}:ctc"]["wer"] > 0.0
    assert [c[2] for c in stub["transcribe"]] == ["tdt", "ctc"]


def test_single_decoder_uses_the_plain_model_key(stub, tmp_path):
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt"])
    assert set(row["models"]) == {KEY}


def test_unavailable_decoder_is_skipped_not_duplicated(stub, monkeypatch, tmp_path):
    """If the wrapper only exposes one decode path, asking for two must not produce two
    identical columns masquerading as a comparison."""
    monkeypatch.setattr(stub["srv"], "available_decoders", lambda: ["default"])
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                      decoders=["tdt", "ctc"])
    assert set(row["models"]) == {KEY}
    assert [c[2] for c in stub["transcribe"]] == ["default"]


# ── Track B ──────────────────────────────────────────────────────────────────
def _real_record(tmp_path):
    p = tmp_path / "real.wav"
    augment.save_wav(str(p), _tone(0.6), SR)
    return {"id": 3, "source_index": 812, "language": "as", "track": "B",
            "reference": REFERENCE, "audio_path": str(p),
            "audio_duration_sec": 0.6, "district": "Kamrup",
            "state": "Assam", "speaker_gender": "female"}


def test_real_row_shape(stub, tmp_path):
    row = pipeline.run_one_real(_real_record(tmp_path), "as", [KEY], decoders=["tdt"])
    assert row["track"] == "B"
    assert row["condition"] == "real"
    assert row["reference"] == REFERENCE
    assert row["english"] is None
    assert row["domain"] == "field_recording"
    assert row["models"][KEY]["wer"] == 0.0


def test_real_track_skips_reference_generation_and_synthesis(stub, tmp_path):
    """The human transcript IS the reference; synthesizing would be nonsense."""
    pipeline.run_one_real(_real_record(tmp_path), "as", [KEY], decoders=["tdt"])
    assert stub["reference"] == 0
    assert stub["tts"] == 0


def test_real_track_preserves_speaker_metadata(stub, tmp_path):
    """district/state/gender are the only basis for the accent analysis in section 8."""
    row = pipeline.run_one_real(_real_record(tmp_path), "as", [KEY], decoders=["tdt"])
    assert row["district"] == "Kamrup"
    assert row["state"] == "Assam"
    assert row["speaker_gender"] == "female"
    assert row["source_index"] == 812


def test_real_track_latency_has_no_synthesis_stages(stub, tmp_path):
    lat = pipeline.run_one_real(_real_record(tmp_path), "as", [KEY],
                                decoders=["tdt"])["latency"]
    assert set(lat) == {"preprocess_sec", "gpu_wait_sec", "total_sec"}


# ── failure handling ─────────────────────────────────────────────────────────
def test_temp_file_is_cleaned_up_when_asr_fails(stub, monkeypatch, tmp_path):
    def _boom(*_a, **_k):
        raise RuntimeError("ASR exploded")
    monkeypatch.setattr(asr, "transcribe", _boom)
    with pytest.raises(RuntimeError, match="exploded"):
        pipeline.run_one_controlled(_record(), "or", tmp_path / "a", [KEY],
                                    decoders=["tdt"])
    assert not (tmp_path / "tmp.wav").exists()


def test_runs_for_every_configured_language(stub, tmp_path):
    for lang in config.LANGUAGES:
        row = pipeline.run_one_controlled(_record(), lang, tmp_path / lang, [KEY],
                                          decoders=["tdt"])
        assert row["language"] == lang


# ── registry ─────────────────────────────────────────────────────────────────
def test_the_three_artpark_subjects_are_the_defaults():
    assert config.DEFAULT_MODELS == config.SUBJECT_KEYS
    assert len(config.SUBJECT_KEYS) == 3
    for key in config.SUBJECT_KEYS:
        assert config.MODELS[key]["repo"] == config.subject_cfg(key)["repo"]


def test_only_the_multilingual_subject_serves_assamese():
    """No ARTPARK FastConformer or Whisper fine-tune exists for Assamese, so the
    coverage matrix is deliberately sparse."""
    assert config.models_for("or", config.SUBJECT_KEYS) == config.SUBJECT_KEYS
    assert config.models_for("as", config.SUBJECT_KEYS) == ["sravaani"]


def test_odia_only_models_are_excluded_from_assamese():
    """The guard that keeps a sparse matrix from crashing mid-run."""
    every = list(config.MODELS)
    for key in ("vaani_odia", "whisper_odia"):
        assert key in config.models_for("or", every)
        assert key not in config.models_for("as", every)


def test_readiness_weights_sum_to_100():
    assert sum(config.READINESS_WEIGHTS.values()) == 100
    assert {k for k, _ in config.READINESS_CRITERIA} == set(config.READINESS_WEIGHTS)


def test_every_condition_has_an_implementation():
    x = _tone(0.2)
    for name in config.CONDITIONS:
        out, _info = augment.apply_condition(name, x, SR, utterance_id=1, other=x)
        assert len(out) > 0, name


# ── synthesis caching: a correctness guarantee, not just a speed-up ──────────
# Measured 2026-07-30: IndicF5 given identical text twice returned waveforms of equal
# length whose samples differed by up to 1.108 (full scale) — it is diffusion-based with
# no seed exposed. Track A degrades the SAME sentence under every condition, so without a
# cache each condition would start from a different rendering and the degradation slope
# §9 scores would absorb the synthesizer's variance.
def test_synthesis_is_cached_per_text_and_language(tmp_path, monkeypatch):
    from benchmark import config as cfg
    from benchmark import tts

    monkeypatch.setattr(cfg, "CACHE_DIR", tmp_path)
    calls = []

    def _fake_synthesize(text, lang):
        calls.append((text, lang))
        return b"RIFFfake-wav-bytes", 12.5

    monkeypatch.setattr(tts, "synthesize", _fake_synthesize)

    first, secs1, cached1 = tts.synthesize_cached("ଏଇଟା", "or")
    second, secs2, cached2 = tts.synthesize_cached("ଏଇଟା", "or")

    assert len(calls) == 1, "the second call must not re-synthesize"
    assert first == second, "every condition must degrade identical audio"
    assert cached1 is False and cached2 is True
    # The replayed timing stays the real synthesis measurement, not a file-read time.
    assert secs1 == 12.5 and secs2 == 12.5


def test_cache_key_separates_languages_and_texts(tmp_path, monkeypatch):
    from benchmark import config as cfg
    from benchmark import tts

    monkeypatch.setattr(cfg, "CACHE_DIR", tmp_path)
    seen = []
    monkeypatch.setattr(tts, "synthesize",
                        lambda t, l: (seen.append((t, l)) or f"{t}|{l}".encode(), 1.0))

    a, _s, _c = tts.synthesize_cached("ଏଇଟା", "or")
    b, _s, _c = tts.synthesize_cached("ଏଇଟା", "as")     # same text, other language
    c, _s, _c = tts.synthesize_cached("ଅନ୍ୟ", "or")     # other text, same language
    assert len({a, b, c}) == 3
    assert len(seen) == 3


# ── decoder resolution: ask every engine, assume for none ────────────────────
# The default --decoders is "tdt,ctc". Engines that ignore the argument were run once per
# requested decoder, storing identical text as model:tdt and model:ctc — double the cost,
# and two series the report would present as a decoder comparison that never happened.
def test_an_engine_that_ignores_the_decoder_is_run_once(stub, tmp_path, monkeypatch):
    from benchmark import config as cfg

    monkeypatch.setitem(cfg.MODELS, "fake_single", {
        "label": "Single-path model", "short": "Single", "engine": "whisper",
        "repo": "x/y", "languages": ["or"], "colour": "#000", "colour_dark": "#000",
        "note": "",
    })
    row = pipeline.run_one_controlled(_record(), "or", tmp_path / "a", ["fake_single"],
                                      decoders=["tdt", "ctc"])
    keys = list(row["models"])
    assert keys == ["fake_single"], keys
    assert len(stub["transcribe"]) == 1


def test_available_decoders_is_reported_per_engine():
    assert asr.available_decoders("whisper_odia") == ["default"]
    assert asr.available_decoders("vaani_odia") == ["default"]
    # IndicConformer's remote code does honour a decoder id, so it keeps the full list.
    assert asr.available_decoders("indicconformer") == config.DEFAULT_DECODERS


def test_sravaani_decoders_come_from_its_probe(stub, monkeypatch):
    monkeypatch.setattr(stub["srv"], "available_decoders", lambda: ["default"])
    assert asr.available_decoders("sravaani") == ["default"]


def test_cached_row_reports_no_synthesis_time_but_keeps_the_cost(stub, tmp_path):
    """total_sec came out below tts_sec on cache hits, because the replayed synthesis
    time was not time that row spent."""
    args = (_record(), "or", tmp_path / "a", [KEY])
    first = pipeline.run_one_controlled(*args, decoders=["tdt"], condition="clean")
    second = pipeline.run_one_controlled(*args, decoders=["tdt"], condition="noise_10db")
    assert first["latency"]["tts_cached"] is False
    assert second["latency"]["tts_cached"] is True
    assert second["latency"]["tts_sec"] == 0.0
    assert second["latency"]["tts_synthesis_sec"] == first["latency"]["tts_synthesis_sec"]
    assert second["latency"]["total_sec"] >= second["latency"]["tts_sec"]

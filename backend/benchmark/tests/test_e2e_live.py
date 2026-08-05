"""
Live end-to-end verification against the real models. Skipped unless credentials are
present. Run explicitly:

    python -m pytest benchmark/tests -m live -v

This downloads and loads several GB, so it is slow (minutes on first run). Defaults to
Odia, which is the one language all three subjects serve; override with
BENCH_LIVE_LANGS=or,as and BENCH_LIVE_MODELS to narrow the model set.

`whisper_odia` is the only ungated subject, so `BENCH_LIVE_MODELS=whisper_odia` is the
cheapest useful live check when the gated repos are not yet accessible — though Track A
still needs IndicF5 and Track B still needs the Vaani corpus, both of which are gated.
"""

import os

import pytest

from benchmark import config, dataset, pipeline, provenance, report

pytestmark = pytest.mark.live

_LANGS = [l.strip() for l in os.getenv("BENCH_LIVE_LANGS", "or").split(",") if l.strip()]
_MODELS = [m.strip() for m in
           os.getenv("BENCH_LIVE_MODELS", ",".join(config.DEFAULT_MODELS)).split(",")
           if m.strip()]

_NEEDS_TOKEN = any(config.SUBJECT_MODELS.get(m, {}).get("gated") for m in _MODELS)
_SKIP = _NEEDS_TOKEN and not config.has_hf_token()


@pytest.mark.skipif(_SKIP, reason="HF_TOKEN not set and a gated model was requested")
@pytest.mark.parametrize("lang", _LANGS)
def test_controlled_track_end_to_end(lang, tmp_path):
    """Track A: translate, synthesize, transcribe with every model that serves ``lang``."""
    models = config.models_for(lang, _MODELS)
    if not models:
        pytest.skip(f"no requested model is published for {config.lang_name(lang)}")

    records = dataset.sample(2, seed=1, language=lang)
    audio_dir = tmp_path / lang / "audio"

    rows = []
    for rec in records:
        row = pipeline.run_one_controlled(rec, lang, audio_dir, models,
                                          decoders=config.DEFAULT_DECODERS)
        rows.append(row)

        assert row["reference"].strip()
        assert row["language"] == lang and row["track"] == "A"
        assert row["audio_duration_sec"] > 0

        for key, entry in row["models"].items():
            assert entry["text"].strip(), f"{key} returned an empty transcript"
            assert entry["wer"] >= 0 and entry["cer"] >= 0
            assert entry["asr_sec"] > 0
            # Confidence may legitimately be None for a model that exposes none — that is
            # a finding, not a failure, and the report says so.
            if entry["confidence"] is not None:
                assert 0.0 <= entry["confidence"] <= 1.0

        for stage in ("reference_sec", "tts_sec", "preprocess_sec", "total_sec"):
            assert row["latency"][stage] > 0, f"{stage} was not measured"

    # Evidence, provenance and the report all build from these rows.
    all_ev = report.build_all(rows, models)
    prov = provenance.build(rows, model_keys=models, langs=[lang], run_id="livetest")
    assert prov["any_measured"] is True
    for m in all_ev["models"]:
        assert provenance.is_measured(prov, m, lang, "A")
        assert 0 <= all_ev["scores"][m]["total"] <= 100


@pytest.mark.skipif(not config.has_hf_token(), reason="HF_TOKEN not set")
@pytest.mark.parametrize("lang", _LANGS)
def test_real_track_end_to_end(lang, tmp_path):
    """Track B: real field audio from the official test split."""
    from benchmark import realdata

    models = config.models_for(lang, _MODELS)
    if not models:
        pytest.skip(f"no requested model is published for {config.lang_name(lang)}")

    recs = realdata.sample_real(lang, n=2, seed=1)
    assert recs, "no real utterances were returned"

    for rec in recs:
        row = pipeline.run_one_real(rec, lang, models,
                                    decoders=config.DEFAULT_DECODERS)
        assert row["track"] == "B" and row["reference"].strip()
        assert row["english"] is None          # real speech has no source text
        assert row["audio_duration_sec"] > 0
        for key, entry in row["models"].items():
            assert entry["wer"] >= 0
            assert entry["asr_sec"] > 0


@pytest.mark.skipif(not config.has_hf_token(), reason="HF_TOKEN not set")
def test_each_subject_reports_its_real_capabilities():
    """Resolves the open spikes: decoder selectability and confidence availability.

    Asserts only that each model loads and answers honestly — not that any particular
    capability is present, because whether it is present is the thing being discovered.
    """
    from benchmark import run as runmod

    for key in _MODELS:
        caps = runmod._capabilities(key)
        assert caps.get("device") in ("cpu", "cuda")
        assert caps.get("decoders")
        assert isinstance(caps.get("decoder_selectable"), bool)


@pytest.mark.skipif(not config.has_hf_token(), reason="HF_TOKEN not set")
def test_reference_translation_differs_per_language():
    """A cheap guard against a language code being ignored somewhere upstream."""
    from benchmark import indictrans2

    english = "I will reach the office in twenty minutes."
    outputs = {}
    for lang in config.DEFAULT_LANGUAGES:
        text, secs = indictrans2.to_indic(english, lang)
        assert text.strip() and secs > 0
        outputs[lang] = text
    assert len(set(outputs.values())) == len(config.DEFAULT_LANGUAGES), outputs

"""
Live end-to-end verification. Skipped unless SARVAM_API_KEY + OPENAI_API_KEY are
present in the environment. Run explicitly with:

    python -m pytest benchmark/tests -m live -v

Exercises the full round-trip (Sarvam translate/TTS/STT + NeMo ASR + GPT-4o judge)
on a couple of real sentences and asserts the whole harness produces valid output.
This loads the ~1.75 GB NeMo model, so it is slow (tens of seconds).
"""

import pytest

from benchmark import config, dataset, pipeline, report

pytestmark = pytest.mark.live

_SKIP = not (config.has_sarvam_key() and config.has_openai_key())


@pytest.mark.skipif(_SKIP, reason="SARVAM_API_KEY / OPENAI_API_KEY not set")
def test_full_round_trip(tmp_path):
    records = dataset.sample(2, seed=1)
    audio_dir = tmp_path / "audio"

    results = []
    for rec in records:
        res = pipeline.run_one(rec, audio_dir, use_llm_judge=True)
        results.append(res)

        # Reference Telugu was produced and audio was written to disk.
        assert res["reference_telugu"].strip()
        wav = audio_dir / f"{rec['id']:04d}.wav"
        assert wav.exists() and wav.stat().st_size > 1000

        # Both systems returned Telugu transcripts and English.
        assert res["nemo"]["telugu"].strip()
        assert res["sarvam"]["telugu"].strip()

        # Objective metrics present and non-negative.
        assert res["nemo"]["wer"] >= 0
        assert res["sarvam"]["wer"] >= 0

        # Judge returned bounded scores.
        j = res["judge"]
        assert 0 <= j["nemo_score"] <= 100
        assert 0 <= j["sarvam_score"] <= 100
        assert j["nemo_failure_category"] in config.FAILURE_CATEGORIES

    # Report artifacts render from the live results.
    meta = {"run_id": "livetest", "translate_engine": "Sarvam", "judge": True}
    agg = report.write_report(results, tmp_path, meta)
    assert agg["succeeded"] == 2
    assert (tmp_path / "report.html").exists()
    assert (tmp_path / "report.json").exists()

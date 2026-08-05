"""Offline tests for the real-audio track, with ``load_dataset`` mocked.

The corpus is gated and large, so these tests supply a fake dataset. What they pin
down is the sampling contract: a deterministic, auditable draw from the OFFICIAL test
split that preserves the speaker metadata §8 depends on.
"""

import json
import sys
import types

import numpy as np
import pytest

from benchmark import config, realdata


class _FakeDS:
    """Minimal stand-in for a datasets.Dataset of Vaani-transcription-part rows."""

    def __init__(self, n=60, districts=("Cuttack", "Puri", "Sambalpur"),
                 blanks=(), transcripts=None):
        self.rows = []
        for i in range(n):
            if transcripts is not None:
                text = transcripts[i % len(transcripts)]
            else:
                text = "" if i in blanks else f"ବାକ୍ୟ {i}"
            self.rows.append({
                "audio": {"array": np.zeros(1600, dtype=np.float32) + i * 1e-4,
                          "sampling_rate": 16000},
                "transcript": text,
                "language": "Odia",
                "gender": "female" if i % 2 else "male",
                "state": "Odisha",
                "district": districts[i % len(districts)],
                "referenceImage": f"img{i}.jpg",
            })

    def cast_column(self, *_a, **_kw):
        """The loader turns off `datasets` audio decoding; the fake is already raw."""
        return self

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    """Install a fake datasets module and redirect the cache into tmp_path."""
    calls = {}

    def _load_dataset(repo, cfg=None, split=None, token=None):
        calls["repo"], calls["config"] = repo, cfg
        calls["split"], calls["token"] = split, token
        return _FakeDS()

    mod = types.ModuleType("datasets")
    mod.load_dataset = _load_dataset
    mod.Audio = lambda **kw: ("Audio", kw)
    monkeypatch.setitem(sys.modules, "datasets", mod)
    monkeypatch.setattr(realdata.runtime, "hf_token", lambda: "tok_fake")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return calls


# ── coverage table ───────────────────────────────────────────────────────────
def test_coverage_recorded_for_all_three_languages():
    for lang in ("or", "or", "as"):
        cov = realdata.coverage(lang)
        assert cov["hours"] > 0
        assert cov["test_utterances"] > 0
        assert cov["config"] in ("Odia", "Odia", "Assamese")


def test_unknown_language_lists_the_options():
    with pytest.raises(realdata.RealDataError, match="Available"):
        realdata.coverage("hi")


def test_the_hindi_only_benchmark_is_not_the_configured_source():
    """Vaani-Benchmark-V1.0 looks like the obvious eval set but is Hindi only."""
    assert "Benchmark" not in config.REAL_DATA_REPO
    assert config.REAL_DATA_REPO == "ARTPARK-IISc/Vaani-transcription-part"


# ── sampling contract ────────────────────────────────────────────────────────
def test_samples_from_the_official_test_split(fake_hub):
    realdata.sample_real("or", n=10, seed=1)
    assert fake_hub["split"] == config.REAL_DATA_SPLIT == "test"
    assert fake_hub["config"] == "Odia"
    assert fake_hub["token"] == "tok_fake"


def test_sample_is_deterministic_for_a_seed(fake_hub):
    a = realdata.sample_real("or", n=12, seed=7, force=True)
    b = realdata.sample_real("or", n=12, seed=7, force=True)
    assert [r["source_index"] for r in a] == [r["source_index"] for r in b]


def test_different_seeds_draw_different_utterances(fake_hub):
    a = realdata.sample_real("or", n=12, seed=1, force=True)
    b = realdata.sample_real("or", n=12, seed=2, force=True)
    assert [r["source_index"] for r in a] != [r["source_index"] for r in b]


def test_sampling_is_shuffled_not_a_prefix(fake_hub):
    """Taking the first N of an ordered split would likely draw one district and
    quietly turn a multi-district corpus into a single-accent sample."""
    recs = realdata.sample_real("or", n=15, seed=3, force=True)
    assert [r["source_index"] for r in recs] != list(range(15))


def test_records_match_the_track_a_shape(fake_hub):
    recs = realdata.sample_real("or", n=5, seed=1, force=True)
    for r in recs:
        assert r["track"] == "B"
        assert r["language"] == "or"
        assert r["reference"]                       # the human transcript
        assert r["english"] is None                 # real speech has no source text
        assert r["audio_duration_sec"] > 0
        assert r["condition"] == "real"
        assert set(("id", "audio_path", "categories", "domain")) <= set(r)


def test_audio_is_written_to_disk(fake_hub, tmp_path):
    from pathlib import Path
    recs = realdata.sample_real("or", n=4, seed=1, force=True)
    for r in recs:
        assert Path(r["audio_path"]).exists()
        assert Path(r["audio_path"]).stat().st_size > 0


def test_speaker_metadata_is_preserved(fake_hub):
    """district/state/gender are what make the accent and dialect analysis possible."""
    recs = realdata.sample_real("or", n=12, seed=1, force=True)
    assert all(r["district"] for r in recs)
    assert all(r["state"] for r in recs)
    assert {r["speaker_gender"] for r in recs} == {"male", "female"}


def test_untranscribed_rows_are_skipped_not_scored(fake_hub, monkeypatch):
    """A row with no transcript is not a model failure and must not be scored as one."""
    def _load(repo, cfg=None, split=None, token=None):
        return _FakeDS(n=40, blanks=set(range(0, 40, 2)))
    sys.modules["datasets"].load_dataset = _load
    recs = realdata.sample_real("or", n=20, seed=1, force=True)
    assert all(r["reference"] for r in recs)
    assert len(recs) < 20                          # the blanks were dropped


def test_all_rows_unusable_raises_rather_than_returning_nothing(fake_hub):
    def _load(repo, cfg=None, split=None, token=None):
        return _FakeDS(n=10, blanks=set(range(10)))
    sys.modules["datasets"].load_dataset = _load
    with pytest.raises(realdata.RealDataError, match="No usable utterances"):
        realdata.sample_real("or", n=5, seed=1, force=True)


def test_requesting_more_than_the_split_holds_is_capped(fake_hub):
    recs = realdata.sample_real("or", n=500, seed=1, force=True)
    assert len(recs) <= 60                         # the fake split size


# ── auditability ─────────────────────────────────────────────────────────────
def test_manifest_records_exactly_what_was_drawn(fake_hub):
    realdata.sample_real("or", n=8, seed=5, force=True)
    m = json.loads(realdata.manifest_path("or").read_text(encoding="utf-8"))
    assert m["dataset"] == config.REAL_DATA_REPO
    assert m["split"] == "test"
    assert m["config"] == "Odia"
    assert m["seed"] == 5
    assert len(m["source_indices"]) == m["returned"]
    assert m["split_total"] == 60


def test_cached_sample_is_reused_without_refetching(fake_hub):
    realdata.sample_real("or", n=8, seed=5, force=True)
    fake_hub.clear()
    recs = realdata.sample_real("or", n=8, seed=5)
    assert not fake_hub, "should not have hit the hub again"
    assert len(recs) == 8


def test_cache_is_bypassed_when_more_utterances_are_requested(fake_hub):
    realdata.sample_real("or", n=5, seed=5, force=True)
    fake_hub.clear()
    realdata.sample_real("or", n=30, seed=5)
    assert fake_hub, "a larger request must refetch"


# ── gating ───────────────────────────────────────────────────────────────────
def test_missing_token_gives_an_actionable_error(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(realdata.runtime, "hf_token", lambda: None)
    with pytest.raises(realdata.RealDataError, match="HF_TOKEN"):
        realdata.sample_real("or", n=2, force=True)


# ── description for §4 and §8 ────────────────────────────────────────────────
def test_describe_reports_corpus_and_speaker_spread(fake_hub):
    recs = realdata.sample_real("or", n=30, seed=1, force=True)
    d = realdata.describe(recs)
    assert d["utterances"] == len(recs)
    assert d["total_hours"] > 0
    assert d["duration_sec"]["median"] > 0
    assert d["words_per_utterance"]["mean"] > 0
    assert d["district_count"] >= 2
    assert d["speaker_metadata_available"] is True
    assert set(d["genders"]) <= {"male", "female", "unknown"}


def test_describe_flags_absent_speaker_metadata(fake_hub):
    """If district collapses to one value, accent variation was NOT assessed and the
    report must say so rather than implying coverage."""
    def _load(repo, cfg=None, split=None, token=None):
        return _FakeDS(n=20, districts=("Guntur",))
    sys.modules["datasets"].load_dataset = _load
    recs = realdata.sample_real("or", n=10, seed=1, force=True)
    assert realdata.describe(recs)["speaker_metadata_available"] is False


def test_describe_on_empty_input():
    assert realdata.describe([]) == {"utterances": 0}


# ── transcriber annotation ───────────────────────────────────────────────────
# The corpus wraps speech in acoustic-environment tags and glosses code-mixed English in
# braces. Both are metadata. Scored as reference words they charge every model for
# failing to transcribe an annotation — a uniform, invisible penalty.
def test_paired_acoustic_tags_are_stripped_and_speech_kept():
    raw = "<noise> ଏଇଟା ଗୋଟିଏ ଘର <pause> ଭଳିଆ ଲାଗୁଛି। </pause></noise>"
    assert realdata.clean_transcript(raw) == "ଏଇଟା ଗୋଟିଏ ଘର ଭଳିଆ ଲାଗୁଛି।"


@pytest.mark.parametrize("tag", ["noise", "pause", "static", "talking", "bird_sound",
                                "children_yelling", "vehicle_sound", "music"])
def test_every_observed_tag_is_recognised(tag):
    assert realdata.clean_transcript(f"<{tag}> ଶବ୍ଦ </{tag}>") == "ଶବ୍ଦ"


def test_english_gloss_is_dropped_not_unwrapped():
    """The word was spoken once and is already in the target script before the gloss;
    keeping the Latin spelling too would make every occurrence an insertion error."""
    out = realdata.clean_transcript("ଏଇଟା ଗୋଟିଏ ଗ୍ୟାରେଜ {garage} ଭଳିଆ")
    assert out == "ଏଇଟା ଗୋଟିଏ ଗ୍ୟାରେଜ ଭଳିଆ"
    assert "garage" not in out


def test_truncation_marker_is_removed():
    assert realdata.clean_transcript("ଆଉ ଏଟା ଖାଉଛନ୍ --") == "ଆଉ ଏଟା ଖାଉଛନ୍"


def test_annotation_only_transcript_cleans_to_nothing():
    assert realdata.clean_transcript("<noise></noise>") == ""
    assert realdata.clean_transcript("") == ""


def test_a_clean_transcript_is_left_alone():
    text = "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି"
    assert realdata.clean_transcript(text) == text


def test_records_carry_both_the_cleaned_and_the_verbatim_reference(fake_hub):
    """The stripping must be auditable: the original stays in the row."""
    import sys
    sys.modules["datasets"].load_dataset = lambda *a, **k: _FakeDS(
        n=6, transcripts=["<noise> ଏଇଟା ଘର {house} </noise>"])
    recs = realdata.sample_real("or", n=3, seed=1)
    assert recs, "expected usable records"
    for r in recs:
        assert r["reference"] == "ଏଇଟା ଘର"
        assert r["reference_raw"] == "<noise> ଏଇଟା ଘର {house} </noise>"
        assert r["reference_annotated"] is True


def test_annotation_only_rows_are_dropped_rather_than_scored(fake_hub):
    import sys
    sys.modules["datasets"].load_dataset = lambda *a, **k: _FakeDS(
        n=8, transcripts=["<noise></noise>", "ଏଇଟା ଘର"])
    recs = realdata.sample_real("or", n=8, seed=1)
    assert recs, "the usable half must survive"
    assert all(r["reference"] for r in recs)
    manifest = json.loads(realdata.manifest_path("or").read_text(encoding="utf-8"))
    assert manifest["annotation_only_dropped"] >= 1


def test_manifest_counts_how_many_references_were_stripped(fake_hub):
    import sys
    sys.modules["datasets"].load_dataset = lambda *a, **k: _FakeDS(
        n=6, transcripts=["<noise> ଏଇଟା ଘର </noise>", "ଏଇଟା ଘର"])
    realdata.sample_real("or", n=6, seed=1)
    manifest = json.loads(realdata.manifest_path("or").read_text(encoding="utf-8"))
    assert manifest["annotation_stripped"] >= 1


def test_audio_bytes_are_decoded_without_torchcodec(tmp_path):
    """datasets 4.x delegates decoding to torchcodec, which needs FFmpeg shared libs.
    The loader must handle the undecoded {bytes, path} shape itself."""
    import io

    import soundfile as sf
    buf = io.BytesIO()
    sf.write(buf, np.zeros(1600, dtype=np.float32), samplerate=16000, format="WAV")
    samples, sr = realdata._decode_audio({"bytes": buf.getvalue(), "path": "x.wav"}, sf)
    assert sr == 16000
    assert samples is not None and len(samples) == 1600


def test_an_undecodable_clip_is_skipped_not_fatal():
    import soundfile as sf
    samples, sr = realdata._decode_audio({"bytes": b"not audio", "path": "x.wav"}, sf)
    assert samples is None and sr is None

"""Offline tests for the Whisper engine.

The real checkpoint is ~6 GB, so nothing here loads it. What matters is the confidence
derivation: Whisper exposes no confidence through its pipeline, so this engine computes a
mean per-token log-probability from generation scores. These tests pin down that it is
computed correctly, bounded, tracks the model's actual certainty, and returns None rather
than a fabricated number when it cannot be derived.

Deliberately torch-free — `_mean_logprob` uses numpy precisely so it can be tested in the
fast suite (torch tensors convert via `__array__`, so the production path is unaffected).
The tests that would need a real `generate()` call are covered by the live suite instead.
"""

import sys
import types

import numpy as np
import pytest

from benchmark import augment, config, whisper


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(whisper, "_MODEL", None)
    # _OBSERVED is latched by the first transcription, so it must not leak between tests.
    monkeypatch.setattr(whisper, "_OBSERVED", {})
    yield


class _GenConfig:
    """The subset of a GenerationConfig that _mean_logprob consults."""

    def __init__(self, eos=15, pad=14, start=13, suppress=()):
        self.eos_token_id = eos
        self.pad_token_id = pad
        self.decoder_start_token_id = start
        self.suppress_tokens = list(suppress)
        self.forced_decoder_ids = [[1, 2]]


class _Model:
    def __init__(self, **kw):
        self.generation_config = _GenConfig(**kw)
        self.config = types.SimpleNamespace(forced_decoder_ids=[[1, 2]])


VOCAB = 20


def _logits_for(token: int, logprob: float, vocab: int = VOCAB) -> np.ndarray:
    """One step's logits whose log-softmax at ``token`` equals ``logprob``.

    Two entries: the chosen token at 0, and one competitor placed so the softmax
    normaliser gives exactly the requested probability.
    """
    row = np.full((1, vocab), -1e4, dtype=np.float64)
    row[0, token] = 0.0
    p = float(np.exp(logprob))
    competitor = float(np.log(max(1e-12, (1.0 - p) / p)))
    row[0, (token + 1) % vocab] = competitor
    return row


def _scores(tokens, logprob):
    return [_logits_for(t, logprob) for t in tokens]


# ── registry wiring ──────────────────────────────────────────────────────────
def test_registered_as_an_odia_only_local_model():
    from benchmark import asr

    assert config.model_cfg("whisper_odia")["engine"] == "whisper"
    assert config.model_cfg("whisper_odia")["languages"] == ["or"]
    assert asr.is_local("whisper_odia") is True


def test_it_is_the_one_public_subject():
    """Worth asserting: it means part of the evaluation can run without a token."""
    assert config.subject_cfg("whisper_odia")["gated"] is False
    assert config.subject_cfg("sravaani")["gated"] is True
    assert config.subject_cfg("vaani_odia")["gated"] is True


def test_capabilities_reports_a_single_decode_path():
    caps = whisper.capabilities()
    assert caps["decoders"] == ["default"]
    assert caps["decoder_selectable"] is False
    assert "single autoregressive decode path" in caps["decoder_note"]
    assert caps["sample_rate"] == 16000
    assert "log-probability" in caps["confidence_mechanism"]
    assert caps["repo"] == config.MODELS["whisper_odia"]["repo"]


def test_confidence_availability_is_unanswered_before_any_transcription():
    """None is not False. Whether generate() returns per-token scores depends on the
    installed transformers version, which warns that output_scores may be ignored — so
    the answer comes from the first real transcription, not from this module."""
    caps = whisper.capabilities()
    assert caps["confidence_available"] is None
    assert caps["confidence_field"] is None


def test_first_transcription_records_whether_confidence_arrived(monkeypatch):
    whisper._OBSERVED["confidence_available"] = True
    whisper._OBSERVED["confidence_field"] = "generation_scores"
    caps = whisper.capabilities()
    assert caps["confidence_available"] is True
    assert caps["confidence_field"] == "generation_scores"


# ── confidence derivation — the reason this engine exists ────────────────────
def test_mean_logprob_recovers_the_per_token_value():
    tokens = [1, 2, 3, 4]
    model = _Model()
    seq = [[model.generation_config.decoder_start_token_id] + tokens]
    got = whisper._mean_logprob(_scores(tokens, -0.25), seq, model)
    assert got == pytest.approx(-0.25, abs=0.01)


def test_confident_output_scores_higher_than_uncertain_output():
    tokens, model = [1, 2, 3], _Model()
    seq = [[13] + tokens]
    high = whisper._to_confidence(
        whisper._mean_logprob(_scores(tokens, -0.02), seq, model))
    low = whisper._to_confidence(
        whisper._mean_logprob(_scores(tokens, -2.5), seq, model))
    assert high > low
    assert 0.0 <= low < high <= 1.0


def test_confidence_is_a_geometric_mean_token_probability():
    """exp(mean log-prob) is already in 0-1 and is the natural reading — "how likely was
    each token it chose, on average" — so no arbitrary scaling is applied."""
    tokens, model = [1, 2], _Model()
    conf = whisper._to_confidence(
        whisper._mean_logprob(_scores(tokens, -0.1), [[13] + tokens], model))
    assert conf == pytest.approx(np.exp(-0.1), abs=0.02)


def test_special_tokens_are_excluded_from_the_mean():
    """Padding and end-of-sequence must not dominate a short utterance's confidence."""
    model = _Model(eos=15)
    tokens = [1, 2, 3]
    scores = _scores(tokens, -0.1)
    # Append a very low-probability EOS step; it must be skipped, not averaged in.
    scores.append(_logits_for(15, -9.0))
    seq = [[13] + tokens + [15]]
    got = whisper._mean_logprob(scores, seq, model)
    assert got == pytest.approx(-0.1, abs=0.02)


def test_suppressed_tokens_are_also_excluded():
    model = _Model(suppress=(7,))
    tokens = [1, 7, 2]
    scores = [_logits_for(1, -0.1), _logits_for(7, -8.0), _logits_for(2, -0.1)]
    got = whisper._mean_logprob(scores, [[13] + tokens], model)
    assert got == pytest.approx(-0.1, abs=0.02)


def test_no_scores_returns_none_not_a_fabricated_number():
    """A fabricated confidence would silently corrupt the calibration analysis."""
    assert whisper._mean_logprob([], [[13, 1]], _Model()) is None
    assert whisper._to_confidence(None) is None


def test_all_special_tokens_returns_none():
    model = _Model(eos=15)
    assert whisper._mean_logprob([_logits_for(15, -1.0)], [[13, 15]], model) is None


def test_a_shape_surprise_degrades_to_no_confidence():
    """A wrapper change must cost the confidence, not the whole run."""
    assert whisper._mean_logprob(["not an array"], [[13, 1]], _Model()) is None


def test_to_confidence_bounds():
    assert whisper._to_confidence(0.0) == 1.0
    assert 0.0 < whisper._to_confidence(-3.0) < 1.0
    # a pathological positive log-probability must still clamp into range
    assert whisper._to_confidence(5.0) == 1.0
    assert whisper._to_confidence(-100.0) == 0.0


# ── audio handling ───────────────────────────────────────────────────────────
def test_audio_is_resampled_to_whisper_rate(tmp_path):
    """Whisper's feature extractor assumes 16 kHz."""
    t = np.arange(8000) / 8000
    p = tmp_path / "8k.wav"
    augment.save_wav(str(p), (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32), 8000)
    loaded = whisper._load_audio(str(p))
    assert len(loaded) == pytest.approx(whisper.SAMPLE_RATE, rel=0.02)


def test_audio_at_the_right_rate_is_unchanged(tmp_path):
    t = np.arange(whisper.SAMPLE_RATE // 2) / whisper.SAMPLE_RATE
    p = tmp_path / "16k.wav"
    augment.save_wav(str(p), (0.3 * np.sin(2 * np.pi * 200 * t)).astype(np.float32),
                     whisper.SAMPLE_RATE)
    assert len(whisper._load_audio(str(p))) == whisper.SAMPLE_RATE // 2


# ── language guard ───────────────────────────────────────────────────────────
def test_refuses_a_language_it_is_not_published_for(monkeypatch, tmp_path):
    """Must fail before loading a 6 GB checkpoint it cannot use."""
    def _boom():
        raise AssertionError("must not load the model for an unsupported language")
    monkeypatch.setattr(whisper, "_load", _boom)
    with pytest.raises(whisper.WhisperError, match="Assamese"):
        whisper.transcribe("nonexistent.wav", "as")


# ── loading contract ─────────────────────────────────────────────────────────
def test_load_clears_forced_decoder_ids_as_the_card_directs(monkeypatch):
    """The card sets these to None on both the config and the generation config; leaving
    them set can surface language/task tokens as transcript text."""
    model = _Model()
    model.to = lambda _d: model
    model.eval = lambda: model
    model.dtype = None
    captured = {}

    fake_tf = types.ModuleType("transformers")
    fake_tf.WhisperForConditionalGeneration = types.SimpleNamespace(
        from_pretrained=lambda repo, **kw: (captured.update(repo=repo, kw=kw) or model))
    fake_tf.WhisperProcessor = types.SimpleNamespace(
        from_pretrained=lambda repo, **kw: object())
    fake_torch = types.ModuleType("torch")
    fake_torch.float16 = "fp16"
    fake_torch.float32 = "fp32"
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(whisper.runtime, "resolve_device", lambda: "cpu")
    monkeypatch.setattr(whisper, "_MODEL", None)

    whisper._load()
    assert captured["repo"] == config.MODELS["whisper_odia"]["repo"]
    assert model.config.forced_decoder_ids is None
    assert model.generation_config.forced_decoder_ids is None


def test_load_records_its_time_for_the_latency_section(monkeypatch):
    from benchmark import sysmetrics

    sysmetrics.reset()
    model = _Model()
    model.to = lambda _d: model
    model.eval = lambda: model
    model.dtype = None
    fake_tf = types.ModuleType("transformers")
    fake_tf.WhisperForConditionalGeneration = types.SimpleNamespace(
        from_pretrained=lambda repo, **kw: model)
    fake_tf.WhisperProcessor = types.SimpleNamespace(
        from_pretrained=lambda repo, **kw: object())
    fake_torch = types.ModuleType("torch")
    fake_torch.float16, fake_torch.float32 = "fp16", "fp32"
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(whisper.runtime, "resolve_device", lambda: "cpu")
    monkeypatch.setattr(whisper, "_MODEL", None)

    whisper._load()
    assert "whisper_odia" in sysmetrics.load_times()
    sysmetrics.reset()

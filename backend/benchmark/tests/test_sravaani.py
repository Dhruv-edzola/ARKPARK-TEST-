"""Offline tests for the subject-model engine.

The real model is gated and ~900 MB, so every test here drives a fake in its place.
The point is the *capability probing*: SraVaani is TorchScript behind custom
modeling code, and neither the decoder-selection mechanism nor the presence of a
usable confidence score could be verified from the gated card. These tests pin down
what the module does in each case — especially that it reports an absent capability
as absent rather than inventing one.
"""

import types

import pytest

from benchmark import config, sravaani


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    """Every test gets a fresh singleton and capability cache."""
    monkeypatch.setattr(sravaani, "_MODEL", None)
    monkeypatch.setattr(sravaani, "_CAPS", None)
    yield


class _Hyp:
    def __init__(self, text, **fields):
        self.text = text
        for k, v in fields.items():
            setattr(self, k, v)


def _install(monkeypatch, model):
    """Put a fake model in place of the gated download."""
    monkeypatch.setattr(sravaani, "_load", lambda: (model, "cpu"))
    return model


# ── decoder probing ──────────────────────────────────────────────────────────
def test_decoder_selectable_via_transcribe_kwarg(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False, decoder="tdt"):
            return [_Hyp(f"out-{decoder}", score=0.5)]
    _install(monkeypatch, M())
    caps = sravaani.capabilities()
    assert caps["decoder_selectable"] is True
    assert caps["decoder_mechanism"] == "transcribe(..., decoder=)"
    assert caps["decoders"] == config.DEFAULT_DECODERS


def test_decoder_selectable_via_attribute(monkeypatch):
    class M:
        cur_decoder = "tdt"

        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp(f"out-{self.cur_decoder}", score=0.5)]
    _install(monkeypatch, M())
    caps = sravaani.capabilities()
    assert caps["decoder_mechanism"] == "attribute:cur_decoder"
    # and selecting actually takes effect
    text, _conf, _s = sravaani.transcribe("x.wav", "or", "ctc")
    assert text == "out-ctc"


def test_decoder_selectable_via_method(monkeypatch):
    class M:
        def __init__(self):
            self.d = "tdt"

        def change_decoding_strategy(self, decoder):
            self.d = decoder

        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp(f"out-{self.d}", score=0.5)]
    _install(monkeypatch, M())
    caps = sravaani.capabilities()
    assert caps["decoder_mechanism"] == "method:change_decoding_strategy"
    assert sravaani.transcribe("x.wav", "or", "ctc")[0] == "out-ctc"


def test_no_decoder_mechanism_is_reported_honestly(monkeypatch):
    """The likely real case: TorchScript with the decode path baked in. We must
    report a single 'default' decoder and explain why, not pretend to compare."""
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("only-one-path", score=0.5)]
    _install(monkeypatch, M())
    caps = sravaani.capabilities()
    assert caps["decoder_selectable"] is False
    assert caps["decoders"] == ["default"]
    assert "TorchScript" in caps["decoder_note"]
    assert sravaani.available_decoders() == ["default"]


def test_an_inherited_framework_method_is_not_selectability(monkeypatch):
    """The real false positive, measured against the loaded model on 2026-07-30.

    ``transformers.PreTrainedModel`` defines ``set_decoder``. SraVaani inherits it,
    accepts ``set_decoder("ctc")``, returns None and changes nothing. Counting that as a
    mechanism made the harness transcribe every utterance twice and label two identical
    result sets 'tdt' and 'ctc' — a comparison that does not exist.
    """
    class _FrameworkBase:
        def set_decoder(self, decoder):     # generic accessor, no effect on decoding
            return None

    # Stand in for transformers so the module-origin check sees a framework base.
    _FrameworkBase.__module__ = "transformers.modeling_utils"

    class M(_FrameworkBase):
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("one-path-only", score=0.5)]

    _install(monkeypatch, M())
    caps = sravaani.capabilities()
    assert caps["decoder_selectable"] is False
    assert caps["decoders"] == ["default"]
    assert caps["decoder_mechanism"] is None


def test_a_mechanism_the_model_itself_defines_still_counts(monkeypatch):
    """The check must not reject a genuine switch just because a base class exists."""
    class _FrameworkBase:
        pass
    _FrameworkBase.__module__ = "transformers.modeling_utils"

    class M(_FrameworkBase):
        def __init__(self):
            self.d = "tdt"

        def set_decoder(self, decoder):
            self.d = decoder

        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp(f"out-{self.d}", score=0.5)]

    _install(monkeypatch, M())
    assert sravaani.capabilities()["decoder_mechanism"] == "method:set_decoder"
    assert sravaani.transcribe("x.wav", "or", "ctc")[0] == "out-ctc"


def test_decoder_selection_failure_does_not_crash_the_run(monkeypatch):
    """Probe says the attribute exists; setting it raises anyway."""
    class M:
        cur_decoder = "tdt"

        def __setattr__(self, k, v):
            if k == "cur_decoder":
                raise RuntimeError("frozen")
            object.__setattr__(self, k, v)

        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("still-works", score=0.5)]
    _install(monkeypatch, M())
    text, _c, _s = sravaani.transcribe("x.wav", "or", "ctc")
    assert text == "still-works"


# ── confidence probing ───────────────────────────────────────────────────────
def test_confidence_in_unit_range_is_used_directly(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("hello", score=0.83)]
    _install(monkeypatch, M())
    _t, conf, _s = sravaani.transcribe("x.wav", "or")
    assert conf == 0.83
    assert sravaani.capabilities()["confidence_field"] == "score"
    assert sravaani.capabilities()["confidence_available"] is True


def test_log_probability_is_squashed_into_unit_range(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("hello", score=-14.2)]
    _install(monkeypatch, M())
    _t, conf, _s = sravaani.transcribe("x.wav", "or")
    assert 0.0 < conf < 1.0


def test_alternative_confidence_field_names_are_found(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("hello", avg_logprob=-2.0)]
    _install(monkeypatch, M())
    _t, conf, _s = sravaani.transcribe("x.wav", "or")
    assert conf is not None
    assert sravaani.capabilities()["confidence_field"] == "avg_logprob"


def test_missing_confidence_returns_none_not_a_fabricated_number(monkeypatch):
    """The critical case. A previous ARTPARK integration reported a constant 0.0,
    which silently corrupted every calibration figure downstream."""
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("hello")]
    _install(monkeypatch, M())
    _t, conf, _s = sravaani.transcribe("x.wav", "or")
    assert conf is None
    caps = sravaani.capabilities()
    assert caps["confidence_available"] is False
    assert caps["confidence_field"] is None


def test_a_score_of_exactly_zero_is_treated_as_unset(monkeypatch):
    """The released wrapper's shape, read from its source on 2026-07-29.

    ``modeling_sravaani.py`` declares ``Hypothesis.score: float = 0.0`` and builds
    hypotheses as ``Hypothesis(text=..., y_sequence=...)`` — the field is present on
    every hypothesis and never assigned. Taken at face value it is a constant, which is
    exactly the input that would fill the calibration figures with a bug.
    """
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("hello", score=0.0)]
    _install(monkeypatch, M())
    _t, conf, _s = sravaani.transcribe("x.wav", "or")
    assert conf is None
    assert sravaani.capabilities()["confidence_available"] is False


def test_a_zero_score_does_not_mask_a_real_one_in_another_field(monkeypatch):
    """Skipping the zero must fall through to the next field, not abandon the search."""
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("hello", score=0.0, avg_logprob=-1.5)]
    _install(monkeypatch, M())
    _t, conf, _s = sravaani.transcribe("x.wav", "or")
    assert conf is not None and 0.0 < conf < 1.0
    assert sravaani.capabilities()["confidence_field"] == "avg_logprob"


def test_plain_string_return_is_handled(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return "just a string"
    _install(monkeypatch, M())
    text, conf, _s = sravaani.transcribe("x.wav", "or")
    assert text == "just a string" and conf is None


def test_dict_hypothesis_is_handled(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [{"text": "from a dict", "score": 0.61}]
    _install(monkeypatch, M())
    text, conf, _s = sravaani.transcribe("x.wav", "or")
    assert text == "from a dict" and conf == 0.61


def test_tuple_of_best_and_all_is_handled(monkeypatch):
    """Some NeMo versions return (best_hypotheses, all_hypotheses)."""
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return ([_Hyp("best", score=0.7)], [_Hyp("alt", score=0.2)])
    _install(monkeypatch, M())
    assert sravaani.transcribe("x.wav", "or")[0] == "best"


# ── language argument probing ────────────────────────────────────────────────
def test_language_kwarg_is_passed_when_supported(monkeypatch):
    seen = {}

    class M:
        def transcribe(self, path, return_hypotheses=False, language=None):
            seen["language"] = language
            return [_Hyp("ok", score=0.5)]
    _install(monkeypatch, M())
    sravaani.transcribe("x.wav", "or")
    assert seen["language"] == config.lang_cfg("or")["conformer"]   # "or"
    assert sravaani.capabilities()["language_kwarg"] == "language"


def test_no_language_kwarg_means_the_model_auto_detects(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("ok", score=0.5)]
    _install(monkeypatch, M())
    caps = sravaani.capabilities()
    assert caps["language_kwarg"] is None
    assert "auto-detect" in caps["language_note"]


def test_unexpected_signature_degrades_instead_of_failing(monkeypatch):
    """A wrapper that rejects return_hypotheses must still produce a transcript."""
    class M:
        def transcribe(self, path, **kwargs):
            if kwargs:
                raise TypeError("no kwargs accepted")
            return "bare output"
    _install(monkeypatch, M())
    assert sravaani.transcribe("x.wav", "or")[0] == "bare output"


def test_unknown_language_is_rejected_early(monkeypatch):
    class M:
        def transcribe(self, path, return_hypotheses=False):
            return [_Hyp("ok", score=0.5)]
    _install(monkeypatch, M())
    with pytest.raises(KeyError, match="Supported"):
        sravaani.transcribe("x.wav", "zz")


# ── registry integration ─────────────────────────────────────────────────────
def test_registered_as_a_local_model_holding_the_device_lock():
    from benchmark import asr
    assert asr.is_local("sravaani") is True


def test_subject_supports_all_three_languages():
    assert config.models_for("as", ["sravaani"]) == ["sravaani"]
    assert config.MODELS["sravaani"]["repo"] == config.subject_cfg("sravaani")["repo"]


def test_missing_hf_token_gives_an_actionable_error(monkeypatch):
    """The gate is the single most likely first-run failure."""
    monkeypatch.setattr(sravaani.runtime, "hf_token", lambda: None)
    monkeypatch.setattr(sravaani, "_MODEL", None)
    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoModel = object
    monkeypatch.setitem(__import__("sys").modules, "transformers", fake_transformers)
    with pytest.raises(sravaani.SraVaaniError, match="HF_TOKEN"):
        sravaani._load()

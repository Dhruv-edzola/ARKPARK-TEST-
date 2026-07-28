import json
import types

import pytest

from benchmark import judge


class _FakeCompletions:
    def __init__(self, payload):
        self._payload = payload
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        msg = types.SimpleNamespace(content=json.dumps(self._payload))
        choice = types.SimpleNamespace(message=msg)
        return types.SimpleNamespace(choices=[choice])


class _FakeClient:
    def __init__(self, payload):
        self.chat = types.SimpleNamespace(completions=_FakeCompletions(payload))


@pytest.fixture
def install_fake(monkeypatch):
    def _install(payload):
        client = _FakeClient(payload)
        monkeypatch.setattr(judge, "_client", client)
        return client
    return _install


def test_judge_parses_valid_payload(install_fake):
    client = install_fake({
        "nemo_score": 90, "sarvam_score": 95,
        "nemo_failure_category": "numbers",
        "sarvam_failure_category": "none",
        "nemo_note": "dropped a digit",
        "sarvam_note": "",
        "explanation": "Dropped a digit.",
    })
    out = judge.judge("Original.", "రిఫరెన్స్", "Nemo out.", "Sarvam out.")
    assert out == {
        "nemo_score": 90, "sarvam_score": 95,
        "nemo_failure_category": "numbers",
        "sarvam_failure_category": "none",
        "nemo_note": "dropped a digit",
        "sarvam_note": "",
        "explanation": "Dropped a digit.",
    }
    # JSON mode requested and correct model used.
    kwargs = client.chat.completions.last_kwargs
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["model"] == judge.config.JUDGE_MODEL


def test_scores_are_clamped(install_fake):
    install_fake({"nemo_score": 150, "sarvam_score": -20,
                  "nemo_failure_category": "none", "explanation": ""})
    out = judge.judge("o", "r", "n", "s")
    assert out["nemo_score"] == 100
    assert out["sarvam_score"] == 0


def test_invalid_failure_category_falls_back_to_none(install_fake):
    install_fake({"nemo_score": 50, "sarvam_score": 50,
                  "nemo_failure_category": "banana",
                  "sarvam_failure_category": "also_bogus", "explanation": "x"})
    out = judge.judge("o", "r", "n", "s")
    assert out["nemo_failure_category"] == "none"
    assert out["sarvam_failure_category"] == "none"


def test_missing_notes_default_to_empty(install_fake):
    install_fake({"nemo_score": 70, "sarvam_score": 70,
                  "nemo_failure_category": "grammar"})
    out = judge.judge("o", "r", "n", "s")
    assert out["nemo_note"] == ""
    assert out["sarvam_note"] == ""
    assert out["sarvam_failure_category"] == "none"


def test_non_numeric_score_defaults_to_zero(install_fake):
    install_fake({"nemo_score": "n/a", "sarvam_score": None,
                  "nemo_failure_category": "grammar", "explanation": ""})
    out = judge.judge("o", "r", "n", "s")
    assert out["nemo_score"] == 0
    assert out["sarvam_score"] == 0

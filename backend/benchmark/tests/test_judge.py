import json
import types

import pytest

from benchmark import config, judge

MODELS = {"indicconformer": "I am going home.", "sarvam": "I am going to the home."}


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
        "models": {
            "indicconformer": {"score": 92, "failure_category": "none", "note": ""},
            "sarvam": {"score": 61, "failure_category": "numbers",
                       "note": "swapped lakh for thousand"},
        },
        "explanation": "Sarvam dropped the amount.",
    })
    out = judge.judge("I am going home.", "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି", MODELS, "or")

    assert out["models"]["indicconformer"]["score"] == 92
    assert out["models"]["sarvam"]["failure_category"] == "numbers"
    assert out["models"]["sarvam"]["note"] == "swapped lakh for thousand"
    assert out["explanation"] == "Sarvam dropped the amount."

    kwargs = client.chat.completions.last_kwargs
    assert kwargs["response_format"] == {"type": "json_object"}
    assert kwargs["model"] == config.JUDGE_MODEL
    assert kwargs["temperature"] == 0.0


def test_prompt_names_the_language_and_every_model(install_fake):
    """The prompt must carry no residual Telugu wording when judging Odia."""
    client = install_fake({"models": {}, "explanation": ""})
    judge.judge("x", "ନମସ୍କାର", MODELS, "or")
    kwargs = client.chat.completions.last_kwargs
    system = kwargs["messages"][0]["content"]
    user = kwargs["messages"][1]["content"]

    assert "Odia" in system and "Assamese" not in system
    assert "REFERENCE_ODIA" in user
    for key in MODELS:
        assert f"MODEL {key}:" in user


def test_failure_categories_are_listed_in_the_prompt(install_fake):
    client = install_fake({"models": {}, "explanation": ""})
    judge.judge("x", "y", MODELS, "or")
    system = client.chat.completions.last_kwargs["messages"][0]["content"]
    for cat in config.FAILURE_CATEGORIES:
        assert cat in system


def test_scores_are_clamped(install_fake):
    install_fake({"models": {
        "indicconformer": {"score": 150, "failure_category": "none", "note": ""},
        "sarvam": {"score": -20, "failure_category": "none", "note": ""},
    }, "explanation": ""})
    out = judge.judge("x", "y", MODELS, "or")
    assert out["models"]["indicconformer"]["score"] == 100
    assert out["models"]["sarvam"]["score"] == 0


def test_invalid_failure_category_falls_back_to_none(install_fake):
    install_fake({"models": {
        "indicconformer": {"score": 50, "failure_category": "banana", "note": "x"},
    }, "explanation": ""})
    out = judge.judge("x", "y", {"indicconformer": "a"}, "or")
    assert out["models"]["indicconformer"]["failure_category"] == "none"


def test_non_numeric_score_defaults_to_zero(install_fake):
    install_fake({"models": {
        "indicconformer": {"score": "n/a", "failure_category": "grammar"},
    }, "explanation": ""})
    out = judge.judge("x", "y", {"indicconformer": "a"}, "or")
    assert out["models"]["indicconformer"]["score"] == 0


def test_missing_model_entries_are_filled_in(install_fake):
    """Every requested model gets a row even when the LLM omits one."""
    install_fake({"models": {
        "indicconformer": {"score": 88, "failure_category": "none"},
    }, "explanation": "only one"})
    out = judge.judge("x", "y", MODELS, "or")
    assert set(out["models"]) == set(MODELS)
    assert out["models"]["sarvam"] == {"score": 0, "failure_category": "none", "note": ""}
    assert out["models"]["indicconformer"]["note"] == ""


def test_garbage_shapes_do_not_raise(install_fake):
    install_fake({"models": {"indicconformer": "not a dict"}, "explanation": None})
    out = judge.judge("x", "y", {"indicconformer": "a"}, "or")
    assert out["models"]["indicconformer"]["score"] == 0
    assert out["explanation"] == ""


def test_missing_models_key_entirely(install_fake):
    install_fake({"explanation": "nothing"})
    out = judge.judge("x", "y", MODELS, "or")
    assert set(out["models"]) == set(MODELS)
    assert all(v["score"] == 0 for v in out["models"].values())


def test_empty_model_set_short_circuits(monkeypatch):
    """No models means no reason to spend an API call."""
    def _boom(*_a, **_k):
        raise AssertionError("should not call the API")
    monkeypatch.setattr(judge, "_get_client", _boom)
    assert judge.judge("x", "y", {}, "or") == {"models": {}, "explanation": ""}


def test_empty_verdict_shape():
    out = judge.empty_verdict(["a", "b"])
    assert set(out["models"]) == {"a", "b"}
    assert all(v["score"] == 0 for v in out["models"].values())

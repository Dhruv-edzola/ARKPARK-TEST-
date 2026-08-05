import base64
import json

import pytest
import responses

from benchmark import config, sarvam


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "test-key-123")


@responses.activate
def test_translate_request_and_response():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL,
                  json={"translated_text": "ନମସ୍କାର"}, status=200)
    out, secs = sarvam.translate("Hello", "or")
    assert out == "ନମସ୍କାର"
    assert secs >= 0

    req = responses.calls[0].request
    assert req.headers[config.SARVAM_AUTH_HEADER] == "test-key-123"
    body = json.loads(req.body)
    assert body["source_language_code"] == config.LANG_EN
    assert body["target_language_code"] == "od-IN"
    assert body["input"] == "Hello"


@responses.activate
def test_odia_uses_sarvams_nonstandard_code():
    """Sarvam spells Odia od-IN, not the ISO or-IN — an easy and silent bug."""
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL,
                  json={"translated_text": "ନମସ୍କାର"}, status=200)
    sarvam.translate("Hello", "or")
    assert json.loads(responses.calls[0].request.body)["target_language_code"] == "od-IN"


@responses.activate
def test_assamese_stt_language_code():
    responses.add(responses.POST, config.SARVAM_STT_URL,
                  json={"transcript": "নমস্কাৰ"}, status=200)
    out, secs = sarvam.stt(__file__, "as")
    assert out == "নমস্কাৰ" and secs >= 0
    assert "as-IN" in responses.calls[0].request.body.decode("latin-1")


@responses.activate
def test_tts_decodes_base64_wav():
    raw = b"RIFFdummywavbytes"
    responses.add(responses.POST, config.SARVAM_TTS_URL,
                  json={"audios": [base64.b64encode(raw).decode()]}, status=200)
    out, secs = sarvam.tts("ନମସ୍କାର", "or")
    assert out == raw and secs >= 0

    body = json.loads(responses.calls[0].request.body)
    assert body["model"] == config.SARVAM_TTS_MODEL
    assert body["target_language_code"] == "od-IN"
    assert body["output_audio_codec"] == "wav"


def test_tts_refuses_assamese_with_a_clear_message():
    """Bulbul has no Assamese voice; failing early beats a confusing API error."""
    with pytest.raises(sarvam.SarvamError, match="Assamese"):
        sarvam.tts("নমস্কাৰ", "as")


@responses.activate
def test_stt_multipart_upload(tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFFdummy")
    responses.add(responses.POST, config.SARVAM_STT_URL,
                  json={"transcript": "ନମସ୍କାର କେମିତି ଅଛନ୍ତି"}, status=200)
    out, _secs = sarvam.stt(str(wav), "or")
    assert out == "ନମସ୍କାର କେମିତି ଅଛନ୍ତି"

    req = responses.calls[0].request
    assert req.headers[config.SARVAM_AUTH_HEADER] == "test-key-123"
    body = req.body.decode("latin-1")
    assert config.SARVAM_STT_MODEL in body
    assert "od-IN" in body


@responses.activate
def test_retry_on_429_then_success():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL, status=429, json={"e": "rate"})
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL,
                  json={"translated_text": "ଠିକ୍ ଅଛି"}, status=200)
    out, _ = sarvam.translate("ok", "or", sleep=lambda _s: None)  # don't actually sleep
    assert out == "ଠିକ୍ ଅଛି"
    assert len(responses.calls) == 2


@responses.activate
def test_non_retryable_error_raises():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL, status=400, json={"e": "bad"})
    with pytest.raises(sarvam.SarvamError):
        sarvam.translate("bad", "or", sleep=lambda _s: None)


@responses.activate
def test_empty_translation_raises():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL,
                  json={"translated_text": ""}, status=200)
    with pytest.raises(sarvam.SarvamError):
        sarvam.translate("x", "or", sleep=lambda _s: None)


def test_unknown_language_raises_with_the_supported_list():
    with pytest.raises(KeyError, match="Supported"):
        sarvam.translate("x", "xx")


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        config.get_sarvam_key()

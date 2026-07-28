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
                  json={"translated_text": "నమస్కారం"}, status=200)
    out = sarvam.translate("Hello")
    assert out == "నమస్కారం"

    req = responses.calls[0].request
    assert req.headers[config.SARVAM_AUTH_HEADER] == "test-key-123"
    body = json.loads(req.body)
    assert body["source_language_code"] == config.LANG_EN
    assert body["target_language_code"] == config.LANG_TE
    assert body["input"] == "Hello"


@responses.activate
def test_tts_decodes_base64_wav():
    raw = b"RIFFdummywavbytes"
    responses.add(responses.POST, config.SARVAM_TTS_URL,
                  json={"audios": [base64.b64encode(raw).decode()]}, status=200)
    out = sarvam.tts("నమస్కారం")
    assert out == raw

    body = json.loads(responses.calls[0].request.body)
    assert body["model"] == config.SARVAM_TTS_MODEL
    assert body["target_language_code"] == config.LANG_TE
    assert body["output_audio_codec"] == "wav"


@responses.activate
def test_stt_multipart_upload(tmp_path):
    wav = tmp_path / "clip.wav"
    wav.write_bytes(b"RIFFdummy")
    responses.add(responses.POST, config.SARVAM_STT_URL,
                  json={"transcript": "నమస్కారం బాగున్నారా"}, status=200)
    out = sarvam.stt(str(wav))
    assert out == "నమస్కారం బాగున్నారా"

    req = responses.calls[0].request
    assert req.headers[config.SARVAM_AUTH_HEADER] == "test-key-123"
    # multipart body carries the model + language fields and the file part.
    assert config.SARVAM_STT_MODEL in req.body.decode("latin-1")


@responses.activate
def test_retry_on_429_then_success():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL, status=429, json={"e": "rate"})
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL,
                  json={"translated_text": "సరే"}, status=200)
    out = sarvam.translate("ok", sleep=lambda _s: None)  # don't actually sleep
    assert out == "సరే"
    assert len(responses.calls) == 2


@responses.activate
def test_non_retryable_error_raises():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL, status=400, json={"e": "bad"})
    with pytest.raises(sarvam.SarvamError):
        sarvam.translate("bad", sleep=lambda _s: None)


@responses.activate
def test_empty_translation_raises():
    responses.add(responses.POST, config.SARVAM_TRANSLATE_URL,
                  json={"translated_text": ""}, status=200)
    with pytest.raises(sarvam.SarvamError):
        sarvam.translate("x", sleep=lambda _s: None)


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(EnvironmentError):
        config.get_sarvam_key()

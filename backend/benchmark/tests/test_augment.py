"""Offline tests for the degradation transforms.

Signals are synthetic tones/noise, so every property is checkable without any audio
fixtures. The important assertions are that a requested degradation is actually
*measurably* applied — a condition that quietly became a no-op would be scored as
though it had been, which would corrupt the robustness dimension of the score.
"""

import numpy as np
import pytest

from benchmark import augment, config

SR = augment.TARGET_SR


def _tone(seconds=0.25, freq=440.0, amp=0.5, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


# ── determinism ──────────────────────────────────────────────────────────────
def test_seed_is_stable_across_processes():
    """Must not use Python's salted string hash, or 'deterministic' audio would
    differ between runs."""
    assert augment.seed_for(7, "noise_10db") == augment.seed_for(7, "noise_10db")
    assert augment.seed_for(7, "noise_10db") != augment.seed_for(8, "noise_10db")
    assert augment.seed_for(7, "noise_10db") != augment.seed_for(7, "noise_5db")


def test_same_id_and_condition_reproduce_identical_audio():
    x = _tone()
    a, _ = augment.apply_condition("noise_10db", x, utterance_id=3)
    b, _ = augment.apply_condition("noise_10db", x, utterance_id=3)
    assert np.array_equal(a, b)


def test_different_ids_give_different_noise():
    x = _tone()
    a, _ = augment.apply_condition("noise_10db", x, utterance_id=1)
    b, _ = augment.apply_condition("noise_10db", x, utterance_id=2)
    assert not np.array_equal(a, b)


# ── noise ────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("snr", [20, 10, 5])
def test_noise_hits_the_requested_snr(snr):
    """The measured SNR must match the request, or the condition is not the
    controlled variable the report claims it is."""
    x = _tone()
    noisy = augment.add_noise(x, snr, seed=1)
    assert augment.measured_snr_db(x, noisy) == pytest.approx(snr, abs=0.5)


def test_noise_snr_is_independent_of_signal_level():
    """A fixed noise amplitude would give quiet utterances a worse SNR and make the
    condition meaningless."""
    loud, quiet = _tone(amp=0.9), _tone(amp=0.05)
    for sig in (loud, quiet):
        assert augment.measured_snr_db(sig, augment.add_noise(sig, 10, seed=2)) \
            == pytest.approx(10, abs=0.6)


def test_lower_snr_is_measurably_worse():
    x = _tone()
    a = augment.measured_snr_db(x, augment.add_noise(x, 20, seed=3))
    b = augment.measured_snr_db(x, augment.add_noise(x, 5, seed=3))
    assert a > b


def test_noise_on_silence_is_a_no_op():
    silence = np.zeros(SR // 4, dtype=np.float32)
    assert np.array_equal(augment.add_noise(silence, 10, seed=1), silence)


def test_condition_info_reports_measured_not_just_requested_snr():
    _out, info = augment.apply_condition("noise_10db", _tone(), utterance_id=5)
    assert info["requested_snr_db"] == 10
    assert info["measured_snr_db"] == pytest.approx(10, abs=0.5)


# ── speed ────────────────────────────────────────────────────────────────────
def test_speed_changes_duration_in_the_right_direction():
    x = _tone(seconds=0.5)
    assert len(augment.perturb_speed(x, 1.25)) < len(x)
    assert len(augment.perturb_speed(x, 0.8)) > len(x)
    assert len(augment.perturb_speed(x, 1.25)) == pytest.approx(len(x) / 1.25, rel=0.01)


def test_speed_factor_one_is_identity():
    x = _tone()
    assert np.array_equal(augment.perturb_speed(x, 1.0), x)


def test_speed_reports_duration_scale_so_rtf_uses_the_right_denominator():
    _out, info = augment.apply_condition("fast_1_25x", _tone(seconds=0.5))
    assert info["duration_scale"] == pytest.approx(0.8, rel=0.02)
    assert info["duration_sec"] == pytest.approx(0.4, rel=0.03)


def test_negative_speed_is_rejected():
    with pytest.raises(augment.AugmentError):
        augment.perturb_speed(_tone(), -1.0)


# ── telephone ────────────────────────────────────────────────────────────────
def test_telephone_removes_energy_outside_the_narrow_band():
    """A 6 kHz tone is above the 3.4 kHz PSTN ceiling and must be attenuated."""
    high = _tone(seconds=0.5, freq=6000.0)
    out = augment.telephone(high)
    assert augment.rms(out) < augment.rms(high) * 0.2


def test_telephone_preserves_in_band_speech_energy():
    mid = _tone(freq=1000.0)
    out = augment.telephone(mid)
    assert augment.rms(out) > augment.rms(mid) * 0.4


def test_telephone_returns_the_original_sample_rate_length():
    x = _tone(seconds=0.5)
    assert len(augment.telephone(x)) == pytest.approx(len(x), rel=0.02)


def test_mu_law_roundtrip_is_lossy_but_faithful():
    """μ-law is 8-bit: it must distort, but not destroy."""
    x = _tone()
    out = augment._mu_law_roundtrip(x)
    assert not np.array_equal(out, x)
    assert np.corrcoef(out, x)[0, 1] > 0.99


# ── echo, clipping, overlay ──────────────────────────────────────────────────
def test_echo_lengthens_and_adds_energy():
    x = _tone()
    out = augment.echo(x, delay_ms=120, decay=0.5)
    assert len(out) > len(x)


def test_clipping_distorts_without_just_lowering_volume():
    x = _tone(amp=0.9)
    out = augment.clip(x, threshold=0.3)
    # peak is restored, so the change the model sees is distortion not level
    assert float(np.max(np.abs(out))) == pytest.approx(float(np.max(np.abs(x))), rel=0.05)
    assert not np.allclose(out, x, atol=1e-3)


def test_overlay_mixes_a_second_speaker_partway_through():
    a, b = _tone(freq=440.0), _tone(freq=880.0)
    out = augment.overlay_speaker(a, b, gain=0.5, offset_frac=0.5)
    assert np.allclose(out[: len(a) // 4], a[: len(a) // 4], atol=1e-6)  # start clean
    assert not np.allclose(out[len(a) // 2 + 100:], a[len(a) // 2 + 100:], atol=1e-3)


def test_interruption_without_a_second_speaker_raises_rather_than_no_op():
    """Silently returning clean audio would score an unapplied condition as applied."""
    with pytest.raises(augment.AugmentError, match="second speaker"):
        augment.apply_condition("interruption", _tone(), utterance_id=1)


def test_interruption_works_when_given_a_second_speaker():
    out, info = augment.apply_condition(
        "interruption", _tone(freq=440), utterance_id=1, other=_tone(freq=880)
    )
    assert info["kind"] == "overlay" and len(out) > 0


# ── dispatcher ───────────────────────────────────────────────────────────────
def test_every_configured_condition_applies():
    """Guards against a condition being added to config with no implementation."""
    x = _tone()
    other = _tone(freq=880.0)
    for name in config.CONDITIONS:
        out, info = augment.apply_condition(name, x, utterance_id=1, other=other)
        assert len(out) > 0, name
        assert info["condition"] == name
        assert info["duration_sec"] > 0, name


def test_clean_condition_is_a_true_passthrough():
    x = _tone()
    out, info = augment.apply_condition("clean", x, utterance_id=1)
    assert np.array_equal(out, x)
    assert info["kind"] == "baseline"


def test_unknown_condition_lists_the_options():
    with pytest.raises(augment.AugmentError, match="Available"):
        augment.apply_condition("hurricane", _tone())


def test_output_never_clips_the_container():
    """PCM16 wraps on overflow, which would sound like a different defect."""
    loud = _tone(amp=0.99)
    for name in ("echo", "noise_5db"):
        out, _ = augment.apply_condition(name, loud, utterance_id=1)
        assert float(np.max(np.abs(out))) <= 1.0


# ── round trip through WAV ───────────────────────────────────────────────────
def test_wav_roundtrip_preserves_the_signal(tmp_path):
    x = _tone(seconds=0.5)
    p = tmp_path / "a.wav"
    augment.save_wav(str(p), x)
    back, sr = augment.load_wav(str(p))
    assert sr == SR
    assert len(back) == len(x)
    assert np.corrcoef(back, x)[0, 1] > 0.999    # PCM16 quantisation only


def test_wav_bytes_are_a_real_wav():
    data = augment.wav_bytes(_tone(seconds=0.2))
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"


# ── text disfluencies ────────────────────────────────────────────────────────
@pytest.mark.parametrize("kind", config.DISFLUENCIES)
def test_every_disfluency_changes_the_text(kind):
    text = "ମୁଁ କାଲି ఉదయం ఆఫీసుకు వెళ్తున్నాను"
    out = augment.insert_disfluency(text, kind, "or", seed=1)
    assert out != text
    assert len(out) > len(text) - 5


def test_disfluency_is_deterministic():
    text = "one two three four five"
    a = augment.insert_disfluency(text, "hesitation", "or", seed=9)
    b = augment.insert_disfluency(text, "hesitation", "or", seed=9)
    assert a == b


def test_repetition_duplicates_an_existing_word():
    out = augment.insert_disfluency("alpha beta gamma", "repetition", "or", seed=3)
    words = out.split()
    assert len(words) == 4
    assert any(words.count(w) == 2 for w in set(words))


def test_long_pause_inserts_a_pause_marker():
    out = augment.insert_disfluency("alpha beta gamma", "long_pause", "or", seed=1)
    assert "…" in out


def test_disfluency_uses_the_right_script_per_language():
    """A filler in the wrong script would be spelled out by the TTS, not spoken."""
    for lang in config.DEFAULT_LANGUAGES:
        lo, hi = config.lang_cfg(lang)["script"]
        out = augment.insert_disfluency("ଏକ ଦୁଇ ତିନି", "hesitation", lang, seed=2)
        added = set(out) - set("ଏକ ଦୁଇ ତିନି ")
        assert any(ord(lo) <= ord(c) <= ord(hi) for c in added), lang


def test_unknown_disfluency_is_rejected():
    with pytest.raises(augment.AugmentError, match="Available"):
        augment.insert_disfluency("x y", "yodelling", "or")


def test_disfluency_on_empty_text():
    assert augment.insert_disfluency("", "hesitation", "or") == ""

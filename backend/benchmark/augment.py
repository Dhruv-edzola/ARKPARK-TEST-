"""
Acoustic, channel and speaker degradations for the controlled track (report §10).

Track A synthesizes clean studio-quality speech, which is not what a deployed ASR
system receives. This module applies reproducible degradations so the report can say
how far accuracy falls under each, and by how much — the robustness dimension of the
readiness score is the *degradation slope*, not the clean number.

Every transform is deterministic: the RNG is seeded from (utterance id, condition),
so a rerun regenerates byte-identical audio and a finding can be re-examined later.

What is honest about these and what is not — stated here because the report must say
it too:

  * ``noise`` is additive white Gaussian at a **measured** SNR. It is the standard,
    reproducible robustness probe, but real field noise is neither white nor
    stationary, so absolute degradation understates a market street.
  * ``speed`` is resampling-based speed perturbation (Ko et al.), which shifts pitch
    along with tempo. That is the conventional ASR augmentation and matches how such
    models are usually trained, but it is not the same as a person simply speaking
    faster at constant pitch.
  * ``telephone`` is a genuine narrowband + G.711 μ-law round trip, which is a close
    model of a real PSTN leg.
  * ``echo``, ``clip`` and ``overlay`` are synthetic approximations of room
    reflection, input overdrive, and a second talker.

None of these substitutes for real audio, which is why Track B exists.

numpy/scipy/soundfile only — no torch, so this module stays importable in the fast
offline suite.
"""

import hashlib
import io
import logging

import numpy as np

from . import config

logger = logging.getLogger(__name__)

TARGET_SR = 16000
_MU = 255.0                 # G.711 μ-law companding parameter
_EPS = 1e-12


class AugmentError(RuntimeError):
    """Raised when a condition cannot be applied."""


# ── seeding ──────────────────────────────────────────────────────────────────
def seed_for(utterance_id, condition: str) -> int:
    """A stable 32-bit seed from (id, condition).

    Uses blake2b rather than hash() because Python's string hashing is salted per
    process, which would make "deterministic" audio differ between runs.
    """
    key = f"{utterance_id}|{condition}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "big")


# ── I/O ──────────────────────────────────────────────────────────────────────
def load_wav(path: str) -> tuple[np.ndarray, int]:
    """Read a WAV as mono float32 in [-1, 1]."""
    import soundfile as sf

    data, sr = sf.read(path, dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.ascontiguousarray(data, dtype=np.float32), int(sr)


def wav_bytes(samples: np.ndarray, sr: int = TARGET_SR) -> bytes:
    """Pack samples into WAV bytes, peak-limited to avoid hard digital clipping."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, _limit(samples), samplerate=sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def save_wav(path: str, samples: np.ndarray, sr: int = TARGET_SR) -> None:
    import soundfile as sf

    sf.write(path, _limit(samples), samplerate=sr, format="WAV", subtype="PCM_16")


def _limit(samples: np.ndarray) -> np.ndarray:
    """Scale back only if the signal would clip. Deliberately not normalising to
    full scale: that would erase the level differences some conditions create."""
    x = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return (x / peak * 0.99).astype(np.float32) if peak > 1.0 else x


# ── measurement helpers ──────────────────────────────────────────────────────
def rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def measured_snr_db(clean: np.ndarray, noisy: np.ndarray) -> float | None:
    """SNR actually achieved, from the residual. Used to verify the request landed."""
    n = min(len(clean), len(noisy))
    if not n:
        return None
    noise = np.asarray(noisy[:n], dtype=np.float64) - np.asarray(clean[:n], dtype=np.float64)
    sr_, nr = rms(clean[:n]), rms(noise)
    if nr <= _EPS or sr_ <= _EPS:
        return None
    return round(20.0 * np.log10(sr_ / nr), 2)


# ── transforms ───────────────────────────────────────────────────────────────
def add_noise(samples: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add white Gaussian noise scaled to hit ``snr_db`` against this signal.

    The noise is scaled from the *signal's own* RMS, so the requested SNR is
    achieved regardless of how loud the utterance is — a fixed noise amplitude
    would silently give quiet utterances a much worse SNR than loud ones and make
    the condition meaningless as a controlled variable.
    """
    x = np.asarray(samples, dtype=np.float32)
    sig = rms(x)
    if sig <= _EPS:
        return x.copy()
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(len(x)).astype(np.float32)
    noise *= (sig / (10 ** (snr_db / 20.0))) / max(rms(noise), _EPS)
    return (x + noise).astype(np.float32)


def perturb_speed(samples: np.ndarray, factor: float, sr: int = TARGET_SR) -> np.ndarray:
    """Resampling-based speed perturbation: >1 faster, <1 slower.

    Pitch shifts with tempo, which is the standard ASR speed-perturbation recipe
    rather than a pure time stretch. Duration changes, so callers must re-measure
    audio duration afterwards or the real-time factor will be computed against the
    wrong denominator.
    """
    if factor <= 0:
        raise AugmentError(f"speed factor must be positive, got {factor}")
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0 or factor == 1.0:
        return x.copy()
    n_out = max(1, int(round(len(x) / factor)))
    src = np.linspace(0.0, len(x) - 1, n_out, dtype=np.float64)
    return np.interp(src, np.arange(len(x)), x).astype(np.float32)


def _mu_law_roundtrip(x: np.ndarray) -> np.ndarray:
    """G.711 μ-law compress → 8-bit quantise → expand.

    Implemented directly rather than via ``audioop``, which was removed from the
    standard library in Python 3.13.
    """
    x = np.clip(np.asarray(x, dtype=np.float64), -1.0, 1.0)
    comp = np.sign(x) * np.log1p(_MU * np.abs(x)) / np.log1p(_MU)
    q = np.round((comp + 1.0) * 127.5)                  # → 0..255
    comp_q = q / 127.5 - 1.0
    expanded = np.sign(comp_q) * ((1.0 + _MU) ** np.abs(comp_q) - 1.0) / _MU
    return expanded.astype(np.float32)


def telephone(samples: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Narrowband PSTN simulation: 300–3400 Hz band-pass, 8 kHz, μ-law, back up.

    Returned at the original rate so downstream preprocessing is unchanged; the
    information lost by the 8 kHz trip does not come back.
    """
    from scipy import signal as sps

    x = np.asarray(samples, dtype=np.float32)
    if x.size < 32:
        return x.copy()

    nyq = sr / 2.0
    hi = min(3400.0, nyq * 0.99)
    sos = sps.butter(4, [300.0 / nyq, hi / nyq], btype="band", output="sos")
    band = sps.sosfilt(sos, x).astype(np.float32)

    narrow = sps.resample_poly(band, 8000, sr).astype(np.float32)
    narrow = _mu_law_roundtrip(narrow)
    return sps.resample_poly(narrow, sr, 8000).astype(np.float32)


def echo(samples: np.ndarray, delay_ms: float = 120.0, decay: float = 0.45,
         sr: int = TARGET_SR, taps: int = 3) -> np.ndarray:
    """Add decaying delayed copies — a crude room reflection."""
    x = np.asarray(samples, dtype=np.float32)
    delay = int(sr * delay_ms / 1000.0)
    if delay <= 0 or x.size == 0:
        return x.copy()
    out = x.astype(np.float32).copy()
    out = np.concatenate([out, np.zeros(delay * taps, dtype=np.float32)])
    for tap in range(1, taps + 1):
        gain = decay ** tap
        if gain < 0.01:
            break
        start = delay * tap
        out[start:start + len(x)] += (x * gain).astype(np.float32)
    return out


def clip(samples: np.ndarray, threshold: float = 0.35) -> np.ndarray:
    """Hard-clip at ±threshold — input overdrive, as from a mishandled mic gain.

    Rescaled back to the original peak afterwards so the degradation the model sees
    is distortion rather than merely a quieter signal.
    """
    x = np.asarray(samples, dtype=np.float32)
    if x.size == 0:
        return x.copy()
    peak = float(np.max(np.abs(x)))
    out = np.clip(x, -threshold, threshold)
    new_peak = float(np.max(np.abs(out)))
    if new_peak > _EPS and peak > _EPS:
        out = out * (peak / new_peak)
    return out.astype(np.float32)


def overlay_speaker(samples: np.ndarray, other: np.ndarray, gain: float = 0.5,
                    offset_frac: float = 0.35) -> np.ndarray:
    """Mix a second talker in partway through — an interruption / crosstalk.

    ``offset_frac`` places the interruption inside the utterance rather than at the
    start, so the model has established context before being talked over.
    """
    x = np.asarray(samples, dtype=np.float32).copy()
    o = np.asarray(other, dtype=np.float32)
    if x.size == 0 or o.size == 0:
        return x
    start = int(len(x) * max(0.0, min(0.95, offset_frac)))
    seg = o[: max(0, len(x) - start)]
    if seg.size:
        x[start:start + len(seg)] += seg * gain
    return x


# ── dispatcher ───────────────────────────────────────────────────────────────
def apply_condition(
    condition: str, samples: np.ndarray, sr: int = TARGET_SR,
    utterance_id=0, other: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Apply a named condition from ``config.CONDITIONS``.

    Returns (samples, info) where info records what was actually done — including
    the *measured* SNR rather than only the requested one, so the report can show
    the degradation was applied as intended.
    """
    if condition not in config.CONDITIONS:
        raise AugmentError(
            f"Unknown condition {condition!r}. Available: "
            f"{', '.join(config.CONDITIONS)}"
        )
    spec = config.CONDITIONS[condition]
    kind, params = spec["kind"], dict(spec["params"])
    seed = seed_for(utterance_id, condition)
    x = np.asarray(samples, dtype=np.float32)
    info = {"condition": condition, "kind": kind, "params": params, "seed": seed}

    if kind == "baseline":
        out = x.copy()
    elif kind == "noise":
        out = add_noise(x, params["snr_db"], seed)
        info["requested_snr_db"] = params["snr_db"]
        info["measured_snr_db"] = measured_snr_db(x, out)
    elif kind == "speed":
        out = perturb_speed(x, params["factor"], sr)
        info["duration_scale"] = round(len(out) / max(1, len(x)), 4)
    elif kind == "telephone":
        out = telephone(x, sr)
    elif kind == "echo":
        out = echo(x, params.get("delay_ms", 120.0), params.get("decay", 0.45), sr)
    elif kind == "clip":
        out = clip(x, params.get("threshold", 0.35))
    elif kind == "overlay":
        if other is None or not len(other):
            # Refusing rather than silently emitting clean audio: a condition that
            # quietly became a no-op would be scored as if it had been applied.
            raise AugmentError(
                "condition 'interruption' needs a second speaker's audio; pass "
                "other=<samples>"
            )
        out = overlay_speaker(x, other, params.get("gain", 0.5))
    else:
        raise AugmentError(f"Unhandled condition kind {kind!r}")

    info["samples_in"] = int(len(x))
    info["samples_out"] = int(len(out))
    info["duration_sec"] = round(len(out) / sr, 3)
    return _limit(out), info


# ── text-level disfluencies ──────────────────────────────────────────────────
# Inserted before synthesis, so the TTS voices them. Per language because a filler
# has to be in the right script to be pronounced rather than spelled out.
_FILLERS = {
    "or": ["ଅଁ", "ଆଁ", "ହଉ"],
    "as": ["আঁ", "উম", "মানে"],
}
_PAUSE = " … "


def insert_disfluency(text: str, kind: str, lang: str, seed: int = 0) -> str:
    """Insert a hesitation, false start, repetition or long pause into ``text``.

    The reference transcript keeps the ORIGINAL text: a disfluency is something a
    speaker produces and a good ASR system should not transcribe as content. Scoring
    against the clean reference is therefore the point — insertions caused by the
    filler count as errors, which is exactly the behaviour under test.
    """
    if kind not in config.DISFLUENCIES:
        raise AugmentError(
            f"Unknown disfluency {kind!r}. Available: {', '.join(config.DISFLUENCIES)}"
        )
    words = (text or "").split()
    if not words:
        return text
    rng = np.random.default_rng(seed)
    fillers = _FILLERS.get(lang) or _FILLERS[config.DEFAULT_LANGUAGES[0]]

    if kind == "hesitation":
        pos = int(rng.integers(1, len(words))) if len(words) > 1 else 0
        words.insert(pos, str(fillers[int(rng.integers(0, len(fillers)))]))
    elif kind == "false_start":
        # Start a word, break off, then say the sentence properly.
        first = words[0]
        stub = first[: max(1, len(first) // 2)]
        words = [stub, str(fillers[0])] + words
    elif kind == "repetition":
        pos = int(rng.integers(0, len(words)))
        words.insert(pos, words[pos])
    elif kind == "long_pause":
        pos = int(rng.integers(1, len(words))) if len(words) > 1 else 1
        return " ".join(words[:pos]) + _PAUSE + " ".join(words[pos:])
    return " ".join(words)

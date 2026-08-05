"""
Central configuration for the benchmark harness.

Loads ``backend/.env`` exactly like the app does (so OPENAI_API_KEY, MODEL_PATH,
SARVAM_API_KEY, HF_TOKEN resolve identically) and defines all endpoints, model
ids, paths, the language code table, the model registry, the difficulty-category
taxonomy, and the evaluation rubric.

Deliberately free of heavy imports (torch / transformers / openai) so the offline
unit tests can import it instantly.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR = Path(__file__).resolve().parent.parent          # .../backend
BENCHMARK_DIR = Path(__file__).resolve().parent               # .../backend/benchmark
DATA_DIR = BENCHMARK_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
TTS_REF_DIR = DATA_DIR / "tts_refs"                           # cached IndicF5 prompt clip
RUNS_DIR = BENCHMARK_DIR / "runs"
SEED_CORPUS = DATA_DIR / "seed_sentences_v3.json"
# Where --check-apis records what each model can actually do. Probing costs a multi-GB
# load, so the answers outlive the process that obtained them and a later --report-only
# render can cite them instead of printing "not available".
CAPABILITIES_FILE = DATA_DIR / "capabilities.json"

# Load backend/.env once, at import. Values are read via os.getenv at call time
# by the ASR / translation / judge modules, so this must happen before those run.
load_dotenv(BACKEND_DIR / ".env")


# ── Language table ────────────────────────────────────────────────────────────
# THE authority on language codes. Every vendor spells these differently and
# nothing outside this table may hardcode a code. Note in particular that Sarvam
# uses the non-standard "od-IN" for Odia rather than the ISO "or-IN".
#
#   indictrans2 : FLORES-200 style tag used by ai4bharat/indictrans2-*
#   sarvam      : BCP-47 code used by Saaras STT / Bulbul TTS
#   conformer   : bare ISO-639-1 id used by indic-conformer-600m-multilingual
#   vaani_repo  : ARTPARK-IISc FastConformer checkpoint, or None where none exists
#   digit_zero  : codepoint of native digit zero, used to fold numerals to ASCII
LANG_EN = "en-IN"
SRC_TAG = "eng_Latn"

LANGUAGES: dict[str, dict] = {
    "or": {
        "name": "Odia",
        "indictrans2": "ory_Orya",
        "sarvam": "od-IN",          # NOT "or-IN" — Sarvam's own spelling
        "conformer": "or",
        "vaani_repo": "ARTPARK-IISc/Vaani-FastConformer-Odia",
        "digit_zero": "୦",     # ୦  U+0B66..U+0B6F
        "script": ("଀", "୿"),
    },
    "as": {
        "name": "Assamese",
        "indictrans2": "asm_Beng",
        "sarvam": "as-IN",
        "conformer": "as",
        "vaani_repo": None,         # ARTPARK publishes no Assamese FastConformer
        "digit_zero": "০",     # ০  U+09E6..U+09EF (Bengali script)
        "script": ("ঀ", "৿"),
    },
}

DEFAULT_LANGUAGES = ["or", "as"]


def lang_cfg(lang: str) -> dict:
    """Look up a language, with a clear error listing what IS supported."""
    try:
        return LANGUAGES[lang]
    except KeyError:
        raise KeyError(
            f"Unknown language {lang!r}. Supported: {', '.join(LANGUAGES)}"
        ) from None


def lang_name(lang: str) -> str:
    return lang_cfg(lang)["name"]


# ── Model registry ────────────────────────────────────────────────────────────
# Each ASR system under test. ``languages`` lets run.py skip a model cleanly for
# a language it cannot serve instead of crashing mid-run. That is what keeps the
# deliberately sparse coverage matrix from failing: only SraVaani serves Assamese.
#
# Colours are slots of a categorical palette validated for
# colour-vision deficiency on ALL pairs in both light and dark mode (worst pair
# CVD ΔE 9.2 light / 9.4 dark, normal-vision 24.0 / 20.9). Assigned in fixed slot
# order and never cycled — colour follows the model, not its rank, so filtering
# the model list must not repaint the survivors. ``colour_dark`` is the same hue
# re-stepped for the dark surface, not an automatic inversion.
MODELS: dict[str, dict] = {
    "sravaani": {
        "label": "SraVaani 1.0",
        # Short form for the wide per-model tables in sections 12 and 13, where three full
        # labels plus the row headers overflow the A4 print width.
        "short": "SraVaani",
        "engine": "sravaani",
        "repo": "ARTPARK-IISc/SraVaani-1.0",
        "languages": ["or", "as"],
        "colour": "#2a78d6",
        "colour_dark": "#3987e5",
        "note": "ARTPARK's multilingual FastConformer (hybrid TDT-CTC, 63 languages)",
    },
    "vaani_odia": {
        "label": "Vaani-FastConformer-Odia",
        "short": "Vaani Odia",
        "engine": "vaani",
        "repo": "ARTPARK-IISc/Vaani-FastConformer-Odia",
        "languages": ["or"],            # a dedicated per-language checkpoint
        "colour": "#c2410c",
        "colour_dark": "#d95926",
        "note": "ARTPARK's dedicated Odia RNNT checkpoint",
    },
    "whisper_odia": {
        "label": "whisper-large-v3-vaani-odia",
        "short": "Whisper Odia",
        "engine": "whisper",
        "repo": "ARTPARK-IISc/whisper-large-v3-vaani-odia",
        "languages": ["or"],
        "colour": "#1baf7a",
        "colour_dark": "#199e70",
        "note": "ARTPARK's Whisper large-v3 Odia fine-tune",
    },
    # Kept registered but off by default. Neither is a subject of this evaluation;
    # they remain so a comparator can be added deliberately via --models.
    "indicconformer": {
        "label": "IndicConformer 600M",
        "short": "IndicConformer",
        "engine": "indicconformer",
        "repo": "ai4bharat/indic-conformer-600m-multilingual",
        "languages": ["or", "as"],
        "colour": "#6d28d9",
        "colour_dark": "#9085e9",
        "note": "AI4Bharat — not an ARTPARK model, not a subject here",
    },
    "sarvam": {
        "label": "Sarvam Saaras v3",
        "short": "Saaras v3",
        "engine": "sarvam",
        "repo": None,                   # hosted API, not a checkpoint
        "languages": ["or", "as"],
        "colour": "#eda100",
        "colour_dark": "#c98500",
        "note": "Hosted STT API — not an ARTPARK model, not a subject here",
    },
}

# The three ARTPARK models under evaluation. Order is report order.
SUBJECT_KEYS = ["sravaani", "vaani_odia", "whisper_odia"]
DEFAULT_MODELS = list(SUBJECT_KEYS)

# SraVaani exposes a hybrid TDT-CTC head; whether the released wrapper lets us select
# between them is verified at load time (see sravaani.available_decoders). The other two
# subjects have a single decode path each.
DEFAULT_DECODERS = ["tdt", "ctc"]
DEFAULT_DECODER = "tdt"


def model_cfg(key: str) -> dict:
    try:
        return MODELS[key]
    except KeyError:
        raise KeyError(
            f"Unknown model {key!r}. Available: {', '.join(MODELS)}"
        ) from None


def model_short(key: str) -> str:
    """Compact label for tables too wide to carry the full name. Falls back to it."""
    cfg = model_cfg(key)
    return cfg.get("short") or cfg["label"]


def models_for(lang: str, keys: list[str]) -> list[str]:
    """Filter a requested model list down to those that support ``lang``."""
    return [k for k in keys if lang in model_cfg(k)["languages"]]


# ── Subject model facts (report §3) ───────────────────────────────────────────
# Card facts per subject, held as literals rather than scraped: two of the three repos
# are gated, so building the report must not depend on an authenticated fetch. Any field
# the card does not state is None and renders as "not stated by ARTPARK" rather than
# being guessed.
#
# Verified against the HuggingFace API on 2026-07-29:
#   * There is NO `Vaani-FastConformer-Multilingual` repository. The ARTPARK-IISc org has
#     20 models; FastConformer exists only for Hindi, Kannada, Malayalam, Odia and Telugu,
#     with no Assamese or Nagamese checkpoint at all. SraVaani-1.0 IS ARTPARK's
#     multilingual FastConformer and is the only one of their models that can serve
#     Assamese. Do not go looking for the other name.
#   * SraVaani-1.0's own card example refers to `ARTPARK-IISc/SraVaani`, which does not
#     resolve. Only `SraVaani-1.0` does.
SUBJECT_MODELS: dict[str, dict] = {
    "sravaani": {
        "repo": "ARTPARK-IISc/SraVaani-1.0",
        "display_name": "SraVaani 1.0",
        "role": "Multilingual FastConformer",
        "publisher": "ARTPARK, Indian Institute of Science (IISc)",
        "task": "Automatic speech recognition (multilingual, Indian languages)",
        "architecture": "FastConformer encoder with a hybrid TDT-CTC decoder",
        "parameters": "~430 million",
        "precision": "FP16",
        "artifact_size": "~900 MB",
        "artifact_format": "TorchScript (model-asr.fp16.ts) loaded via custom modeling "
                           "code (trust_remote_code)",
        "languages_supported": 63,
        "languages_note": "63 Indian languages and dialects. Urdu and Kashmiri are "
                          "explicitly not supported in this release.",
        # config.json states sample_rate 16000; the shipped processor resamples any input
        # rate to it, so a caller does not have to. Read from the repo on 2026-07-29.
        "sampling_rate": "16 kHz (config.json sample_rate; the shipped processor "
                         "resamples other rates itself)",
        "tokenizer": "SentencePiece (tokenizer.model ships in the repo), 5,000 tokens",
        "decoder": "Hybrid TDT-CTC on the card; the released wrapper exposes TDT only",
        "training_data": "~31,255 h pretraining across 105 languages; ~11M audio-image "
                         "pairs for alignment; ~31,270 h transcribed speech for "
                         "fine-tuning across 63 Indian languages",
        "training_corpus": "ARTPARK-IISc/Vaani",
        "intended_use": "Multilingual speech-to-text transcription for Indian languages",
        "license": "MIT",
        "gated": True,
        "published_wer": {"Hindi": 0.124, "Gujarati": 0.190, "Bengali": 0.198,
                          "Marathi": 0.197, "Punjabi": 0.202, "Garo": 0.095,
                          "Kurumali": 0.113},
        "published_wer_note": "From the model card. ARTPARK publishes no figures for "
                              "Odia or Assamese, so there is no vendor baseline to "
                              "reproduce for the languages tested here.",
        "stated_limitations": [
            "Fine-tuning data volume varies significantly across languages.",
            "Low-resource languages show lower recognition accuracy.",
            "Urdu and Kashmiri are not supported in this release.",
        ],
        "notes": "Also published as ARTPARK-IISc/SraVaani-0.5-live, a streaming variant "
                 "referenced in the deployment section but not benchmarked here. The "
                 "repo also carries a machine-readable eval result: Hindi WER 10.9% on "
                 "Vaani-Benchmark-V1.0, dated 2026-07-20, which differs from the 12.4% "
                 "in the card's own table — worth reconciling. Two release facts read "
                 "from the shipped source rather than the prose: the wrapper is TDT-only "
                 "(no path to the advertised CTC head), and its Hypothesis.score is a "
                 "dataclass default that transcribe never assigns, so it is always 0.0.",
    },
    "vaani_odia": {
        "repo": "ARTPARK-IISc/Vaani-FastConformer-Odia",
        "display_name": "Vaani-FastConformer-Odia",
        "role": "Dedicated Odia checkpoint",
        "publisher": "ARTPARK, Indian Institute of Science (IISc)",
        "task": "Automatic speech recognition (Odia)",
        "architecture": "FastConformer encoder with an RNN-Transducer decoder "
                        "(EncDecRNNTBPEModel)",
        # The card was read on 2026-07-29 with an accepted-gate token: it genuinely states
        # no parameter count, no sampling rate and no training-data volume. These stay
        # None because ARTPARK does not state them — not because we could not read it.
        "parameters": None,
        "precision": None,
        "artifact_size": "~1.75 GB (single .nemo checkpoint)",   # measured from the repo
        "artifact_format": "NeMo checkpoint (Vaani-FastConformer-Odia.nemo)",
        "languages_supported": 1,
        "languages_note": "Odia only. ARTPARK publishes sibling FastConformers for "
                          "Hindi, Kannada, Malayalam and Telugu, but none for Assamese.",
        "sampling_rate": None,
        "tokenizer": "BPE (byte-pair encoding), vocab size not stated",
        "decoder": "RNN-Transducer (RNNT)",
        "training_data": None,
        "training_corpus": "ARTPARK-IISc/Vaani",
        "intended_use": "Odia speech-to-text transcription",
        "license": "MIT",
        "gated": True,
        "published_wer": {},
        "published_wer_note": "The card publishes no word error rate for Odia, so there "
                              "is no vendor baseline to reproduce.",
        "stated_limitations": [],
        "notes": "The card is a five-line usage snippet: EncDecRNNTBPEModel.from_pretrained "
                 "then transcribe(..., return_hypotheses=True). It states no parameter "
                 "count, sampling rate or training volume. Requires nemo_toolkit[asr] to "
                 "load. Cites the VAANI paper (arXiv:2603.28714).",
    },
    "whisper_odia": {
        "repo": "ARTPARK-IISc/whisper-large-v3-vaani-odia",
        "display_name": "whisper-large-v3-vaani-odia",
        "role": "Whisper fine-tune, Odia",
        "publisher": "ARTPARK, Indian Institute of Science (IISc)",
        "task": "Automatic speech recognition (Odia)",
        "architecture": "Whisper large-v3 encoder-decoder transformer, fine-tuned from "
                        "openai/whisper-large-v3",
        "parameters": "~2 billion",
        "precision": None,
        "artifact_size": "~6 GB (two safetensors shards)",
        "artifact_format": "safetensors, standard transformers checkpoint",
        "languages_supported": 1,
        "languages_note": "Fine-tuned for Odia. The base model is multilingual, but this "
                          "checkpoint is published for Odia.",
        "sampling_rate": "16 kHz (Whisper feature extractor default; not stated on the "
                         "card)",
        "tokenizer": "Whisper BPE tokenizer (multilingual, 51,866 tokens)",
        "decoder": "Autoregressive transformer decoder",
        "training_data": None,
        "training_corpus": "ARTPARK-IISc/Vaani",
        "intended_use": "Odia speech-to-text transcription",
        "license": "Apache 2.0",
        "gated": False,                 # the only one of the three that is public
        "published_wer": {},
        "published_wer_note": "The card reports no word error rate.",
        "stated_limitations": [],
        "notes": "The card's example sets forced_decoder_ids to None on both the config "
                 "and the generation config, and uses chunk_length_s=30 — which "
                 "affects how long utterances are handled.",
    },
}


def subject_cfg(key: str) -> dict:
    try:
        return SUBJECT_MODELS[key]
    except KeyError:
        raise KeyError(
            f"No subject-model facts for {key!r}. Known: {', '.join(SUBJECT_MODELS)}"
        ) from None


# ── Real-audio track (Track B) ────────────────────────────────────────────────
# ARTPARK's own transcribed field recordings — the model's actual training domain.
# Per-language configs with OFFICIAL train/validation/test splits, so we evaluate
# on `test` rather than inventing a holdout.
#
# Vaani-Benchmark-V1.0 looks like the obvious choice but is HINDI ONLY and cannot
# serve these languages. Do not switch to it.
REAL_DATA_REPO = "ARTPARK-IISc/Vaani-transcription-part"
REAL_DATA_SPLIT = "test"
# Transcribed hours and official test-split sizes, verified 2026-07-29.
REAL_DATA_COVERAGE = {
    "or": {"config": "Odia", "hours": 52.56, "test_utterances": 2959},
    "as": {"config": "Assamese", "hours": 30.35, "test_utterances": 2461},
}
# The dataset provides: audio, language, gender, state, district, transcript,
# referenceImage. district/state are what make accent and dialect analysis possible at
# all, and gender is a free extra axis.
DEFAULT_REAL_N = 150                # utterances per language from the test split


# ── Content domains (Track A corpus) ──────────────────────────────────────────
# Editorial, not inferred: each corpus sentence stores its domain tag.
DOMAINS = [
    "conversation",
    "healthcare",
    "navigation",
    "banking",
    "education",
    "government",
    "emergency",
    "general",
]

# ── Acoustic / channel conditions (Track A) ───────────────────────────────────
# Applied to the clean synthesized audio. "clean" must stay first — it is the
# baseline every degradation is measured against.
CONDITIONS = {
    "clean":        {"label": "Clean", "kind": "baseline", "params": {}},
    "noise_20db":   {"label": "Noise 20 dB SNR", "kind": "noise", "params": {"snr_db": 20}},
    "noise_10db":   {"label": "Noise 10 dB SNR", "kind": "noise", "params": {"snr_db": 10}},
    "noise_5db":    {"label": "Noise 5 dB SNR", "kind": "noise", "params": {"snr_db": 5}},
    "fast_1_25x":   {"label": "Fast speech 1.25x", "kind": "speed", "params": {"factor": 1.25}},
    "slow_0_8x":    {"label": "Slow speech 0.8x", "kind": "speed", "params": {"factor": 0.8}},
    "telephone":    {"label": "Telephone band 8 kHz + μ-law", "kind": "telephone", "params": {}},
    "echo":         {"label": "Echo 120 ms", "kind": "echo",
                     "params": {"delay_ms": 120, "decay": 0.45}},
    "clipped":      {"label": "Clipped 0.35", "kind": "clip", "params": {"threshold": 0.35}},
    "interruption": {"label": "Overlapping speaker", "kind": "overlay", "params": {"gain": 0.5}},
}
BASELINE_CONDITION = "clean"
DEFAULT_CONDITIONS = ["clean", "noise_10db", "fast_1_25x", "telephone"]

# Text-level disfluencies, inserted before synthesis.
DISFLUENCIES = ["hesitation", "false_start", "repetition", "long_pause"]

# ── Error taxonomy (report §9) ────────────────────────────────────────────────
# Content categories come from corpus tags, condition categories from the applied
# augmentation, surface categories from the transcript comparison.
ERROR_CATEGORIES = [
    # content
    "code_mixed_english", "script_switching", "currency", "dates",
    "phone_numbers", "addresses", "proper_nouns", "medical_terminology",
    "technical_terminology", "rare_vocabulary", "numbers",
    # speech production
    "hesitations", "false_starts", "long_pauses", "fast_speech", "slow_speech",
    # channel / acoustic
    "background_noise", "telephone_quality", "echo", "clipped_audio",
    "speaker_interruptions",
    # speaker (Track B only)
    "accent_variation", "dialect_variation",
]

# ── Production readiness score (report §13) ───────────────────────────────────
# Weighted to 100. Changing a weight changes the verdict, so it is a visible edit
# here rather than logic buried in rubric.py.
READINESS_WEIGHTS = {
    "recognition_accuracy": 25,
    "robustness":           15,
    "latency":              15,
    "failure_modes":        12,
    "confidence_calibration": 10,
    "language_coverage":    10,
    "memory_usage":          8,
    "gpu_utilisation":       5,
}

READINESS_CRITERIA = [
    ("recognition_accuracy",   "Recognition accuracy"),
    ("robustness",             "Robustness under degradation"),
    ("latency",                "Latency"),
    ("failure_modes",          "Failure modes"),
    ("confidence_calibration", "Confidence calibration"),
    ("language_coverage",      "Language coverage"),
    ("memory_usage",           "Memory usage"),
    ("gpu_utilisation",        "GPU utilisation"),
]

READINESS_BANDS = [
    (80, "Ready for Production"),
    (60, "Suitable with Improvements"),
    (0,  "Research Only"),
]

# Real speech is the deployment reality, so Track B dominates the accuracy score.
TRACK_WEIGHTS = {"B": 0.7, "A": 0.3}

# Robustness scores the DEGRADATION, not the clean baseline: a model that is
# excellent on clean audio and collapses at 10 dB SNR is not production ready.
# Relative WER increase from clean to the worst condition at which we score zero.
ROBUSTNESS_ZERO_AT = 2.0            # worst-condition WER 3x the clean WER → 0

# Language coverage scores the SPREAD, because averaging hides a broken language.
COVERAGE_SPREAD_ZERO_AT = 0.25      # 25 absolute WER points between best/worst → 0

# Deployment budgets used by the memory / GPU dimensions.
MEMORY_BUDGET_MB = 4096             # a commodity inference container
VRAM_BUDGET_MB = 8192               # a single mid-range accelerator
# Memory earns full marks at or below this fraction of the budget, falling to zero at
# 100% of it. A straight 1 - used/budget would only award full marks at zero bytes,
# which no model can achieve, so every model would be silently docked a few points.
MEMORY_FULL_MARKS_FRACTION = 0.5

# ── Deployment targets (report §12) ───────────────────────────────────────────
# Latency budgets are end-to-end ASR budgets for the use case, not model RTF.
DEPLOYMENT_TARGETS = [
    {"key": "call_centre", "label": "Call centres",
     "latency_budget_ms": 300, "streaming": True,
     "hardware": "GPU per ~20 concurrent channels, or CPU pool with batching",
     "notes": "Barge-in and turn-taking make partial-hypothesis latency the "
              "binding constraint, not final-transcript WER."},
    {"key": "ivr", "label": "IVR systems",
     "latency_budget_ms": 500, "streaming": True,
     "hardware": "Shared GPU; short utterances dominate",
     "notes": "Short constrained responses; digit and numeral accuracy matters "
              "far more than open-domain WER."},
    {"key": "healthcare", "label": "Healthcare",
     "latency_budget_ms": 2000, "streaming": False,
     "hardware": "On-premise GPU for data residency",
     "notes": "Medical terminology and numeric accuracy are safety-critical; "
              "confidence must be trustworthy enough to route for review."},
    {"key": "emergency", "label": "Emergency response",
     "latency_budget_ms": 300, "streaming": True,
     "hardware": "Redundant GPU with hot standby",
     "notes": "Worst-case latency and noise robustness matter more than mean "
              "accuracy; degraded channels are the norm, not the exception."},
    {"key": "government", "label": "Government services",
     "latency_budget_ms": 1000, "streaming": False,
     "hardware": "On-premise or sovereign cloud",
     "notes": "Language coverage breadth and auditability dominate; batch "
              "transcription is usually acceptable."},
    {"key": "voice_assistant", "label": "Voice assistants",
     "latency_budget_ms": 200, "streaming": True,
     "hardware": "Edge NPU/GPU or low-latency cloud",
     "notes": "Perceived responsiveness is the product; a 200 ms budget rules "
              "out anything that cannot stream."},
    {"key": "cloud", "label": "Cloud deployment",
     "latency_budget_ms": 1000, "streaming": False,
     "hardware": "Autoscaling GPU pool, batched",
     "notes": "Throughput per accelerator and cold-start time drive unit cost."},
    {"key": "edge", "label": "Edge / offline deployment",
     "latency_budget_ms": 1000, "streaming": False,
     "hardware": "CPU-only or Jetson-class device, no network",
     "notes": "The ~900 MB FP16 artifact and peak RAM are the gating constraints; "
              "TorchScript packaging helps here."},
]

# ── Confidence analysis (report §7) ───────────────────────────────────────────
CONFIDENCE_BINS = 10                # reliability-diagram / ECE bin count
HIGH_CONFIDENCE = 0.80              # above this AND wrong = a dangerous failure
LOW_CONFIDENCE = 0.50               # below this AND correct = wasted caution
# A transcript counts as "correct" for calibration when WER is at or under this.
CALIBRATION_CORRECT_WER = 0.10
# How far apart mean confidence on correct vs incorrect output must be before the score
# is usable for routing. A gap of a few hundredths is technically positive but useless:
# with confidences clustered near 0.85, no threshold separates the two populations, and
# calling that "discriminating" would license a recommendation the data cannot support.
CONFIDENCE_STRONG_GAP = 0.15
CONFIDENCE_WEAK_GAP = 0.05


# ── IndicTrans2 (ground truth + back-translation) ──────────────────────────────
# Distilled variants by default — ~200M vs 1.1B, a large speed win at close
# quality. Override with INDICTRANS2_SIZE=1B for a heavier Colab run.
_IT2_SIZE = os.getenv("INDICTRANS2_SIZE", "dist").strip().lower()
if _IT2_SIZE == "1b":
    IT2_EN_INDIC = "ai4bharat/indictrans2-en-indic-1B"
    IT2_INDIC_EN = "ai4bharat/indictrans2-indic-en-1B"
else:
    IT2_EN_INDIC = "ai4bharat/indictrans2-en-indic-dist-200M"
    IT2_INDIC_EN = "ai4bharat/indictrans2-indic-en-dist-200M"

IT2_NUM_BEAMS = 5
IT2_MAX_LENGTH = 256

# ── IndicF5 (speech synthesis) ────────────────────────────────────────────────
# IndicF5 is voice-cloning style: it needs a reference clip + that clip's exact
# transcript. We use ONE clip for both target languages — it is cross-lingual,
# so a single speaker renders Odia and Assamese alike. That is deliberate
# experimental control: cross-language WER differences cannot be blamed on voice.
INDICF5_REPO = "ai4bharat/IndicF5"
INDICF5_REF_FILE = "prompts/PAN_F_HAPPY_00001.wav"
# Exact transcript of INDICF5_REF_FILE, from the IndicF5 model card. Must match
# the clip character-for-character or synthesis quality degrades.
INDICF5_REF_TEXT = "ਭਹੰਪੀ ਵਿੱਚ ਸਮਾਰਕਾਂ ਦੇ ਭਵਨ ਨਿਰਮਾਣ ਕਲਾ ਦੇ ਵੇਰਵੇ ਗੁੰਝਲਦਾਰ ਅਤੇ ਹੈਰਾਨ ਕਰਨ ਵਾਲੇ ਹਨ, ਜੋ ਮੈਨੂੰ ਖੁਸ਼ ਕਰਦੇ ਹਨ।"
INDICF5_SAMPLE_RATE = 24000

# ── Sarvam AI ───────────────────────────────────────────────────────────────
SARVAM_BASE_URL = "https://api.sarvam.ai"
SARVAM_TRANSLATE_URL = f"{SARVAM_BASE_URL}/translate"
SARVAM_TTS_URL = f"{SARVAM_BASE_URL}/text-to-speech"
SARVAM_STT_URL = f"{SARVAM_BASE_URL}/speech-to-text"
SARVAM_AUTH_HEADER = "api-subscription-key"

SARVAM_TTS_MODEL = "bulbul:v3"
SARVAM_STT_MODEL = "saaras:v3"

# Bulbul has no Assamese voice — this is why IndicF5 synthesizes instead. Kept
# because sarvam.tts remains available as an Odia fallback and for --check-apis.
SARVAM_TTS_LANGUAGES = ["or"]

# ── OpenAI (semantic judge only) ──────────────────────────────────────────────
JUDGE_MODEL = "gpt-4o"

# ── Run defaults ──────────────────────────────────────────────────────────────
DEFAULT_N = 25             # per language; the v3 corpus holds 65
DEFAULT_WORKERS = 1        # ASR is lock-serialized anyway, so >1 mostly adds RAM
SAMPLE_SEED = 42           # fixed → reproducible stratified samples
MAX_TTS_CHARS = 1500
MEANING_THRESHOLD = 80     # judge score at/above which a transcript "preserved the meaning"

# ── Difficulty categories ─────────────────────────────────────────────────────
# Every sampled sentence is tagged with zero or more of these (heuristics live in
# dataset.py). Stratified sampling and the report both key off this list.
#
# Thresholds are tuned for the v2 corpus, whose sentences are long and
# conversational (15-35 words). The old short<=5 / long>=15 cutoffs would have
# tagged nearly everything "long" and left "short" empty.
SHORT_MAX_WORDS = 12
LONG_MIN_WORDS = 25
# Clause-boundary markers (commas + conjunctions) needed for "multi_clause".
# Tuned empirically against the v2 corpus: 4 tags 27% of sentences, which
# discriminates usefully. A threshold of 2 tags 87% and is worthless as a filter.
MULTI_CLAUSE_MIN = 4

CATEGORIES = [
    "has_number",     # digits / quantities / dates / prices
    "named_entity",   # proper nouns (people, places, brands)
    "question",       # interrogative
    "short",          # <= SHORT_MAX_WORDS words
    "long",           # >= LONG_MIN_WORDS words
    "multi_clause",   # several clauses joined — tests long-range coherence
    "code_mixed",     # embedded technical / English-loan terms
    "plain",          # none of the above stress markers
]

# Failure taxonomy the GPT-4o judge must choose from (kept in sync with judge.py).
FAILURE_CATEGORIES = [
    "numbers",
    "named_entity",
    "phonetic_confusion",
    "truncation",
    "code_mixing",
    "grammar",
    "none",
]

# ── Evaluation rubric ─────────────────────────────────────────────────────────
# Weighted to 100. rubric.py turns an aggregate into these scores; report.py only
# renders them. Changing a weight changes the verdict, so they live here.
# WER at or above this scores zero on the accuracy criterion.
WER_ZERO_AT = 0.5

# Real-time factor (ASR seconds per audio second) → fraction of the latency
# points earned. First band whose ceiling the median RTF is under wins. Banded
# rather than continuous so ordinary measurement noise cannot move the score.
# Past 4x real time the model earns nothing: at that point it is not merely slow,
# it is unusable for anything interactive, and a consolation score would misreport
# that.
LATENCY_BANDS = [
    (0.30, 1.00),   # comfortably faster than real time
    (0.60, 0.80),
    (1.00, 0.60),   # roughly real time
    (2.00, 0.33),
    (4.00, 0.10),
    (float("inf"), 0.00),
]

# Per-category verdict thresholds, on meaning-preservation rate.
CATEGORY_PASS = 0.90
CATEGORY_PARTIAL = 0.70



# ── Credentials ───────────────────────────────────────────────────────────────
def get_sarvam_key() -> str:
    """Return the Sarvam API key or raise a clear error if unset."""
    key = os.getenv("SARVAM_API_KEY", "").strip()
    if not key:
        raise EnvironmentError(
            "SARVAM_API_KEY not set. Add it to backend/.env "
            "(get one at https://dashboard.sarvam.ai/)."
        )
    return key


def has_openai_key() -> bool:
    return bool(os.getenv("OPENAI_API_KEY", "").strip())


def has_sarvam_key() -> bool:
    return bool(os.getenv("SARVAM_API_KEY", "").strip())


def has_hf_token() -> bool:
    """IndicConformer, IndicF5 and Vaani are all gated repos."""
    return bool((os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or "").strip())

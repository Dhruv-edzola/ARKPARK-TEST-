"""
Central configuration for the benchmark harness.

Loads ``backend/.env`` exactly like the app does (so OPENAI_API_KEY, MODEL_PATH,
SARVAM_API_KEY resolve identically) and defines all endpoints, model ids, paths,
and the difficulty-category taxonomy used for stratified sampling + reporting.

Deliberately free of heavy imports (torch / nemo / openai) so the offline unit
tests can import it instantly.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ── Paths ─────────────────────────────────────────────────────────────────────
BACKEND_DIR = Path(__file__).resolve().parent.parent          # .../backend
BENCHMARK_DIR = Path(__file__).resolve().parent               # .../backend/benchmark
DATA_DIR = BENCHMARK_DIR / "data"
CACHE_DIR = DATA_DIR / "cache"
RUNS_DIR = BENCHMARK_DIR / "runs"
SEED_CORPUS = DATA_DIR / "seed_sentences.json"

# Load backend/.env once, at import. Values are read via os.getenv at call time
# by model.py / llm.py, so this must happen before those are invoked.
load_dotenv(BACKEND_DIR / ".env")

# ── Sarvam AI ───────────────────────────────────────────────────────────────
SARVAM_BASE_URL = "https://api.sarvam.ai"
SARVAM_TRANSLATE_URL = f"{SARVAM_BASE_URL}/translate"
SARVAM_TTS_URL = f"{SARVAM_BASE_URL}/text-to-speech"
SARVAM_STT_URL = f"{SARVAM_BASE_URL}/speech-to-text"
SARVAM_AUTH_HEADER = "api-subscription-key"

SARVAM_TTS_MODEL = "bulbul:v3"
SARVAM_STT_MODEL = "saaras:v3"

LANG_EN = "en-IN"
LANG_TE = "te-IN"

# ── OpenAI (judge; the pipeline's own translate uses llm.py) ─────────────────
JUDGE_MODEL = "gpt-4o"

# ── Run defaults ──────────────────────────────────────────────────────────────
DEFAULT_N = 25             # lighter default run; bump with --n 50 once stable
DEFAULT_WORKERS = 1        # serial: transcribe is lock-serialized anyway, so >1 only
                           # multiplies peak RAM / CPU load with ~no throughput gain
SAMPLE_SEED = 42            # fixed → reproducible stratified samples
MAX_TTS_CHARS = 1500       # bulbul input ceiling; our sentences are far shorter
MEANING_THRESHOLD = 80     # judge score at/above which a transcript "preserved the meaning";
                           # drives the meaning-preserving / number / entity accuracy metrics

# ── Difficulty categories ─────────────────────────────────────────────────────
# Every sampled sentence is tagged with zero or more of these (heuristics live in
# dataset.py). Stratified sampling and the report both key off this list.
CATEGORIES = [
    "has_number",     # digits / quantities / dates / prices
    "named_entity",   # proper nouns (people, places, brands)
    "question",       # interrogative
    "short",          # <= 5 words
    "long",           # >= 15 words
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

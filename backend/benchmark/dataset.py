"""
Source and categorize the English sentence pool.

Primary source is the bundled, public-domain ``data/seed_sentences.json`` (fully
reproducible, no credentials). Pass a ``source_url`` to append sentences from any
public raw text list (one sentence per line) — it is cached under data/cache/.

Category tagging is deterministic heuristics (no API calls), so stratified
sampling is reproducible for a fixed seed.
"""

import json
import random
import re
from pathlib import Path
from typing import Optional

from . import config

_WORD_RE = re.compile(r"[A-Za-z']+")
_NUMBER_RE = re.compile(r"\d")
# A capitalized word (Titlecase, 3+ letters). Sentence-initial words are excluded
# by the caller, so a match after the first token signals a likely proper noun.
_PROPER_NOUN_RE = re.compile(r"^[A-Z][a-z]{2,}$")
_PUNCT_STRIP = ".,!?;:\"'()[]{}"
# Common English tech / loan words Telugu speakers code-mix in daily speech.
_CODE_MIXED_TERMS = {
    "app", "apps", "software", "laptop", "charger", "email", "internet",
    "password", "link", "online", "server", "website", "document", "computer",
    "instagram", "whatsapp", "printer", "ink", "screen", "recharge", "mobile",
    "plan", "download", "update", "file", "photo", "location", "battery",
    "highway", "ticket", "counter", "guitar",
}
_SHORT_MAX_WORDS = 5
_LONG_MIN_WORDS = 15


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def tag_categories(sentence: str) -> list[str]:
    """
    Return the difficulty categories a sentence belongs to (see config.CATEGORIES).
    A sentence always gets at least one tag ("plain" if no stress markers apply).
    """
    tags: list[str] = []
    words = _words(sentence)
    n_words = len(words)

    if _NUMBER_RE.search(sentence):
        tags.append("has_number")

    # Proper noun anywhere after the first word (crude but deterministic):
    # a Titlecase token past position 0 that isn't a sentence restart.
    tokens = sentence.split()
    for tok in tokens[1:]:
        if _PROPER_NOUN_RE.match(tok.strip(_PUNCT_STRIP)):
            tags.append("named_entity")
            break

    if sentence.strip().endswith("?"):
        tags.append("question")

    if n_words <= _SHORT_MAX_WORDS:
        tags.append("short")
    if n_words >= _LONG_MIN_WORDS:
        tags.append("long")

    if any(w.lower() in _CODE_MIXED_TERMS for w in words):
        tags.append("code_mixed")

    if not tags:
        tags.append("plain")
    return tags


def load_pool(source_url: Optional[str] = None) -> list[str]:
    """
    Load the sentence pool: bundled seed corpus, plus any lines from an optional
    public raw-text URL (cached). Deduplicated, order preserved.
    """
    raw = json.loads(Path(config.SEED_CORPUS).read_text(encoding="utf-8"))
    sentences: list[str] = list(raw["sentences"])

    if source_url:
        sentences.extend(_load_from_url(source_url))

    seen: set[str] = set()
    unique: list[str] = []
    for s in sentences:
        s = s.strip()
        if s and s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


def _load_from_url(source_url: str) -> list[str]:
    """Fetch a public one-sentence-per-line text file, caching the raw body."""
    import hashlib

    import requests

    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = config.CACHE_DIR / (hashlib.sha1(source_url.encode()).hexdigest() + ".txt")
    if cache_file.exists():
        body = cache_file.read_text(encoding="utf-8")
    else:
        resp = requests.get(source_url, timeout=30)
        resp.raise_for_status()
        body = resp.text
        cache_file.write_text(body, encoding="utf-8")
    return [line.strip() for line in body.splitlines() if line.strip()]


def sample(
    n: int,
    source_url: Optional[str] = None,
    seed: int = config.SAMPLE_SEED,
    categories: Optional[list[str]] = None,
) -> list[dict]:
    """
    Return ``n`` sentences as records ``{"id", "english", "categories"}``,
    stratified so every category is represented as evenly as the pool allows.

    Deterministic for a fixed seed. If ``categories`` is given, only sentences
    carrying at least one of those tags are eligible.
    """
    pool = load_pool(source_url)
    tagged = [(s, tag_categories(s)) for s in pool]

    if categories:
        wanted = set(categories)
        tagged = [(s, tags) for s, tags in tagged if wanted & set(tags)]

    if not tagged:
        raise ValueError("No sentences match the requested categories.")

    rng = random.Random(seed)

    # Round-robin across category buckets for even coverage, then top up randomly.
    buckets: dict[str, list[str]] = {c: [] for c in config.CATEGORIES}
    for s, tags in tagged:
        for t in tags:
            buckets[t].append(s)
    for c in buckets:
        rng.shuffle(buckets[c])

    chosen: list[str] = []
    chosen_set: set[str] = set()
    active = [c for c in config.CATEGORIES if buckets[c]]
    idx = 0
    # Round-robin pull until we hit n or exhaust buckets.
    while len(chosen) < n and active:
        cat = active[idx % len(active)]
        picked = None
        while buckets[cat]:
            cand = buckets[cat].pop()
            if cand not in chosen_set:
                picked = cand
                break
        if picked is not None:
            chosen.append(picked)
            chosen_set.add(picked)
        else:
            active.remove(cat)
            idx -= 1  # don't skip the next bucket after removal
        idx += 1

    # Top up if round-robin under-filled (e.g. tiny pool with duplicates removed).
    if len(chosen) < n:
        leftovers = [s for s, _ in tagged if s not in chosen_set]
        rng.shuffle(leftovers)
        chosen.extend(leftovers[: n - len(chosen)])

    chosen = chosen[:n]
    return [
        {"id": i, "english": s, "categories": tag_categories(s)}
        for i, s in enumerate(chosen)
    ]

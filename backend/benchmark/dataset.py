"""
Source and categorize the English sentence pool.

Primary source is the bundled corpus at ``config.SEED_CORPUS`` (fully reproducible,
no credentials). Pass a ``source_url`` to append sentences from any public raw
text list (one sentence per line) — it is cached under data/cache/.

Category tagging is deterministic heuristics (no API calls), so stratified
sampling is reproducible for a fixed seed. The same English pool feeds every
target language, so a given (n, seed) yields identical ids across languages and
per-language results line up row for row.

Note that all tagging runs on the ENGLISH source, never on translated target text
— which is why the Latin-only word regex here is correct rather than a bug.
"""

import json
import random
import re
from pathlib import Path
from typing import Optional

from . import config

_WORD_RE = re.compile(r"[A-Za-z']+")
_NUMBER_RE = re.compile(r"\d")
# A Titlecase word (capital + at least one lowercase letter). Deliberately does
# NOT match ALL-CAPS tokens like OTP / PDF / UPI — those are code-mixed tech
# terms, not named entities, and are caught by _CODE_MIXED_TERMS instead.
_PROPER_NOUN_RE = re.compile(r"^[A-Z][a-z]+$")
_PUNCT_STRIP = ".,!?;:\"'()[]{}"

# Capitalized words that merely start a sentence and signal nothing. Without this
# every sentence would look like it contained a proper noun; with it, a Titlecase
# first token IS meaningful (the corpus has sentences opening on a name, e.g.
# "Ramesh told me...", which the old "skip token 0" rule missed entirely).
_SENTENCE_OPENERS = {
    "a", "although", "an", "and", "are", "as", "at", "because", "but", "can",
    "could", "did", "do", "does", "everybody", "for", "from", "has", "have",
    "he", "how", "however", "i", "if", "in", "is", "it", "may", "might", "my",
    "nobody", "of", "on", "once", "or", "our", "please", "she", "should", "so",
    "somebody", "tell", "that", "the", "their", "there", "they", "this", "to",
    "we", "what", "when", "where", "whether", "which", "while", "who", "why",
    "will", "with", "would", "you", "your",
}

# Common English tech / loan words Indian-language speakers code-mix in daily
# speech. Matched case-insensitively, so OTP/PDF/UPI are covered here.
_CODE_MIXED_TERMS = {
    "app", "apps", "software", "laptop", "charger", "email", "internet",
    "password", "link", "online", "server", "website", "document", "computer",
    "instagram", "whatsapp", "printer", "ink", "screen", "recharge", "mobile",
    "plan", "download", "update", "file", "photo", "location", "battery",
    "highway", "ticket", "counter", "guitar",
    # v2 additions — the vocabulary of everyday phone conversations
    "otp", "pdf", "upi", "browser", "tab", "log", "login", "message", "sms",
    "call", "video", "network", "connection", "payment", "account", "booking",
    "refund", "customer", "support", "gmail", "youtube", "google", "zoom",
    "wifi", "sim", "data", "charge", "scan", "code", "app-based", "smartphone",
}

# Tokens that mark a clause boundary. multi_clause counts these plus commas.
_CLAUSE_MARKERS = {
    "and", "but", "so", "or", "because", "although", "though", "which", "that",
    "if", "when", "while", "since", "whether", "unless", "after", "before",
    "whereas", "however",
}


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def _clause_score(sentence: str, words: list[str]) -> int:
    """Number of clause boundaries: commas plus subordinating/coordinating words."""
    return sentence.count(",") + sum(1 for w in words if w.lower() in _CLAUSE_MARKERS)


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

    # A Titlecase token anywhere, skipping bare sentence-openers.
    for tok in sentence.split():
        stripped = tok.strip(_PUNCT_STRIP)
        if _PROPER_NOUN_RE.match(stripped) and stripped.lower() not in _SENTENCE_OPENERS:
            tags.append("named_entity")
            break

    if sentence.strip().endswith("?"):
        tags.append("question")

    if n_words <= config.SHORT_MAX_WORDS:
        tags.append("short")
    if n_words >= config.LONG_MIN_WORDS:
        tags.append("long")

    if _clause_score(sentence, words) >= config.MULTI_CLAUSE_MIN:
        tags.append("multi_clause")

    if any(w.lower() in _CODE_MIXED_TERMS for w in words):
        tags.append("code_mixed")

    if not tags:
        tags.append("plain")
    return tags


def load_entries(source_url: Optional[str] = None) -> list[dict]:
    """Load the corpus as ``{text, domain, stressors}`` entries, deduplicated.

    Accepts both corpus formats. v3 entries are objects carrying an explicit
    ``domain`` and ``stressors`` list — those are editorial judgements that cannot be
    inferred from the text, and the error analysis needs to attribute a failure to a
    named stressor rather than guess at one. v2 and earlier stored bare strings, and
    URL-sourced lines are bare strings too; both are accepted and default to the
    ``general`` domain with no declared stressors.
    """
    raw = json.loads(Path(config.SEED_CORPUS).read_text(encoding="utf-8"))
    items: list = list(raw["sentences"])
    if source_url:
        items.extend(_load_from_url(source_url))

    seen: set[str] = set()
    entries: list[dict] = []
    for item in items:
        if isinstance(item, str):
            text, domain, stressors = item.strip(), "general", []
        else:
            text = (item.get("text") or "").strip()
            domain = item.get("domain") or "general"
            stressors = list(item.get("stressors") or [])
        if not text or text in seen:
            continue
        seen.add(text)
        entries.append({"text": text, "domain": domain, "stressors": stressors})
    return entries


def load_pool(source_url: Optional[str] = None) -> list[str]:
    """The corpus as bare sentence strings. Kept for callers that only need text."""
    return [e["text"] for e in load_entries(source_url)]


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
    language: Optional[str] = None,
    domains: Optional[list[str]] = None,
) -> list[dict]:
    """
    Return ``n`` sentences as records
    ``{"id", "english", "categories", "domain", "stressors", "language"}``,
    stratified so every category is represented as evenly as the pool allows.

    Deterministic for a fixed seed — and independent of ``language``, so the same
    (n, seed) gives the same sentences with the same ids for every target
    language. ``categories`` filters on the heuristic tags; ``domains`` filters on
    the corpus's stored editorial domain.
    """
    entries = load_entries(source_url)
    by_text = {e["text"]: e for e in entries}
    tagged = [(e["text"], tag_categories(e["text"])) for e in entries]

    if categories:
        wanted = set(categories)
        tagged = [(s, tags) for s, tags in tagged if wanted & set(tags)]

    if domains:
        wanted_d = set(domains)
        tagged = [(s, t) for s, t in tagged if by_text[s]["domain"] in wanted_d]

    if not tagged:
        raise ValueError(
            "No sentences match the requested categories/domains."
        )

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
    records = []
    for i, s in enumerate(chosen):
        entry = by_text[s]
        rec = {
            "id": i,
            "english": s,
            "categories": tag_categories(s),
            "domain": entry["domain"],
            "stressors": list(entry["stressors"]),
        }
        if language:
            rec["language"] = language
        records.append(rec)
    return records

"""
Error analysis (report §9) — what the model gets wrong, categorised, with examples.

Failures are attributed along three independent axes, because "the WER was 0.31" tells
a model developer nothing actionable:

  * **content** — a stressor the sentence deliberately contained (currency, dates,
    phone numbers, medical terminology, code-mixed English...). Read from the corpus's
    stored ``stressors``, not guessed from the text, so attribution is editorial and
    stable.
  * **condition** — the acoustic or channel degradation applied (noise, telephone
    band, echo, clipping, overlapping speaker). Read from the applied condition.
  * **speaker** — accent and dialect, available only on Track B and only when the
    corpus's district metadata survives.

For each category the report needs three things: how often the model failed on it, how
much worse that is than the model's baseline, and **real worked examples**. A category
without examples is an assertion; with them it is evidence. So every category carries
sample rows.

One distinction carried over from the earlier dashboard and worth keeping: a non-zero
WER is not automatically a defect. Word-boundary placement, zero-width joiners and
numeral rendering differ between a reference and a transcript without any meaning
being lost, and those are separated out as surface artefacts rather than counted as
recognition errors. Reporting them as failures would overstate the model's problems.

Pure functions over result rows: no I/O, no models, no API calls.
"""

import collections
import re
import statistics

from . import config, metrics

# Content stressors that live in the corpus. "short_command" is a shape rather than a
# failure mode, so it is tracked but not reported as an error category.
_CONTENT_STRESSORS = {
    "code_mixed_english", "script_switching", "currency", "dates", "phone_numbers",
    "addresses", "proper_nouns", "medical_terminology", "technical_terminology",
    "rare_vocabulary", "numbers",
}

# Applied condition → the error category it exercises.
_CONDITION_CATEGORY = {
    "noise_20db": "background_noise",
    "noise_10db": "background_noise",
    "noise_5db": "background_noise",
    "fast_1_25x": "fast_speech",
    "slow_0_8x": "slow_speech",
    "telephone": "telephone_quality",
    "echo": "echo",
    "clipped": "clipped_audio",
    "interruption": "speaker_interruptions",
}

# Disfluency kind → error category.
_DISFLUENCY_CATEGORY = {
    "hesitation": "hesitations",
    "false_start": "false_starts",
    "repetition": "hesitations",
    "long_pause": "long_pauses",
}

_DIGIT_RE = re.compile(r"[0-9]")

# Surface artefacts — the transcript is right, the metric disagrees about form.
SURFACE_KINDS = ["digit_format", "word_boundary", "joiner_only"]


def _entry(row: dict, key: str) -> dict:
    return (row.get("models") or {}).get(key) or {}


def _failed(row: dict, key: str, threshold: float) -> bool:
    wer = _entry(row, key).get("wer")
    return wer is not None and wer > threshold


def surface_kind(row: dict, key: str) -> str | None:
    """Classify a non-zero-WER row as a surface artefact, or None if it is real.

    Order matters: word-boundary/joiner equivalence is checked first because it is the
    stronger claim — the transcript is character-identical once spacing and invisibles
    are removed, so nothing was misheard at all.
    """
    entry = _entry(row, key)
    hyp, ref = entry.get("text") or "", row.get("reference") or ""
    lang = row.get("language")
    if not hyp or (entry.get("wer") or 0) == 0:
        return None
    if metrics.surface_key(ref, lang) == metrics.surface_key(hyp, lang):
        return "word_boundary"
    ref_n, hyp_n = metrics.normalize(ref, lang), metrics.normalize(hyp, lang)
    if _DIGIT_RE.search(ref_n) and not _DIGIT_RE.search(hyp_n):
        return "digit_format"
    return None


def categories_for(row: dict) -> list[str]:
    """Every error category this row is capable of exercising."""
    cats: list[str] = []
    for s in row.get("stressors") or []:
        if s in _CONTENT_STRESSORS:
            cats.append(s)
    cond = row.get("condition")
    if cond in _CONDITION_CATEGORY:
        cats.append(_CONDITION_CATEGORY[cond])
    dis = row.get("disfluency")
    if dis in _DISFLUENCY_CATEGORY:
        cats.append(_DISFLUENCY_CATEGORY[dis])
    if row.get("track") == "B":
        # Real speech carries whatever the speaker's accent and dialect are; a failure
        # here is only attributable when the district metadata is present.
        if row.get("district"):
            cats.append("accent_variation")
            cats.append("dialect_variation")
    return cats


def _example(row: dict, key: str) -> dict:
    entry = _entry(row, key)
    return {
        "id": row.get("id"),
        "language": row.get("language"),
        "track": row.get("track"),
        "condition": row.get("condition"),
        "domain": row.get("domain"),
        "english": row.get("english"),
        "reference": row.get("reference", ""),
        "hypothesis": entry.get("text", ""),
        "wer": entry.get("wer"),
        "cer": entry.get("cer"),
        "confidence": entry.get("confidence"),
        "district": row.get("district"),
    }


def analyse(
    rows: list[dict], model_key: str, *, fail_threshold: float | None = None,
    examples: int = 4,
) -> dict:
    """Full §9 payload for one model.

    ``fail_threshold`` is the WER above which a row counts as a failure; it defaults
    to ``config.CALIBRATION_CORRECT_WER`` so "failure" means the same thing here as it
    does in the confidence analysis.
    """
    threshold = (config.CALIBRATION_CORRECT_WER if fail_threshold is None
                 else fail_threshold)
    ok = [r for r in rows if "error" not in r and _entry(r, model_key)]

    # The baseline is UNSTRESSED clean speech: clean audio, no declared content
    # stressor, no disfluency. Including stressed rows would dilute the baseline with
    # the very difficulty each delta is trying to measure, shrinking every reported
    # effect. Falls back to all clean rows, then to everything, so a partial run still
    # produces a number.
    def _wers(rows_):
        return [_entry(r, model_key)["wer"] for r in rows_
                if _entry(r, model_key).get("wer") is not None]

    clean = [r for r in ok if r.get("condition") == config.BASELINE_CONDITION]
    unstressed = [r for r in clean
                  if not (r.get("stressors") or []) and not r.get("disfluency")]
    for candidate in (unstressed, clean, ok):
        vals = _wers(candidate)
        if vals:
            baseline = round(statistics.fmean(vals), 4)
            baseline_basis = ("unstressed clean" if candidate is unstressed
                              else "all clean" if candidate is clean else "all rows")
            break
    else:
        baseline, baseline_basis = None, "none"

    buckets: dict[str, list[dict]] = collections.defaultdict(list)
    for r in ok:
        for cat in categories_for(r):
            buckets[cat].append(r)

    per_category = {}
    for cat in config.ERROR_CATEGORIES:
        bucket = buckets.get(cat) or []
        if not bucket:
            # Explicitly "not exercised" rather than absent, so the report can
            # distinguish "we tested this and it was fine" from "we never tested it".
            per_category[cat] = {
                "exercised": False, "count": 0, "failures": 0,
                "failure_rate": None, "mean_wer": None, "delta_vs_baseline": None,
                "examples": [],
            }
            continue
        wers = [_entry(r, model_key)["wer"] for r in bucket
                if _entry(r, model_key).get("wer") is not None]
        failures = [r for r in bucket if _failed(r, model_key, threshold)]
        mean_wer = round(statistics.fmean(wers), 4) if wers else None
        failures.sort(key=lambda r: -(_entry(r, model_key).get("wer") or 0))
        per_category[cat] = {
            "exercised": True,
            "count": len(bucket),
            "failures": len(failures),
            "failure_rate": round(len(failures) / len(bucket), 4),
            "mean_wer": mean_wer,
            "delta_vs_baseline": (round(mean_wer - baseline, 4)
                                  if (mean_wer is not None and baseline is not None)
                                  else None),
            "examples": [_example(r, model_key) for r in failures[:examples]],
        }

    # Surface artefacts, kept out of the failure counts above.
    surface = collections.Counter()
    surface_examples: dict[str, list] = collections.defaultdict(list)
    for r in ok:
        kind = surface_kind(r, model_key)
        if kind:
            surface[kind] += 1
            if len(surface_examples[kind]) < examples:
                surface_examples[kind].append(_example(r, model_key))

    # Catastrophic outputs — these feed the failure-modes dimension of the score.
    catastrophic = {
        "empty": [], "wrong_script": [], "truncated": [], "hallucinated": [],
    }
    for r in ok:
        entry = _entry(r, model_key)
        hyp, ref = entry.get("text") or "", r.get("reference") or ""
        if not hyp.strip():
            catastrophic["empty"].append(_example(r, model_key))
            continue
        script = entry.get("script_accuracy")
        if script is not None and script < 0.5:
            catastrophic["wrong_script"].append(_example(r, model_key))
        ref_w = len(metrics.normalize(ref, r.get("language")).split())
        hyp_w = len(metrics.normalize(hyp, r.get("language")).split())
        if ref_w >= 5 and hyp_w < 0.6 * ref_w:
            catastrophic["truncated"].append(_example(r, model_key))
        elif ref_w >= 3 and hyp_w > 2.0 * ref_w:
            # Far more words out than in: the model kept generating.
            catastrophic["hallucinated"].append(_example(r, model_key))

    n = len(ok)
    catastrophic_summary = {
        kind: {
            "count": len(items),
            "rate": round(len(items) / n, 4) if n else None,
            "examples": items[:examples],
        }
        for kind, items in catastrophic.items()
    }

    ranked = sorted(
        ((c, v) for c, v in per_category.items()
         if v["exercised"] and v["failure_rate"] is not None),
        key=lambda kv: (-kv[1]["failure_rate"], -(kv[1]["count"])),
    )

    return {
        "model": model_key,
        "fail_threshold": threshold,
        "scored_rows": n,
        "baseline_wer": baseline,
        "baseline_basis": baseline_basis,
        "per_category": per_category,
        "ranked_categories": [c for c, _ in ranked],
        "worst_category": ranked[0][0] if ranked else None,
        "not_exercised": [c for c, v in per_category.items() if not v["exercised"]],
        "surface_artefacts": {
            "counts": {k: surface.get(k, 0) for k in SURFACE_KINDS},
            "total": int(sum(surface.values())),
            "rate": round(sum(surface.values()) / n, 4) if n else None,
            "examples": {k: surface_examples.get(k, []) for k in SURFACE_KINDS},
        },
        "catastrophic": catastrophic_summary,
        "catastrophic_rate": (
            round(sum(v["count"] for v in catastrophic_summary.values()) / n, 4)
            if n else None
        ),
    }


def robustness(rows: list[dict], model_key: str) -> dict:
    """§10 — how far accuracy falls under each condition, against clean.

    The degradation, not the clean baseline, is what the readiness score uses: a model
    that is excellent on clean audio and collapses at 10 dB SNR is not deployable.
    """
    ok = [r for r in rows if "error" not in r and _entry(r, model_key)]
    by_cond: dict[str, list[float]] = collections.defaultdict(list)
    for r in ok:
        wer = _entry(r, model_key).get("wer")
        if wer is not None and r.get("condition"):
            by_cond[r["condition"]].append(wer)

    base = by_cond.get(config.BASELINE_CONDITION) or []
    base_mean = round(statistics.fmean(base), 4) if base else None

    curve = []
    for cond in config.CONDITIONS:
        vals = by_cond.get(cond) or []
        if not vals:
            continue
        mean = round(statistics.fmean(vals), 4)
        curve.append({
            "condition": cond,
            "label": config.CONDITIONS[cond]["label"],
            "kind": config.CONDITIONS[cond]["kind"],
            "count": len(vals),
            "mean_wer": mean,
            "delta": round(mean - base_mean, 4) if base_mean is not None else None,
            "relative": (round((mean - base_mean) / base_mean, 4)
                         if base_mean not in (None, 0) else None),
        })

    degraded = [c for c in curve if c["condition"] != config.BASELINE_CONDITION]
    worst = max(degraded, key=lambda c: c["mean_wer"]) if degraded else None
    return {
        "baseline_condition": config.BASELINE_CONDITION,
        "baseline_wer": base_mean,
        "curve": curve,
        "worst_condition": worst["condition"] if worst else None,
        "worst_wer": worst["mean_wer"] if worst else None,
        # The number the robustness dimension scores.
        "worst_relative_increase": worst["relative"] if worst else None,
        "conditions_tested": [c["condition"] for c in curve],
    }


def by_speaker(rows: list[dict], model_key: str, min_per_group: int = 3) -> dict:
    """Accent/dialect proxy analysis over district, and a gender breakdown.

    District is a proxy for accent and dialect, not a measurement of them — Vaani
    recordings are grouped geographically, so a per-district WER spread is evidence of
    regional sensitivity without identifying which linguistic feature caused it. The
    report must describe it in exactly those terms.

    Returns ``available: False`` when the metadata is missing or too thin, so the
    report says "not assessed" instead of implying coverage.
    """
    ok = [r for r in rows if "error" not in r and _entry(r, model_key)
          and r.get("track") == "B"]
    if not ok:
        return {"available": False, "reason": "no real-audio rows in this run"}

    def _group(field):
        buckets: dict[str, list[float]] = collections.defaultdict(list)
        for r in ok:
            v = r.get(field)
            wer = _entry(r, model_key).get("wer")
            if v and wer is not None:
                buckets[str(v)].append(wer)
        return {
            k: {"count": len(v), "mean_wer": round(statistics.fmean(v), 4)}
            for k, v in buckets.items() if len(v) >= min_per_group
        }

    districts = _group("district")
    genders = _group("speaker_gender")

    if len(districts) < 2:
        return {
            "available": False,
            "reason": (f"only {len(districts)} district(s) with at least "
                       f"{min_per_group} utterances — accent and dialect variation "
                       "were NOT assessed"),
            "genders": genders,
        }

    wers = [d["mean_wer"] for d in districts.values()]
    best = min(districts, key=lambda k: districts[k]["mean_wer"])
    worst = max(districts, key=lambda k: districts[k]["mean_wer"])
    return {
        "available": True,
        "note": ("District is a geographic proxy for accent and dialect, not a "
                 "measurement of either; it shows regional sensitivity without "
                 "identifying the responsible linguistic feature."),
        "districts": dict(sorted(districts.items(),
                                 key=lambda kv: kv[1]["mean_wer"])),
        "district_count": len(districts),
        "best_district": best,
        "worst_district": worst,
        "spread": round(max(wers) - min(wers), 4),
        "genders": genders,
        "gender_gap": (round(abs(list(genders.values())[0]["mean_wer"]
                                 - list(genders.values())[1]["mean_wer"]), 4)
                       if len(genders) == 2 else None),
    }

"""
Aggregate per-sentence results into report.json and a self-contained, rubric-scored
HTML report (inline CSS + SVG + vanilla JS, no external assets — opens offline).

This is the interactive TRIAGE view, not the deliverable. The deliverable is the
print/PDF report in ``paper.py``; scoring, deployment analysis and developer feedback
all live there. Keeping the two separate avoids the scoring logic existing twice and
the two documents disagreeing.

What this view is for is inspecting a run:

  01 At a glance          every model/decoder's headline numbers
  02 Robustness           accuracy by acoustic condition
  03 Surface artefacts    non-errors the metric counts anyway
  04 Every utterance      searchable, word-diffed, with audio playback

``aggregate`` and ``build_evidence`` do all the arithmetic and make no API calls, so
--report-only rebuilds both this view and the PDF from results.jsonl for free.

Section 06 carries the report's most important idea: a high WER is not
automatically a bad model. Word-boundary placement and numeral rendering differ
between a translator and a speech recognizer without any meaning being lost, and
those cases are counted separately from real errors rather than being quietly
folded into one scary number.

Series colours come from config.MODELS and are the first three slots of a palette
validated for colour-vision deficiency on all pairs in both light and dark mode.
Because two of the light-mode hues sit below 3:1 against the surface, every chart
ships direct value labels and a table equivalent — identity and value are never
carried by colour alone.
"""

import collections
import html
import json
import re
import statistics
from pathlib import Path

from . import config, metrics, rubric

CAVEAT = (
    "IndicTrans2 authors the reference text and IndicF5 voices it, so no model "
    "under test produced its own ground truth — the circularity of the earlier "
    "Sarvam-only setup is gone. Two caveats remain. Every model is transcribing "
    "synthetic speech from a single synthesizer and a single voice, which is "
    "cleaner and more uniform than real telephony audio, so absolute error rates "
    "here are optimistic for all models. And a model whose numeral or spacing "
    "conventions happen to match IndicTrans2's will score a lower WER for reasons "
    "that have nothing to do with hearing the audio correctly — which is exactly "
    "what section 06 exists to separate out."
)

_DIGIT_RE = re.compile(r"[0-9]")

# Root-cause taxonomy. "(real)" = genuine meaning risk; "format"/"noise" = the
# transcript is right and the metric disagrees about surface form.
CAUSES = [
    "number error (real)",
    "grammar error (real)",
    "phonetic error (real)",
    "entity error (real)",
    "truncation (real)",
    "digit→words (format)",
    "spacing/joiner (noise)",
    "minor variant (noise)",
]
REAL_CAUSES = {c for c in CAUSES if "(real)" in c}

_FAILURE_TO_CAUSE = {
    "numbers": "number error (real)",
    "grammar": "grammar error (real)",
    "phonetic_confusion": "phonetic error (real)",
    "named_entity": "entity error (real)",
    "truncation": "truncation (real)",
    "code_mixing": "phonetic error (real)",
}


# ── small stats helpers ───────────────────────────────────────────────────────
def _clean(xs):
    return [x for x in xs if x is not None]


def _mean(xs):
    xs = _clean(xs)
    return round(statistics.fmean(xs), 4) if xs else None


def _median(xs):
    xs = _clean(xs)
    return round(statistics.median(xs), 4) if xs else None


def _pctl(xs, p=0.95):
    """Nearest-rank percentile — no interpolation, so it names a real observation."""
    xs = sorted(_clean(xs))
    if not xs:
        return None
    idx = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return round(xs[idx], 4)


def _rate(flags):
    flags = _clean(flags)
    return round(sum(1 for f in flags if f) / len(flags), 4) if flags else None


def _preserve_rate(scores, thresh):
    scores = _clean(scores)
    if not scores:
        return None
    return round(sum(1 for s in scores if s >= thresh) / len(scores), 4)


def judge_score(row: dict, key: str):
    """Judge score for one model, tolerating runs written before this schema."""
    j = row.get("judge") or {}
    entry = (j.get("models") or {}).get(key)
    if isinstance(entry, dict):
        return entry.get("score")
    return None


def judge_field(row: dict, key: str, field: str, default=""):
    j = row.get("judge") or {}
    entry = (j.get("models") or {}).get(key)
    if isinstance(entry, dict):
        return entry.get(field, default)
    return default


def _model_entry(row: dict, key: str) -> dict:
    return (row.get("models") or {}).get(key) or {}


# ── classification ───────────────────────────────────────────────────────────
def is_truncated(row: dict, key: str) -> bool:
    """True if the transcript stops well short of the reference.

    Either the judge said so, or the transcript carries under 60% of the
    reference's words — a length shortfall that large is a dropped tail, not
    paraphrasing.
    """
    if judge_field(row, key, "failure_category") == "truncation":
        return True
    ref_words = len(metrics.normalize(row.get("reference", "")).split())
    hyp_words = len(metrics.normalize(_model_entry(row, key).get("text", "")).split())
    return bool(ref_words >= 5 and hyp_words < 0.6 * ref_words)


def classify_cause(row: dict, key: str, lang: str | None = None) -> str:
    """Assign one root cause to a scored row (only meaningful when WER > 0)."""
    entry = _model_entry(row, key)
    if "error" in row or not entry:
        return "correct"
    if not entry.get("text"):
        return "truncation (real)"
    if (entry.get("wer") or 0) == 0:
        return "correct"

    fc = judge_field(row, key, "failure_category", "none")
    if fc in _FAILURE_TO_CAUSE:
        return _FAILURE_TO_CAUSE[fc]

    ref, hyp = row.get("reference", ""), entry.get("text", "")
    if metrics.surface_key(ref, lang) == metrics.surface_key(hyp, lang):
        return "spacing/joiner (noise)"
    if is_digit_format(row, key, lang):
        return "digit→words (format)"
    return "minor variant (noise)"


def is_digit_format(row: dict, key: str, lang: str | None = None) -> bool:
    """True when the reference used a numeral and the transcript spelled it out.

    Tested against NORMALIZED text so a numeral written in the language's own
    digits (౨౦ / ୨୦ / ২০) reads as a numeral rather than as words — those fold to
    ASCII and are not a divergence at all.
    """
    ref = metrics.normalize(row.get("reference", ""), lang)
    hyp = metrics.normalize(_model_entry(row, key).get("text", ""), lang)
    return bool(_DIGIT_RE.search(ref) and hyp and not _DIGIT_RE.search(hyp))


def is_joiner_noise(row: dict, key: str, lang: str | None) -> bool:
    entry = _model_entry(row, key)
    if not entry.get("text") or (entry.get("wer") or 0) == 0:
        return False
    return metrics.surface_key(row.get("reference", ""), lang) == metrics.surface_key(
        entry["text"], lang
    )


# ── aggregation ──────────────────────────────────────────────────────────────
def resolve_model_keys(results: list[dict]) -> list[str]:
    """Model keys present in the data, in registry order (stable colours)."""
    seen: list[str] = []
    for r in results:
        for k in (r.get("models") or {}):
            if k not in seen:
                seen.append(k)
    known = [k for k in config.MODELS if k in seen]
    return known + [k for k in seen if k not in config.MODELS]


def aggregate(
    results: list[dict], lang: str | None = None, model_keys: list[str] | None = None
) -> dict:
    """Compute every summary statistic from the per-sentence result records."""
    mt = config.MEANING_THRESHOLD
    ok = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]

    if lang is None:
        lang = next((r.get("language") for r in ok if r.get("language")), None)
    if model_keys is None:
        model_keys = resolve_model_keys(ok)

    per_model: dict[str, dict] = {}
    for key in model_keys:
        rows = [r for r in ok if _model_entry(r, key)]
        cfg = config.MODELS.get(key, {})
        entries = [_model_entry(r, key) for r in rows]

        wers = [e.get("wer") for e in entries]
        cers = [e.get("cer") for e in entries]
        scores = [judge_score(r, key) for r in rows]
        asr_secs = [e.get("asr_sec") for e in entries]
        bt_secs = [e.get("backtranslate_sec") for e in entries]
        rtfs = [
            (e.get("asr_sec") / r["audio_duration_sec"])
            for r, e in zip(rows, entries)
            if e.get("asr_sec") is not None and (r.get("audio_duration_sec") or 0) > 0
        ]

        # Per-category breakdown.
        per_category: dict[str, dict] = {}
        for cat in config.CATEGORIES:
            crows = [r for r in rows if cat in (r.get("categories") or [])]
            if not crows:
                continue
            per_category[cat] = {
                "count": len(crows),
                "wer": _mean([_model_entry(r, key).get("wer") for r in crows]),
                "cer": _mean([_model_entry(r, key).get("cer") for r in crows]),
                "score": _mean([judge_score(r, key) for r in crows]),
                "preserve": _preserve_rate([judge_score(r, key) for r in crows], mt),
            }

        # The worst category drives the robustness score. Require a few sentences
        # so a single unlucky one-sentence bucket cannot define the verdict; fall
        # back to all categories when the run is too small for that (--n 3).
        candidates = {
            c: v["preserve"] for c, v in per_category.items()
            if v["preserve"] is not None and v["count"] >= 3
        }
        if not candidates:
            candidates = {
                c: v["preserve"] for c, v in per_category.items()
                if v["preserve"] is not None
            }
        worst_cat, worst_rate = (None, None)
        if candidates:
            worst_cat = min(candidates, key=lambda c: candidates[c])
            worst_rate = candidates[worst_cat]

        # Per acoustic/channel condition — the robustness view the paper scores.
        per_condition: dict[str, dict] = {}
        for cond in list(config.CONDITIONS) + ["real"]:
            crows = [r for r in rows if r.get("condition") == cond]
            if not crows:
                continue
            per_condition[cond] = {
                "count": len(crows),
                "wer": _mean([_model_entry(r, key).get("wer") for r in crows]),
                "cer": _mean([_model_entry(r, key).get("cer") for r in crows]),
            }

        def _subset_preserve(category):
            crows = [r for r in rows if category in (r.get("categories") or [])]
            return _preserve_rate([judge_score(r, key) for r in crows], mt)

        causes = collections.Counter(classify_cause(r, key, lang) for r in rows)
        failures = collections.Counter(
            judge_field(r, key, "failure_category", "none") or "none" for r in rows
        )
        real = sum(v for c, v in causes.items() if c in REAL_CAUSES)
        noise = sum(v for c, v in causes.items() if c not in REAL_CAUSES and c != "correct")

        per_model[key] = {
            "key": key,
            "label": cfg.get("label", key),
            "colour": cfg.get("colour", "#2a78d6"),
            "colour_dark": cfg.get("colour_dark", cfg.get("colour", "#3987e5")),
            "note": cfg.get("note", ""),
            "count": len(rows),
            "mean_wer": _mean(wers),
            "median_wer": _median(wers),
            "mean_cer": _mean(cers),
            "mean_score": _mean(scores),
            "preserve_rate": _preserve_rate(scores, mt),
            "number_accuracy": _subset_preserve("has_number"),
            "entity_accuracy": _subset_preserve("named_entity"),
            "empty_rate": _rate([not e.get("text") for e in entries]),
            "truncation_rate": _rate([is_truncated(r, key) for r in rows]),
            "digit_format_rate": _rate([is_digit_format(r, key, lang) for r in rows]),
            "zwnj_noise_rate": _rate([is_joiner_noise(r, key, lang) for r in rows]),
            "median_asr_sec": _median(asr_secs),
            "p95_asr_sec": _pctl(asr_secs),
            "mean_asr_sec": _mean(asr_secs),
            "median_backtranslate_sec": _median(bt_secs),
            "median_rtf": _median(rtfs),
            "p95_rtf": _pctl(rtfs),
            "word_accuracy": _mean([e.get("word_accuracy") for e in entries]),
            "script_accuracy": _mean([e.get("script_accuracy") for e in entries]),
            "unk_rate": _mean([e.get("unk_rate") for e in entries]),
            "exact_match_rate": _rate([e.get("exact_match") for e in entries]),
            "per_category": per_category,
            "per_condition": per_condition,
            "worst_category": worst_cat,
            "worst_category_rate": worst_rate,
            "failure_distribution": {
                c: failures.get(c, 0) for c in config.FAILURE_CATEGORIES
            },
            "cause_distribution": {c: causes.get(c, 0) for c in CAUSES},
            "perfect": causes.get("correct", 0),
            "real_errors": real,
            "noise_errors": noise,
        }

    # Pairwise head-to-head on WER, for the glance table.
    head_to_head: dict[str, dict] = {}
    for a in model_keys:
        for b in model_keys:
            if a >= b:
                continue
            wins = losses = ties = 0
            for r in ok:
                ea, eb = _model_entry(r, a), _model_entry(r, b)
                if not ea or not eb or ea.get("wer") is None or eb.get("wer") is None:
                    continue
                if abs(ea["wer"] - eb["wer"]) < 1e-9:
                    ties += 1
                elif ea["wer"] < eb["wer"]:
                    wins += 1
                else:
                    losses += 1
            head_to_head[f"{a}|{b}"] = {
                "a": a, "b": b, "a_wins": wins, "b_wins": losses, "ties": ties,
            }

    # Shared pipeline stages — one value per sentence, not per model.
    stage_names = ["reference_sec", "tts_sec", "tts_synthesis_sec", "preprocess_sec",
                   "judge_sec",
                   "gpu_wait_sec", "total_sec"]
    latency_stages = {}
    for stage in stage_names:
        vals = [(r.get("latency") or {}).get(stage) for r in ok]
        if _clean(vals):
            latency_stages[stage] = {"median": _median(vals), "p95": _pctl(vals)}

    agg = {
        "language": lang,
        "language_name": config.lang_name(lang) if lang in config.LANGUAGES else (lang or "—"),
        "total": len(results),
        "succeeded": len(ok),
        "errored": len(errors),
        "model_keys": model_keys,
        "per_model": per_model,
        "head_to_head": head_to_head,
        "latency_stages": latency_stages,
        "audio_duration": {
            "median": _median([r.get("audio_duration_sec") for r in ok]),
            "total": round(sum(_clean([r.get("audio_duration_sec") for r in ok])), 1),
        },
        "meaning_threshold": mt,
        "caveat": CAVEAT,
    }
    return agg


# ── production-readiness evidence (report §5-§13) ────────────────────────────
def build_evidence(rows: list[dict], model_key: str) -> dict:
    """Assemble everything the readiness score and the paper need, for one model.

    Deliberately one function producing one dict: §13's score, §16's findings and the
    paper's tables must all cite the same numbers, and recomputing statistics in a
    second place is how a report ends up contradicting itself.
    """
    from . import confidence as conf_mod
    from . import erroranalysis as ea
    from . import sysmetrics

    ok = [r for r in rows if "error" not in r and _model_entry(r, model_key)]

    def _wers(subset):
        return [_model_entry(r, model_key)["wer"] for r in subset
                if _model_entry(r, model_key).get("wer") is not None]

    def _block(subset):
        wers = _wers(subset)
        cers = [_model_entry(r, model_key).get("cer") for r in subset]
        refs = [r.get("reference", "") for r in subset]
        hyps = [_model_entry(r, model_key).get("text", "") for r in subset]
        lang = next((r.get("language") for r in subset if r.get("language")), None)
        if not wers:
            return {"n": len(subset), "mean_wer": None}
        corpus = metrics.corpus_scores(refs, hyps, lang)
        return {
            "n": len(subset),
            "mean_wer": _mean(wers),
            "median_wer": _median(wers),
            "mean_cer": _mean(cers),
            "sentence_accuracy": metrics.sentence_accuracy(refs, hyps, lang),
            "word_accuracy": _mean([_model_entry(r, model_key).get("word_accuracy")
                                    for r in subset]),
            "script_accuracy": _mean([_model_entry(r, model_key).get("script_accuracy")
                                      for r in subset]),
            "unk_rate": _mean([_model_entry(r, model_key).get("unk_rate")
                               for r in subset]),
            "bleu": corpus["bleu"],
            "chrf": corpus["chrf"],
        }

    tracks = {t: _block([r for r in ok if r.get("track") == t])
              for t in ("A", "B") if any(r.get("track") == t for r in ok)}
    languages = {}
    for lang in sorted({r.get("language") for r in ok if r.get("language")}):
        subset = [r for r in ok if r.get("language") == lang]
        block = _block(subset)
        block["latency"] = sysmetrics.summarise(subset, model_key)
        block["confidence"] = conf_mod.analyse(subset, model_key)
        block["errors"] = ea.analyse(subset, model_key)
        block["robustness"] = ea.robustness(subset, model_key)
        block["speakers"] = ea.by_speaker(subset, model_key)
        languages[lang] = block

    errors = ea.analyse(ok, model_key)
    latency = sysmetrics.summarise(ok, model_key)
    conf = conf_mod.analyse(ok, model_key)

    # Flatten the confidence payload into the shape rubric/findings expect.
    conf_flat = {"available": conf["availability"]["usable"],
                 "reason": conf["availability"]["reason"]}
    if conf["availability"]["usable"]:
        conf_flat.update({
            "ece": conf["calibration"].get("ece"),
            "verdict": conf["calibration"].get("verdict"),
            "overconfident": conf["calibration"].get("overconfident"),
            "discriminates": conf["separation"].get("discriminates"),
            "gap": conf["separation"].get("gap"),
            "mean_confidence_correct": conf["separation"].get("mean_confidence_correct"),
            "mean_confidence_incorrect": conf["separation"].get(
                "mean_confidence_incorrect"),
            "high_confidence_failure_rate": conf["tails"].get(
                "high_confidence_failure_rate"),
            "low_confidence_correct_rate": conf["tails"].get(
                "low_confidence_correct_rate"),
        })

    cat = errors["catastrophic"]
    evidence = {
        "model": model_key,
        "label": config.MODELS.get(model_key, {}).get("label", model_key),
        "scored": len(ok),
        "errored": len([r for r in rows if "error" in r]),
        "accuracy": tracks,
        "overall": _block(ok),
        "languages": languages,
        "latency": latency,
        "resources": latency,          # sysmetrics.summarise carries both
        "confidence": conf_flat,
        "confidence_detail": conf,
        "errors": errors,
        "robustness": ea.robustness(ok, model_key),
        "speakers": ea.by_speaker(ok, model_key),
        "failure_modes": {
            "catastrophic_rate": errors["catastrophic_rate"],
            "breakdown": {k: v["count"] for k, v in cat.items()},
            "detail": cat,
        },
    }
    evidence["score"] = rubric.score_readiness(evidence)
    evidence["findings"] = rubric.derive_findings(evidence, evidence["score"])
    return evidence


def build_all(rows: list[dict], model_keys: list[str] | None = None) -> dict:
    """Evidence for every subject model, plus the cross-model view §11 and §15 need.

    Only models with at least one scored row get an evidence block: a model that was never
    run has nothing to describe, and inventing an empty block would let a downstream table
    render zeros that look like measurements. `provenance.py` is what reports its absence.
    """
    if model_keys is None:
        model_keys = [k for k in config.SUBJECT_KEYS if k in resolve_model_keys(rows)]

    per_model = {}
    for key in model_keys:
        if any(_model_entry(r, key) for r in rows if "error" not in r):
            per_model[key] = build_evidence(rows, key)

    findings_by_model = {k: ev.get("findings") or [] for k, ev in per_model.items()}
    return {
        "models": list(per_model),
        "per_model": per_model,
        "scores": {k: ev["score"] for k, ev in per_model.items()},
        # Merged so an issue shared by all three reads as one family-level finding
        # rather than the same note three times.
        "findings": rubric.merge_findings(findings_by_model),
        "languages": sorted({r.get("language") for r in rows
                             if r.get("language") and "error" not in r}),
    }


# ── formatting helpers ───────────────────────────────────────────────────────
def _e(s) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def _pc(v, dp=0) -> str:
    return "—" if v is None else f"{v * 100:.{dp}f}%"


def _secs(v) -> str:
    if v is None:
        return "—"
    return f"{v * 1000:.0f} ms" if v < 1 else f"{v:.2f} s"


def _rtf(v) -> str:
    """Real-time factor, e.g. "0.42x". Em dash when unmeasured."""
    return "—" if v is None else f"{v:.2f}x"


def _cat_label(cat: str) -> str:
    return cat.replace("_", " ")




# ── SVG chart primitives ─────────────────────────────────────────────────────
def _bar_path(x: float, y: float, w: float, h: float, r: float = 4.0) -> str:
    """A bar with its data-end rounded and its baseline end square.

    Per the mark spec: 4px rounded data-end, square at the baseline. Degenerates
    to a plain rect when the bar is shorter than the radius, so tiny values do not
    render as a lopsided blob.
    """
    if w <= 0:
        return ""
    r = max(0.0, min(r, w / 2, h / 2))
    if r <= 0.5:
        return f"M{x:.1f},{y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}z"
    return (
        f"M{x:.1f},{y:.1f}"
        f"h{w - r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}"
        f"v{h - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 {-r:.1f},{r:.1f}"
        f"h{-(w - r):.1f}z"
    )


def _meaning_strip(agg: dict) -> str:
    """Per model: a segmented bar splitting perfect / surface noise / real error.

    Uses state colours (good / neutral / critical) because these are states rather
    than identities, and every segment is labelled, so colour never carries it
    alone. A 2px surface gap separates segments — no borders.
    """
    per_model, keys = agg["per_model"], agg["model_keys"]
    rows = []
    for k in keys:
        s = per_model[k]
        total = s["count"] or 1
        perfect, noise, real = s["perfect"], s["noise_errors"], s["real_errors"]
        segs = [
            ("perfect", perfect, "Exact match", "ok"),
            ("noise", noise, "Surface-form difference only", "na"),
            ("real", real, "Genuine meaning loss", "bad"),
        ]
        bars = "".join(
            f'<span class="seg seg-{cls}" style="flex:{max(n, 0)} 0 0" '
            f'title="{_e(title)}: {n} of {total}"></span>'
            for _name, n, title, cls in segs if n > 0
        )
        legend = " · ".join(
            f'<b>{n}</b> {_e(title.lower())}' for _n, n, title, _c in segs if n > 0
        )
        rows.append(
            f'<div class="mstrip"><div class="mshead">'
            f'<span class="mdot" style="background:var(--m-{_e(k)})"></span>'
            f'{_e(s["label"])}</div>'
            f'<div class="msbar">{bars}</div>'
            f'<div class="mslegend">{legend or "no scored sentences"}</div></div>'
        )
    return "".join(rows)


# ── stylesheet ───────────────────────────────────────────────────────────────
# Kept as a module-level constant rather than inlined into an f-string: the CSS is
# full of braces and escaping them inside a format string is a reliable source of
# silent corruption. Same reason _TABLE_JS is separate.
_CSS = r"""
*{box-sizing:border-box}
:root{
  --surface:#faf7f4; --plane:#f3eee9; --card:#fffdfb;
  --ink:#161310; --ink-2:#544c44; --muted:#8a8078;
  --grid:#e6ded6; --rule:#d9cfc5; --border:rgba(22,19,16,.10);
  --ok:#0ca30c; --warn:#fab219; --bad:#d03b3b; --na:#8a8078;
  --ok-bg:#e6f5e6; --warn-bg:#fdf1d8; --bad-bg:#fae7e7; --na-bg:#eee9e4;
  --accent:#c2410c;
}
@media (prefers-color-scheme:dark){
  :root:where(:not([data-theme="light"])){
    --surface:#17161a; --plane:#100f13; --card:#1e1d22;
    --ink:#f7f5f2; --ink-2:#c3bdb5; --muted:#928a82;
    --grid:#2c2a30; --rule:#3a373f; --border:rgba(255,255,255,.12);
    --ok:#0ca30c; --warn:#fab219; --bad:#e05555; --na:#928a82;
    --ok-bg:#14301a; --warn-bg:#3a2f12; --bad-bg:#3a1c1c; --na-bg:#26242a;
    --accent:#eb6834;
  }
}
:root[data-theme="dark"]{
  --surface:#17161a; --plane:#100f13; --card:#1e1d22;
  --ink:#f7f5f2; --ink-2:#c3bdb5; --muted:#928a82;
  --grid:#2c2a30; --rule:#3a373f; --border:rgba(255,255,255,.12);
  --ok:#0ca30c; --warn:#fab219; --bad:#e05555; --na:#928a82;
  --ok-bg:#14301a; --warn-bg:#3a2f12; --bad-bg:#3a1c1c; --na-bg:#26242a;
  --accent:#eb6834;
}
html{color-scheme:light dark}
body{
  margin:0; background:var(--plane); color:var(--ink);
  font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;
  -webkit-font-smoothing:antialiased;
}
.wrap{max-width:980px; margin:0 auto; padding:38px 22px 80px}
a{color:var(--accent)}

/* header */
.eyebrow{font-size:11px; letter-spacing:.14em; text-transform:uppercase;
  color:var(--accent); font-weight:600; margin:0 0 10px}
h1{font-size:clamp(28px,4.4vw,44px); line-height:1.1; margin:0 0 16px;
  letter-spacing:-.02em; font-weight:650}
.meta{display:flex; flex-wrap:wrap; gap:8px 26px; padding-bottom:22px;
  border-bottom:1px solid var(--rule); color:var(--muted); font-size:13px}
.meta b{color:var(--ink-2); font-weight:600}
.themetoggle{position:fixed; top:14px; right:14px; z-index:9;
  background:var(--card); color:var(--ink-2); border:1px solid var(--border);
  border-radius:999px; padding:7px 13px; font:inherit; font-size:12px; cursor:pointer}
.themetoggle:hover{color:var(--ink)}

/* sections */
section{margin-top:52px}
h2{font-size:12px; letter-spacing:.13em; text-transform:uppercase;
  color:var(--muted); font-weight:600; margin:0 0 4px}
h2 span{color:var(--ink)}
.lede{color:var(--ink-2); margin:0 0 20px; max-width:66ch}
.card{background:var(--card); border:1px solid var(--border); border-radius:14px;
  padding:22px 24px; margin-bottom:18px; overflow:hidden}
.card.tight{padding:6px 0 0}
.scroll{overflow-x:auto; -webkit-overflow-scrolling:touch}

/* tables */
table{width:100%; border-collapse:collapse; font-size:14px}
thead th{background:var(--plane); text-align:left; font-size:11px; font-weight:600;
  letter-spacing:.07em; text-transform:uppercase; color:var(--ink-2);
  padding:11px 14px; border-bottom:1px solid var(--rule); white-space:nowrap}
tbody td{padding:11px 14px; border-bottom:1px solid var(--grid); vertical-align:top}
tbody tr:last-child td{border-bottom:0}
td.n,th.n{text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap}
td.name{font-weight:600; white-space:nowrap}
tr.total td{border-top:2px solid var(--accent); font-weight:650}
.dim{color:var(--muted)}
.mdot{display:inline-block; width:9px; height:9px; border-radius:50%;
  margin-right:8px; vertical-align:baseline}

/* chips */
.chip{display:inline-block; padding:3px 11px; border-radius:999px;
  font-size:12px; font-weight:600; white-space:nowrap}
.chip.ok{background:var(--ok-bg); color:var(--ok)}
.chip.warn{background:var(--warn-bg); color:#8a5b00}
.chip.bad{background:var(--bad-bg); color:var(--bad)}
.chip.na{background:var(--na-bg); color:var(--na)}
@media (prefers-color-scheme:dark){
  :root:where(:not([data-theme="light"])) .chip.warn{color:var(--warn)}
}
:root[data-theme="dark"] .chip.warn{color:var(--warn)}

/* KPI tiles */
.tiles{display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(168px,1fr))}
.tile{background:var(--card); border:1px solid var(--border); border-radius:12px;
  padding:15px 17px}
.tile .k{font-size:11px; letter-spacing:.06em; text-transform:uppercase;
  color:var(--muted); font-weight:600}
.tile .v{font-size:27px; font-weight:650; margin-top:5px; letter-spacing:-.01em}
.tile .sub{font-size:12px; color:var(--ink-2); margin-top:2px}

/* charts */
svg{display:block; width:100%; height:auto; overflow:visible}
.grid{stroke:var(--grid); stroke-width:1}
.baseline{stroke:var(--rule); stroke-width:1}
.threshold{stroke:var(--bad); stroke-width:1}
.thlabel{fill:var(--bad); font-size:10px; font-weight:600}
.tick{fill:var(--muted); font-size:10px; font-variant-numeric:tabular-nums}
.axlabel{fill:var(--ink-2); font-size:12px}
.axlabel .dim{fill:var(--muted); font-size:11px}
.vlabel{fill:var(--ink-2); font-size:11px; font-variant-numeric:tabular-nums}
.legend{display:flex; flex-wrap:wrap; gap:8px 20px; margin:2px 0 16px;
  font-size:12px; color:var(--ink-2)}
.lg i{display:inline-block; width:11px; height:11px; border-radius:3px;
  margin-right:7px; vertical-align:-1px}

/* meaning strip */
.mstrip{margin-bottom:20px}
.mstrip:last-child{margin-bottom:4px}
.mshead{font-weight:600; font-size:14px; margin-bottom:8px}
.msbar{display:flex; gap:2px; height:16px; border-radius:4px; overflow:hidden}
.seg{display:block; min-width:3px}
.seg-ok{background:var(--ok)} .seg-na{background:var(--na)} .seg-bad{background:var(--bad)}
.mslegend{font-size:12px; color:var(--ink-2); margin-top:7px}
.mslegend b{color:var(--ink); font-variant-numeric:tabular-nums}

/* callout */
.callout{display:flex; gap:16px; align-items:center; background:var(--card);
  border:1px solid var(--border); border-left:4px solid var(--accent);
  border-radius:12px; padding:18px 22px; margin-top:18px}
.callout .rank{flex:0 0 40px; width:40px; height:40px; border-radius:50%;
  background:var(--accent); color:#fff; display:flex; align-items:center;
  justify-content:center; font-weight:650; font-size:19px}
.callout .k{font-size:11px; letter-spacing:.12em; text-transform:uppercase;
  color:var(--accent); font-weight:600}
.callout .v{font-size:20px; font-weight:650; margin-top:2px}
.note{font-size:13px; color:var(--ink-2); border-left:3px solid var(--rule);
  padding:2px 0 2px 14px; margin:16px 0 0}

/* sentence table */
.controls{display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin-bottom:14px}
.controls input[type=search],.controls select{
  background:var(--card); color:var(--ink); border:1px solid var(--border);
  border-radius:9px; padding:9px 12px; font:inherit; font-size:13px}
.controls input[type=search]{flex:1 1 240px; min-width:180px}
.controls label{display:flex; gap:7px; align-items:center; font-size:13px;
  color:var(--ink-2); cursor:pointer}
#count{font-size:13px; color:var(--muted); margin-left:auto}
/* The sentence table holds several columns of Indic script, which wraps badly in
   a narrow column. Give it a floor width and let the card scroll horizontally
   rather than squeezing the reference into a tall ribbon. */
#tbl{min-width:1060px}
#tbl th:nth-child(1){width:38px}
#tbl th:nth-child(2){width:18%}
#tbl th:nth-child(3){width:22%}
#tbl th:last-child{width:190px}
.native{font-size:15px; line-height:1.75}
.ref{color:var(--ink)}
.bt{color:var(--ink-2); font-size:13px; font-style:italic; margin-top:5px}
.jnote{color:var(--muted); font-size:12px; margin-top:5px}
ins{background:var(--ok-bg); color:var(--ok); text-decoration:none;
  border-radius:3px; padding:0 2px}
del{background:var(--bad-bg); color:var(--bad); border-radius:3px; padding:0 2px}
audio{width:170px; height:32px}
.empty{padding:26px; text-align:center; color:var(--muted)}
footer{margin-top:56px; padding-top:20px; border-top:1px solid var(--rule);
  color:var(--muted); font-size:12px}

/* index page */
.langgrid{display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(290px,1fr))}
.langcard{display:block; background:var(--card); border:1px solid var(--border);
  border-radius:14px; padding:20px 22px; text-decoration:none; color:inherit}
.langcard:hover{border-color:var(--accent)}
.langcard h3{margin:0 0 12px; font-size:19px; font-weight:650}
.langrow{display:flex; justify-content:space-between; gap:14px; font-size:13px;
  padding:7px 0; border-top:1px solid var(--grid); align-items:baseline}
.langrow b{flex:0 0 auto; white-space:nowrap; font-variant-numeric:tabular-nums}
/* Model name above its numbers rather than beside them: at card width a long
   label and a long value fight for the same line and both wrap badly. */
.lstat{padding:8px 0; border-top:1px solid var(--grid)}
.lstat .lname{font-size:13px; color:var(--ink-2)}
.lstat .lval{font-size:13px; font-weight:650; margin-top:1px;
  font-variant-numeric:tabular-nums}
@media (max-width:640px){
  .wrap{padding:26px 15px 60px}
  .card{padding:17px 15px}
  thead th,tbody td{padding:9px 10px}
}
@media print{
  .themetoggle,.controls{display:none}
  body{background:#fff}
}
"""


# ── sections ─────────────────────────────────────────────────────────────────
def _model_colour_vars(per_model: dict, keys: list[str]) -> str:
    """Per-model CSS custom properties, light and dark, both theme scopes.

    Emitted as variables rather than inline hex so a model keeps one identity
    across every chart and both themes, and so the dark steps are *chosen* rather
    than an automatic inversion of the light ones.
    """
    light = "".join(f"--m-{k}:{per_model[k]['colour']};" for k in keys)
    dark = "".join(f"--m-{k}:{per_model[k]['colour_dark']};" for k in keys)
    return (
        f":root{{{light}}}"
        f'@media (prefers-color-scheme:dark){{:root:where(:not([data-theme="light"])){{{dark}}}}}'
        f':root[data-theme="dark"]{{{dark}}}'
    )


def _glance_section(agg: dict) -> str:
    per_model, keys = agg["per_model"], agg["model_keys"]
    head = ("<tr><th>Model</th><th class='n'>n</th><th class='n'>Mean WER</th>"
            "<th class='n'>Mean CER</th><th class='n'>Word acc</th>"
            "<th class='n'>Script acc</th><th class='n'>Median RTF</th>"
            "<th class='n'>Empty</th></tr>")
    rows = []
    for k in keys:
        s_ = per_model[k]
        rows.append(
            f"<tr><td class='name'>"
            f"<span class='mdot' style='background:var(--m-{_e(k)})'></span>"
            f"{_e(s_['label'])}</td>"
            f"<td class='n dim'>{s_['count']}</td>"
            f"<td class='n'>{_pc(s_['mean_wer'], 1)}</td>"
            f"<td class='n'>{_pc(s_['mean_cer'], 1)}</td>"
            f"<td class='n'>{_pc(s_.get('word_accuracy'), 1)}</td>"
            f"<td class='n'>{_pc(s_.get('script_accuracy'), 1)}</td>"
            f"<td class='n'>{_rtf(s_['median_rtf'])}</td>"
            f"<td class='n'>{_pc(s_['empty_rate'], 1)}</td></tr>"
        )
    return (
        "<section><h2>01 — <span>At a glance</span></h2>"
        "<p class='lede'>Headline numbers for this run. The scored verdict, "
        "deployment analysis and developer feedback are in the PDF report; this view "
        "is for inspecting what happened.</p>"
        f"<div class='card tight'><div class='scroll'><table><thead>{head}</thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></div></section>"
    )


def _category_section(agg: dict) -> str:
    """Accuracy by acoustic condition — the degradation the paper scores."""
    per_model, keys = agg["per_model"], agg["model_keys"]
    conds = [c for c in config.CONDITIONS
             if any(c in (per_model[k].get("per_condition") or {}) for k in keys)]
    if not conds:
        return ""
    head = ("<tr><th>Condition</th><th class='n'>n</th>"
            + "".join(f"<th class='n'>{_e(per_model[k]['label'])}</th>" for k in keys)
            + "</tr>")
    rows = []
    for cond in conds:
        cells, count = [], 0
        for k in keys:
            cell = (per_model[k].get("per_condition") or {}).get(cond)
            if not cell:
                cells.append("<td class='n dim'>—</td>")
                continue
            count = max(count, cell["count"])
            cells.append(f"<td class='n'>{_pc(cell['wer'], 1)}</td>")
        rows.append(
            f"<tr><td class='name'>{_e(config.CONDITIONS[cond]['label'])}</td>"
            f"<td class='n dim'>{count}</td>{''.join(cells)}</tr>"
        )
    return (
        "<section><h2>02 — <span>Robustness by condition</span></h2>"
        "<p class='lede'>Mean word error rate under each acoustic and channel "
        "condition. The degradation from clean — not the clean figure — is what the "
        "readiness score measures.</p>"
        f"<div class='card tight'><div class='scroll'><table><thead>{head}</thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></div></section>"
    )


def _reframe_section(agg: dict) -> str:
    keys = agg["model_keys"]
    per_model = agg["per_model"]
    cause_rows = ""
    all_causes = [c for c in CAUSES
                  if any(per_model[k]["cause_distribution"].get(c) for k in keys)]
    if all_causes:
        head = ("<tr><th>Root cause</th>"
                + "".join(f"<th class='n'>{_e(per_model[k]['label'])}</th>" for k in keys)
                + "</tr>")
        body = "".join(
            f"<tr><td>{_e(c)}</td>"
            + "".join(f"<td class='n'>{per_model[k]['cause_distribution'].get(c, 0)}</td>"
                      for k in keys)
            + "</tr>"
            for c in all_causes
        )
        cause_rows = (f"<div class='card tight'><div class='scroll'><table><thead>{head}"
                      f"</thead><tbody>{body}</tbody></table></div></div>")

    return (
        "<section><h2>03 — <span>Surface artefacts</span></h2>"
        "<p class='lede'>A high word error rate is not automatically a bad model. "
        "Word-boundary placement, zero-width joiners and numeral rendering differ "
        "between a translation model and a speech recognizer without any meaning "
        "being lost. Those cases are counted separately here instead of being "
        "folded into one alarming number.</p>"
        f"<div class='card'>{_meaning_strip(agg)}</div>"
        f"{cause_rows}"
        f"<p class='note'>{_e(agg['caveat'])}</p></section>"
    )


def _sentences_section(agg: dict) -> str:
    present = sorted({c for k in agg["model_keys"]
                      for c in (agg["per_model"][k].get("per_category") or {})},
                     key=lambda c: config.CATEGORIES.index(c)
                     if c in config.CATEGORIES else 99)
    opts = "".join(f'<option value="{_e(c)}">{_e(_cat_label(c))}</option>'
                   for c in present)
    return (
        "<section><h2>04 — <span>Every utterance</span></h2>"
        "<p class='lede'>The reference text against each model's transcript, "
        "word-diffed, with the back-translated English and the judge's reason. "
        "Play the clip to hear exactly what the models heard.</p>"
        "<div class='controls'>"
        "<input type='search' id='q' placeholder='Search English, reference or transcript…'>"
        f"<select id='catf'><option value=''>All categories</option>{opts}</select>"
        "<label><input type='checkbox' id='dis'> Only where models disagree</label>"
        "<span id='count'></span></div>"
        "<div class='card tight'><div class='scroll'><table id='tbl'><thead></thead>"
        "<tbody></tbody></table></div><div class='empty' id='none' hidden>"
        "Nothing matches those filters.</div></div></section>"
    )


# ── client-side sentence table ───────────────────────────────────────────────
# A raw string so the regexes and template literals survive intact. Reads the
# RESULTS / MODELS / THRESHOLD constants injected just above it.
_TABLE_JS = r"""
const $ = id => document.getElementById(id);

// Theme toggle. The stylesheet declares dark twice — under prefers-color-scheme
// for the OS setting and under [data-theme] for this button — so an explicit
// choice wins over the OS in both directions.
(function(){
  const btn = document.createElement('button');
  btn.className = 'themetoggle';
  const apply = t => {
    if (t) document.documentElement.setAttribute('data-theme', t);
    else document.documentElement.removeAttribute('data-theme');
    const dark = t === 'dark' || (!t && matchMedia('(prefers-color-scheme:dark)').matches);
    btn.textContent = dark ? 'Light' : 'Dark';
  };
  let cur = null;
  try { cur = localStorage.getItem('bench-theme'); } catch (e) {}
  apply(cur);
  btn.onclick = () => {
    const dark = document.documentElement.getAttribute('data-theme') === 'dark'
      || (!document.documentElement.hasAttribute('data-theme')
          && matchMedia('(prefers-color-scheme:dark)').matches);
    cur = dark ? 'light' : 'dark';
    try { localStorage.setItem('bench-theme', cur); } catch (e) {}
    apply(cur);
  };
  document.body.appendChild(btn);
})();

const esc = s => String(s == null ? '' : s)
  .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// Mirrors metrics.normalize: strip invisibles, fold native digits to ASCII, drop
// punctuation, collapse whitespace. Kept in step with the Python so the diff a
// reader sees matches the WER that was scored.
const ZW = /[​‌‍⁠﻿]/g;
const PUNCT = /[.,!?;:"'`()\[\]{}<>\/\\|@#$%^&*_+=~—–\-।॥‘’“”…₹]/g;
const DIGIT_ZEROS = [0x0C66, 0x0B66, 0x09E6];
function foldDigits(s) {
  let out = '';
  for (const ch of s) {
    const c = ch.codePointAt(0);
    let done = false;
    for (const z of DIGIT_ZEROS) {
      if (c >= z && c <= z + 9) { out += String(c - z); done = true; break; }
    }
    if (!done) out += ch;
  }
  return out;
}
const norm = s => foldDigits(String(s || '').normalize('NFC').replace(ZW, ''))
  .replace(PUNCT, ' ').replace(/\s+/g, ' ').trim();

// Word-level LCS diff — shows what actually moved rather than a similarity score.
function diff(refRaw, hypRaw) {
  const a = norm(refRaw).split(' ').filter(Boolean);
  const b = norm(hypRaw).split(' ').filter(Boolean);
  if (!a.length && !b.length) return '<span class="dim">— empty —</span>';
  const n = a.length, m = b.length;
  const L = Array.from({length: n + 1}, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--)
    for (let j = m - 1; j >= 0; j--)
      L[i][j] = a[i] === b[j] ? L[i + 1][j + 1] + 1 : Math.max(L[i + 1][j], L[i][j + 1]);
  let i = 0, j = 0, out = '';
  while (i < n && j < m) {
    if (a[i] === b[j]) { out += esc(a[i]) + ' '; i++; j++; }
    else if (L[i + 1][j] >= L[i][j + 1]) { out += '<del>' + esc(a[i]) + '</del> '; i++; }
    else { out += '<ins>' + esc(b[j]) + '</ins> '; j++; }
  }
  while (i < n) { out += '<del>' + esc(a[i++]) + '</del> '; }
  while (j < m) { out += '<ins>' + esc(b[j++]) + '</ins> '; }
  return out.trim();
}

function jinfo(r, key) {
  const m = ((r.judge || {}).models || {})[key] || {};
  return m;
}

function header() {
  let h = '<tr><th>#</th><th>English source</th><th>Reference</th>';
  for (const m of MODELS) h += '<th>' + esc(m.label) + '</th>';
  h += '<th>Audio</th></tr>';
  $('tbl').tHead.innerHTML = h;
}

function cell(r, m) {
  const e = (r.models || {})[m.key];
  if (!e) return '<td class="dim">—</td>';
  const j = jinfo(r, m.key);
  const wer = e.wer == null ? '—' : (e.wer * 100).toFixed(1) + '%';
  const score = j.score == null ? null : j.score;
  const kept = score == null ? '' :
    (score >= THRESHOLD
      ? '<span class="chip ok">' + score + '</span>'
      : '<span class="chip bad">' + score + '</span>');
  let out = '<td><div class="native">' + diff(r.reference, e.text || '') + '</div>';
  if (e.english) out += '<div class="bt">' + esc(e.english) + '</div>';
  out += '<div class="jnote">WER ' + wer + ' ' + kept;
  if (j.note) out += ' · ' + esc(j.note);
  if (e.asr_sec != null) out += ' · ' + e.asr_sec.toFixed(2) + 's';
  out += '</div></td>';
  return out;
}

function render() {
  const q = $('q').value.trim().toLowerCase();
  const cat = $('catf').value;
  const onlyDis = $('dis').checked;

  const rows = RESULTS.filter(r => {
    if (r.error) return false;
    if (cat && !(r.categories || []).includes(cat)) return false;
    if (onlyDis) {
      const wers = MODELS.map(m => ((r.models || {})[m.key] || {}).wer)
        .filter(v => v != null);
      if (wers.length < 2 || Math.max(...wers) - Math.min(...wers) < 1e-9) return false;
    }
    if (q) {
      let hay = (r.english || '') + ' ' + (r.reference || '');
      for (const m of MODELS) {
        const e = (r.models || {})[m.key] || {};
        hay += ' ' + (e.text || '') + ' ' + (e.english || '');
      }
      if (!hay.toLowerCase().includes(q)) return false;
    }
    return true;
  });

  const body = rows.map(r => {
    let tr = '<tr><td class="n dim">' + r.id + '</td>';
    tr += '<td>' + esc(r.english) + '<div class="jnote">'
       + esc((r.categories || []).join(', ')) + '</div></td>';
    tr += '<td><div class="native ref">' + esc(r.reference) + '</div></td>';
    for (const m of MODELS) tr += cell(r, m);
    tr += '<td>' + (r.audio_path
      ? '<audio controls preload="none" src="' + esc(r.audio_path) + '"></audio>'
      : '<span class="dim">—</span>') + '</td>';
    return tr + '</tr>';
  }).join('');

  $('tbl').tBodies[0].innerHTML = body;
  $('none').hidden = rows.length > 0;
  $('count').textContent = rows.length + ' of ' + RESULTS.filter(r => !r.error).length
    + ' sentences';
}

header();
for (const el of ['q', 'catf', 'dis']) {
  $(el).addEventListener(el === 'q' ? 'input' : 'change', render);
}
render();
"""


# ── page assembly ────────────────────────────────────────────────────────────
def _head(title: str, extra_css: str = "") -> str:
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{_e(title)}</title><style>{_CSS}{extra_css}</style>"
        "</head><body><div class='wrap'>"
    )


def _meta_row(pairs: list[tuple[str, str]]) -> str:
    return "<div class='meta'>" + "".join(
        f"<span>{_e(k)} <b>{_e(v)}</b></span>" for k, v in pairs if v
    ) + "</div>"


def render_html(agg: dict, results: list[dict], meta: dict) -> str:
    """Render the self-contained per-language report."""
    per_model, keys = agg["per_model"], agg["model_keys"]
    lang_name = agg["language_name"]
    title = f"{lang_name} ASR — Model Comparison"

    models_json = json.dumps(
        [{"key": k, "label": per_model[k]["label"]} for k in keys]
    )
    results_json = json.dumps(results, ensure_ascii=False).replace("<", "\\u003c")

    body = [
        _head(title, _model_colour_vars(per_model, keys)),
        "<p class='eyebrow'>Evaluation report</p>",
        f"<h1>{_e(title)}</h1>",
        _meta_row([
            ("Date", meta.get("created", "")),
            ("Sentences", str(agg["succeeded"])),
            ("Reference", meta.get("reference_engine", "IndicTrans2")),
            ("Speech", meta.get("tts_engine", "IndicF5")),
            ("Back-translation", meta.get("backtranslate", "")),
            ("Decoder", meta.get("decoder", "")),
            ("Judge", config.JUDGE_MODEL if meta.get("judge") else "disabled"),
        ]),
        _glance_section(agg),
        _category_section(agg),
        _reframe_section(agg),
        _sentences_section(agg),
        f"<footer>Run <b>{_e(meta.get('run_id', ''))}</b> · "
        f"{agg['errored']} errored of {agg['total']} attempted · "
        f"generated offline, no external assets.</footer>",
        "</div><script>",
        f"const RESULTS = {results_json};",
        f"const MODELS = {models_json};",
        f"const THRESHOLD = {config.MEANING_THRESHOLD};",
        _TABLE_JS,
        "</script></body></html>",
    ]
    return "".join(body)


def render_index(aggs: dict, meta: dict) -> str:
    """Cross-language triage index. The scored cross-language verdict is in the PDF."""
    title = "SraVaani Evaluation — Run Index"
    all_keys: list[str] = []
    for agg in aggs.values():
        for k in agg["model_keys"]:
            if k not in all_keys:
                all_keys.append(k)

    head = ("<tr><th>Language</th><th class='n'>Utterances</th>"
            + "".join(f"<th class='n'>{_e(config.MODELS.get(k, {}).get('label', k))}"
                      " WER</th>" for k in all_keys)
            + "</tr>")
    rows = []
    for lang, agg in aggs.items():
        cells = []
        for k in all_keys:
            s_ = (agg.get("per_model") or {}).get(k)
            cells.append(f"<td class='n'>{_pc(s_['mean_wer'], 1)}</td>" if s_
                         else "<td class='n dim'>n/a</td>")
        rows.append(
            f"<tr><td class='name'><a href='{_e(lang)}/report.html'>"
            f"{_e(agg['language_name'])}</a></td>"
            f"<td class='n dim'>{agg['succeeded']}</td>{''.join(cells)}</tr>"
        )

    cards = []
    for lang, agg in aggs.items():
        detail = []
        for k in agg["model_keys"]:
            s_ = agg["per_model"][k]
            detail.append(
                f"<div class='lstat'><div class='lname'>"
                f"<span class='mdot' style='background:var(--m-{_e(k)})'></span>"
                f"{_e(s_['label'])}</div>"
                f"<div class='lval'>{_pc(s_['mean_wer'], 1)} WER · "
                f"{_pc(s_['mean_cer'], 1)} CER · {_rtf(s_['median_rtf'])}</div></div>"
            )
        cards.append(
            f"<a class='langcard' href='{_e(lang)}/report.html'>"
            f"<h3>{_e(agg['language_name'])}</h3>{''.join(detail)}"
            f"<div class='langrow'><span class='dim'>Utterances</span>"
            f"<b>{agg['succeeded']}</b></div></a>"
        )

    stub = {k: {"colour": config.MODELS.get(k, {}).get("colour", "#2a78d6"),
                "colour_dark": config.MODELS.get(k, {}).get("colour_dark", "#3987e5")}
            for k in all_keys}

    return "".join([
        _head(title, _model_colour_vars(stub, all_keys)),
        "<p class='eyebrow'>Triage view</p>",
        f"<h1>{_e(title)}</h1>",
        _meta_row([
            ("Date", meta.get("created", "")),
            ("Subjects", ", ".join(config.subject_cfg(k)["display_name"]
                                   for k in config.SUBJECT_KEYS)),
            ("Languages", ", ".join(aggs[l]["language_name"] for l in aggs)),
            ("Reference", meta.get("reference_engine", "IndicTrans2")),
        ]),
        "<section><h2>Word error rate by language</h2>"
        "<p class='lede'>Every language runs the same English source sentences on "
        "Track A, so those columns are comparable. The scored production-readiness "
        "verdict, latency analysis and developer feedback are in the PDF report.</p>"
        f"<div class='card tight'><div class='scroll'><table><thead>{head}</thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div></div></section>",
        f"<section><h2>Per-language detail</h2>"
        f"<div class='langgrid'>{''.join(cards)}</div></section>",
        f"<p class='note'>{_e(CAVEAT)}</p>",
        f"<footer>Run <b>{_e(meta.get('run_id', ''))}</b> · triage view; "
        "the deliverable is the PDF.</footer>",
        "</div></body></html>",
    ])


# ── writers ──────────────────────────────────────────────────────────────────
def write_report(
    results: list[dict], out_dir: Path, meta: dict,
    lang: str | None = None, model_keys: list[str] | None = None,
) -> dict:
    """Write report.json + report.html for one language. Returns the aggregate."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate(results, lang=lang, model_keys=model_keys)
    (out_dir / "report.json").write_text(
        json.dumps({"meta": meta, "summary": agg}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "report.html").write_text(
        render_html(agg, results, meta), encoding="utf-8"
    )
    return agg


def write_index(aggs: dict, out_dir: Path, meta: dict) -> None:
    """Write the cross-language index.html + a combined report.json."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(render_index(aggs, meta), encoding="utf-8")
    (out_dir / "report.json").write_text(
        json.dumps({"meta": meta, "languages": aggs}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

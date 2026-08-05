"""
Production readiness scoring (report §13) and the findings §16 cites.

One weighted score out of 100 across the eight dimensions in
``config.READINESS_WEIGHTS``, each with a plain-language justification, because a
number without its reasoning is not reviewable.

Three scoring decisions that shape the verdict, stated here rather than buried:

**Robustness scores the degradation, not the clean baseline.** A model that is
excellent on clean audio and collapses at 10 dB SNR is not deployable. The input is
the relative WER increase from clean to the worst condition.

**Language coverage scores the spread, not the mean.** Averaging hides a broken
language, and Assamese has roughly half the transcribed material Odia does (30 h against
53 h), so a gap is a live possibility rather than a hypothetical. It also applies to only
one of the three subjects: the two Odia-only checkpoints have nothing to spread across, so
the dimension is excluded for them rather than scored.

**A dimension that could not be measured is excluded and the weights renormalised**,
not scored zero. A CPU-only run cannot measure GPU utilisation; scoring that as zero
would report the model as worse than it is, which is the opposite of useful. Excluded
dimensions are listed in the output so the reader knows the score's basis.

Pure functions over an evidence dict — no I/O, no models, fully unit-testable.
"""

from . import config

SEVERITY_ORDER = {"High": 0, "Medium": 1, "Low": 2, "N/A": 3}

# Categories whose correct output is derivable from the recognised content, so a
# post-processing pass is a real option. For a proper noun or an unusual word it is not:
# there is nothing to normalise towards, and recommending one would be empty advice.
_STRUCTURED_CATEGORIES = {"numbers", "currency", "dates", "phone_numbers", "addresses"}


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def band(total: float) -> str:
    """Map a score onto its recommendation band."""
    for floor, label in config.READINESS_BANDS:
        if total >= floor:
            return label
    return config.READINESS_BANDS[-1][1]


# ── individual dimensions ────────────────────────────────────────────────────
# Each returns (fraction_earned | None, justification). None means "not measurable",
# which excludes the dimension from the total rather than scoring it zero.

def _score_accuracy(ev: dict):
    acc = ev.get("accuracy") or {}
    per_track = {t: v.get("mean_wer") for t, v in acc.items()
                 if isinstance(v, dict) and v.get("mean_wer") is not None}
    if not per_track:
        return None, "No word error rate was measured."

    # Real speech is the deployment reality, so Track B dominates. When only one
    # track ran, that track carries the whole weight.
    weights = {t: config.TRACK_WEIGHTS.get(t, 0.0) for t in per_track}
    total_w = sum(weights.values()) or 1.0
    wer = sum(per_track[t] * weights[t] for t in per_track) / total_w

    frac = 1.0 - (wer / config.WER_ZERO_AT)
    parts = ", ".join(f"Track {t} {per_track[t]:.1%}" for t in sorted(per_track))
    basis = ("weighted 70/30 towards real speech" if len(per_track) > 1
             else "single track only")
    return _clamp01(frac), (
        f"Weighted word error rate {wer:.1%} ({parts}; {basis}). Scores zero at "
        f"{config.WER_ZERO_AT:.0%} WER."
    )


def _score_robustness(ev: dict):
    rb = ev.get("robustness") or {}
    rel = rb.get("worst_relative_increase")
    if rel is None:
        return None, ("Only one acoustic condition was tested, so degradation under "
                      "adverse audio could not be measured.")
    frac = 1.0 - (rel / config.ROBUSTNESS_ZERO_AT)
    key = rb.get("worst_condition")
    # The condition's own label, as every table in the report prints it — the bare config
    # key ("telephone") reads as a summary of something the reader has to guess at.
    worst = ((config.CONDITIONS.get(key) or {}).get("label") or key
             or "the worst condition")
    worst = worst[:1].lower() + worst[1:]
    return _clamp01(frac), (
        f"Word error rate rises {rel:.0%} from clean audio to {worst} "
        f"({rb.get('baseline_wer', 0):.1%} → {rb.get('worst_wer', 0):.1%}). Scores "
        f"zero at a {config.ROBUSTNESS_ZERO_AT:.0%} increase. This dimension scores "
        f"the degradation, not the clean baseline."
    )


def _score_latency(ev: dict):
    lat = ev.get("latency") or {}
    rtf = (lat.get("rtf") or {})
    median, p95 = rtf.get("median"), rtf.get("p95")
    if median is None:
        return None, "No inference latency was recorded."

    frac = 0.0
    for ceiling, value in config.LATENCY_BANDS:
        if median < ceiling:
            frac = value
            break
    note = (f"Median real-time factor {median:.2f}x"
            + (f", 95th percentile {p95:.2f}x" if p95 is not None else ""))
    # A p95 above real time is a tail risk a median hides, and interactive use is
    # sized on the tail rather than the average.
    if p95 is not None and p95 > 1.0 and median <= 1.0:
        frac *= 0.75
        note += (". Penalised: the tail exceeds real time even though the median does "
                 "not, which is what interactive deployments are sized against")
    return _clamp01(frac), note + "."


def _score_failure_modes(ev: dict):
    fm = ev.get("failure_modes") or {}
    rate = fm.get("catastrophic_rate")
    if rate is None:
        return None, "Catastrophic output rate was not measured."
    frac = 1.0 - (rate / 0.10)          # 10% catastrophic output scores zero
    detail = fm.get("breakdown") or {}
    named = ", ".join(f"{k} {v}" for k, v in detail.items() if v) or "none observed"
    return _clamp01(frac), (
        f"{rate:.1%} of utterances produced unusable output ({named}). Scores zero at "
        "10%. Counts empty, wrong-script, truncated and runaway transcripts."
    )


def _score_calibration(ev: dict):
    cf = ev.get("confidence") or {}
    if not cf.get("available"):
        # The probe's own reason is more specific than any sentence written here, so use
        # it alone rather than restating it — the two together printed the same fact twice.
        reason = (cf.get("reason") or "").strip().rstrip(".")
        return None, (
            (reason[:1].upper() + reason[1:] + ". " if reason
             else "The model exposed no usable confidence score. ")
            + "Confidence calibration could not be assessed."
        )
    ece = cf.get("ece")
    if ece is None:
        return None, "Confidence was present but calibration could not be computed."

    frac = _clamp01(1.0 - (ece / 0.30))     # ECE 0.30 or worse scores zero
    note = f"Expected calibration error {ece:.3f} ({cf.get('verdict', 'unrated')})"
    # Separation is scored alongside calibration, in three bands. A perfectly
    # calibrated score that cannot rank correctness is still unusable for routing,
    # which is the main reason a deployment wants a confidence at all.
    strength = cf.get("strength")
    if strength == "none":
        frac *= 0.35
        note += (". Heavily penalised: confidence does not separate correct from "
                 "incorrect output at all, so it cannot gate a review queue")
    elif strength == "weak":
        frac *= 0.65
        note += (f". Penalised: correct and incorrect output differ by only "
                 f"{cf.get('gap')} in mean confidence, too narrow a margin to place a "
                 f"routing threshold on")
    return frac, note + "."


def _score_language_coverage(ev: dict):
    langs = ev.get("languages") or {}
    wers = {k: v.get("mean_wer") for k, v in langs.items()
            if isinstance(v, dict) and v.get("mean_wer") is not None}
    if len(wers) < 2:
        return None, ("Fewer than two languages were evaluated, so cross-language "
                      "consistency could not be assessed.")
    best = min(wers, key=lambda k: wers[k])
    worst = max(wers, key=lambda k: wers[k])
    spread = wers[worst] - wers[best]
    frac = 1.0 - (spread / config.COVERAGE_SPREAD_ZERO_AT)
    detail = ", ".join(f"{config.lang_name(k) if k in config.LANGUAGES else k} "
                       f"{v:.1%}" for k, v in sorted(wers.items(), key=lambda kv: kv[1]))
    return _clamp01(frac), (
        f"Word error rate spans {spread:.1%} across languages ({detail}). Scores zero "
        f"at a {config.COVERAGE_SPREAD_ZERO_AT:.0%} spread. This dimension scores the "
        "spread rather than the mean, because an average hides a broken language."
    )


def _score_memory(ev: dict):
    res = ev.get("resources") or {}
    rss = (res.get("rss_mb") or {}).get("max")
    vram = (res.get("cuda_peak_mb") or {}).get("max")
    if rss is None and vram is None:
        return None, "Memory use was not measured."

    # Resident-set size covers the whole process. With several models loaded together it is
    # their combined footprint, so charging it to one of them would report a 900 MB model as
    # using 14 GB. Excluded and the weights renormalised, per the same rule that governs any
    # dimension this run could not attribute — not scored zero.
    if res.get("rss_attributable") is False and not vram:
        n = res.get("models_resident") or "several"
        return None, (
            f"Process memory could not be attributed to one model: {n} models were "
            "resident together, so the measured resident-set size is their combined "
            "footprint. Run a single model per process to score this dimension.")

    # Full marks at or below MEMORY_FULL_MARKS_FRACTION of budget, zero at 100%.
    headroom = max(1e-6, 1.0 - config.MEMORY_FULL_MARKS_FRACTION)

    def _frac(used, budget):
        return (1.0 - (used / budget)) / headroom

    fracs, parts = [], []
    if rss is not None:
        fracs.append(_frac(rss, config.MEMORY_BUDGET_MB))
        parts.append(f"Peak process memory {rss:,.0f} MB of the "
                     f"{config.MEMORY_BUDGET_MB:,} MB budget")
    if vram:
        fracs.append(_frac(vram, config.VRAM_BUDGET_MB))
        parts.append(f"peak VRAM {vram:,.0f} MB of the "
                     f"{config.VRAM_BUDGET_MB:,} MB budget")
    # Not str.capitalize() — that lowercases everything after the first character, which
    # turned "MB" into "mb" and "VRAM" into "vram" in the printed report.
    return _clamp01(min(fracs)), (
        "; ".join(parts)
        + f". Full marks at or under {config.MEMORY_FULL_MARKS_FRACTION:.0%} of budget."
    )


def _score_gpu_utilisation(ev: dict):
    res = ev.get("resources") or {}
    util = res.get("gpu_util_percent")
    if not res.get("gpu_available") or not util or util.get("mean") is None:
        return None, ("GPU utilisation was not measured — the run was CPU-only or "
                      "NVML was unavailable. This dimension is excluded from the "
                      "score rather than counted as zero.")
    mean = util["mean"]
    rtf = ((ev.get("latency") or {}).get("rtf") or {}).get("median")
    frac = _clamp01(mean / 80.0)        # 80% mean utilisation is full marks
    note = f"Mean GPU utilisation {mean:.0f}% during inference"
    if rtf is not None and rtf > 0.5 and mean < 40:
        note += (f", while the real-time factor is {rtf:.2f}x. Low utilisation "
                 "alongside slow inference points at a data-path or batching "
                 "bottleneck rather than a compute limit — a fixable inefficiency")
    return frac, note + "."


_DIMENSIONS = {
    "recognition_accuracy": _score_accuracy,
    "robustness": _score_robustness,
    "latency": _score_latency,
    "failure_modes": _score_failure_modes,
    "confidence_calibration": _score_calibration,
    "language_coverage": _score_language_coverage,
    "memory_usage": _score_memory,
    "gpu_utilisation": _score_gpu_utilisation,
}


# ── the score ────────────────────────────────────────────────────────────────
def score_readiness(evidence: dict) -> dict:
    """Compute the weighted production readiness score from measured evidence.

    Returns per-dimension points, earned/available weight, the renormalised total out
    of 100, the recommendation band, and the justification for each dimension.
    """
    dims, excluded = {}, []
    available_weight = 0.0
    earned_weight = 0.0

    for key, label in config.READINESS_CRITERIA:
        weight = config.READINESS_WEIGHTS[key]
        frac, why = _DIMENSIONS[key](evidence)
        if frac is None:
            excluded.append(key)
            dims[key] = {
                "label": label, "weight": weight, "measured": False,
                "fraction": None, "points": None, "justification": why,
            }
            continue
        available_weight += weight
        earned_weight += weight * frac
        dims[key] = {
            "label": label, "weight": weight, "measured": True,
            "fraction": round(frac, 4), "points": round(weight * frac, 1),
            "justification": why,
        }

    total = round(100.0 * earned_weight / available_weight, 1) if available_weight else 0.0
    # Band on the value as the report PRINTS it. Reading the band off 59.6 while the page
    # shows "60/100" produced "60/100 — Research Only" directly above a legend saying
    # 60-79 is Suitable with Improvements, which reads as a contradiction rather than as
    # rounding.
    recommendation = band(round(total))

    return {
        "dimensions": dims,
        "total": total,
        "available_weight": round(available_weight, 1),
        "excluded_dimensions": excluded,
        "renormalised": bool(excluded),
        "recommendation": recommendation,
        "ready": recommendation == config.READINESS_BANDS[0][1],
        "bands": [{"floor": f, "label": l} for f, l in config.READINESS_BANDS],
        "basis_note": (
            f"Scored over {available_weight:.0f} of 100 available weight and "
            f"renormalised, because "
            f"{', '.join(dims[k]['label'].lower() for k in excluded)} could not be "
            f"measured in this run."
        ) if excluded else "Scored over the full 100 points; every dimension was measured.",
    }


# ── multiple subjects ────────────────────────────────────────────────────────
def score_all_models(evidence_by_model: dict) -> dict:
    """Score each subject separately.

    Deliberately no ranking and no aggregate "best model" — the three subjects have
    different scopes (one multilingual, two Odia-only) and different sizes, so a league
    table would invite exactly the comparison this evaluation is not making. Situational
    fit is section 11's job, in prose, with the measurement attached.
    """
    return {key: score_readiness(ev) for key, ev in evidence_by_model.items()}


def _finding_signature(f: dict) -> tuple:
    """What makes two findings "the same issue" across models."""
    return (f["area"], f["finding"])


def merge_findings(findings_by_model: dict) -> list[dict]:
    """Combine per-model findings into the cross-model list for §15.

    Findings that fire for more than one model are merged into a single family-level
    observation carrying every affected model's evidence. That is more useful to the
    ARTPARK team than the same note repeated three times: a weakness shared by a
    FastConformer, an RNNT checkpoint and a Whisper fine-tune points at the training data
    or the pipeline rather than at any one architecture.

    Re-numbered F-01 upward after sorting by severity, then by breadth (issues affecting
    more models first).
    """
    merged: dict[tuple, dict] = {}
    for model_key, findings in findings_by_model.items():
        label = config.MODELS.get(model_key, {}).get("label", model_key)
        for f in findings:
            sig = _finding_signature(f)
            if sig not in merged:
                merged[sig] = {
                    "area": f["area"], "finding": f["finding"],
                    "severity": f["severity"], "recommendation": f["recommendation"],
                    "models": [], "evidence_by_model": {},
                }
            entry = merged[sig]
            entry["models"].append(label)
            entry["evidence_by_model"][label] = f["evidence"]
            # Keep the worst severity seen across models.
            if SEVERITY_ORDER.get(f["severity"], 9) < SEVERITY_ORDER.get(entry["severity"], 9):
                entry["severity"] = f["severity"]

    out = list(merged.values())
    out.sort(key=lambda d: (SEVERITY_ORDER.get(d["severity"], 9), -len(d["models"]),
                            d["area"]))
    for i, row in enumerate(out, start=1):
        row["id"] = f"F-{i:02d}"
        row["shared"] = len(row["models"]) > 1
        row["affects"] = ", ".join(row["models"])
    return out


# ── findings that §15 cites ──────────────────────────────────────────────────
def derive_findings(evidence: dict, score: dict) -> list[dict]:
    """Numbered, evidence-backed findings for the developer-feedback section.

    Derived from the run so the recommendations reference measurements rather than
    opinions. Sorted by severity, then numbered F-01 upward.
    """
    found: list[dict] = []

    def add(area, severity, finding, evidence_text, recommendation):
        found.append({"area": area, "severity": severity, "finding": finding,
                      "evidence": evidence_text, "recommendation": recommendation})

    dims = score.get("dimensions") or {}
    cf = evidence.get("confidence") or {}
    rb = evidence.get("robustness") or {}
    fm = evidence.get("failure_modes") or {}
    lat = evidence.get("latency") or {}
    langs = evidence.get("languages") or {}
    errs = evidence.get("errors") or {}

    # Confidence — the highest-value engineering feedback when it is broken, because
    # everything downstream that wants to route or gate depends on it.
    if not cf.get("available"):
        add("Confidence", "High",
            "The model exposes no usable per-utterance confidence score.",
            cf.get("reason") or "No score field was found on returned hypotheses.",
            "Expose a normalised per-utterance confidence (and ideally per-token) in "
            "the released wrapper. Without it, deployments cannot route low-certainty "
            "output for human review, which forces either blind trust or full review "
            "of everything.")
    else:
        if cf.get("strength") in ("none", "weak"):
            add("Confidence", "High" if cf.get("strength") == "none" else "Medium",
                ("Confidence does not separate correct from incorrect transcripts."
                 if cf.get("strength") == "none" else
                 "Confidence separates correct from incorrect output too weakly to "
                 "route on."),
                f"Mean confidence {cf.get('mean_confidence_correct')} on correct "
                f"output versus {cf.get('mean_confidence_incorrect')} on incorrect — "
                f"a gap of {cf.get('gap')}.",
                "Investigate the score's derivation. A confidence that does not rank "
                "correctness cannot gate a review queue, which is its main purpose.")
        if (cf.get("ece") or 0) > 0.15:
            add("Confidence", "Medium",
                "Confidence is poorly calibrated.",
                f"Expected calibration error {cf.get('ece')}"
                + (" (systematically overconfident)" if cf.get("overconfident")
                   else " (systematically underconfident)") + ".",
                "Apply post-hoc calibration — temperature scaling on a held-out split "
                "is usually sufficient — so a reported 0.9 means roughly 90% correct.")
        if (cf.get("high_confidence_failure_rate") or 0) > 0.05:
            add("Confidence", "High",
                "The model is confidently wrong on a meaningful share of utterances.",
                f"{cf['high_confidence_failure_rate']:.1%} of utterances were "
                f"transcribed incorrectly while reporting confidence above "
                f"{config.HIGH_CONFIDENCE}.",
                "These are the dangerous cases for unattended deployment: a "
                "downstream system will act on them. Worth error analysis on this "
                "subset specifically.")

    # Robustness. Name the condition as the report labels it, not by its config key —
    # "telephone" alone reads as a guess where "telephone band 8 kHz + mu-law" is the
    # thing that was actually applied.
    if (rb.get("worst_relative_increase") or 0) > 1.0:
        worst_cond = rb.get("worst_condition")
        cond_label = ((config.CONDITIONS.get(worst_cond) or {}).get("label")
                      or (worst_cond or "the worst condition"))
        # First character only — .lower() on the whole label turns "8 kHz" into "8 khz".
        cond_label = cond_label[:1].lower() + cond_label[1:]
        add("Robustness", "High",
            f"Accuracy degrades sharply under {cond_label}.",
            f"Word error rate rises from {rb.get('baseline_wer'):.1%} on clean audio "
            f"to {rb.get('worst_wer'):.1%} — a {rb['worst_relative_increase']:.0%} "
            "relative increase.",
            "Add matched augmentation to fine-tuning for this condition. Telephone-"
            "band and additive-noise augmentation are cheap and usually recover most "
            "of the gap.")

    # Failure modes.
    breakdown = fm.get("breakdown") or {}
    if breakdown.get("empty"):
        add("Failure modes", "High",
            "The model returns empty transcripts for some inputs.",
            f"{breakdown['empty']} utterance(s) produced no output at all.",
            "Empty output is indistinguishable from silence to a caller-facing "
            "system. Return a low-confidence best guess, or a distinct explicit "
            "signal the caller can branch on.")
    if breakdown.get("wrong_script"):
        add("Failure modes", "High",
            "Some transcripts are emitted in the wrong script.",
            f"{breakdown['wrong_script']} utterance(s) contained mostly non-target "
            "script characters.",
            "Likely language confusion in the shared multilingual head. Consider "
            "constraining the output vocabulary once the language is known, or "
            "exposing the language-identification posterior so callers can detect it.")
    if breakdown.get("hallucinated"):
        add("Failure modes", "Medium",
            "The decoder produces runaway output on some inputs.",
            f"{breakdown['hallucinated']} utterance(s) returned more than twice the "
            "reference length.",
            "Add a length or repetition penalty at decode time; runaway output is "
            "both a cost and a latency risk in production.")

    # Latency.
    if lat.get("bottleneck") == "model_loading":
        add("Latency", "Medium",
            "Model loading dominates total processing time.",
            f"Load takes {lat.get('model_load_sec')}s against "
            f"{lat.get('inference_total_sec')}s of total inference across the run.",
            "The fix is deployment shape, not kernel optimisation: keep the model "
            "warm in a long-lived worker pool and never pay load cost per request. "
            "Documenting a recommended serving pattern would help adopters.")
    rtf = (lat.get("rtf") or {})
    if (rtf.get("median") or 0) > 1.0:
        add("Latency", "High",
            "Inference is slower than real time.",
            f"Median real-time factor {rtf['median']:.2f}x.",
            "Rules out interactive use at this configuration. Quantisation, batching "
            "or the streaming variant are the levers.")
    elif (rtf.get("p95") or 0) > 1.0:
        add("Latency", "Medium",
            "The latency tail exceeds real time even though the median does not.",
            f"Median {rtf.get('median')}x but 95th percentile {rtf['p95']}x.",
            "Interactive deployments are sized on the tail. Worth identifying whether "
            "the slow tail correlates with utterance length or content.")

    # Language coverage.
    wers = {k: v.get("mean_wer") for k, v in langs.items()
            if isinstance(v, dict) and v.get("mean_wer") is not None}
    if len(wers) >= 2:
        best, worst = min(wers, key=wers.get), max(wers, key=wers.get)
        if wers[worst] - wers[best] > 0.10:
            add("Language coverage", "High",
                "Accuracy is uneven across the evaluated languages.",
                f"{config.lang_name(worst)} {wers[worst]:.1%} against "
                f"{config.lang_name(best)} {wers[best]:.1%} — a "
                f"{wers[worst] - wers[best]:.1%} gap.",
                "Consistent with the card's own note that fine-tuning volume varies "
                "by language. Additional transcribed data for the weaker language is "
                "the direct lever; until then, publish per-language accuracy so "
                "adopters can set expectations per market.")

    # Content weaknesses, straight from the error taxonomy.
    for cat in (errs.get("ranked_categories") or [])[:3]:
        info = (errs.get("per_category") or {}).get(cat) or {}
        if (info.get("failure_rate") or 0) < 0.3:
            continue
        topic = cat.replace("_", " ")
        add("Recognition", "Medium",
            f"Elevated error rate on {topic}.",
            f"{info['failures']} of {info['count']} utterances failed "
            f"({info['failure_rate']:.0%}), mean WER {info.get('mean_wer')}"
            + (f", {info['delta_vs_baseline']:+.2f} against the unstressed baseline"
               if info.get("delta_vs_baseline") is not None else "") + ".",
            # Name the category. Three categories previously shared one recommendation
            # word for word, which printed as the same sentence repeated three times in
            # the per-model priority list and told the reader nothing.
            f"Targeted fine-tuning data for {topic}"
            + (", or a post-processing pass — the output format is predictable for the "
               "structured cases (numerals, currency, dates)."
               if cat in _STRUCTURED_CATEGORIES else
               ". A post-processing pass cannot help here, since the correct output is "
               "not predictable from the input."))

    # Measurement gaps worth telling ARTPARK about, marked N/A because they are ours.
    if score.get("excluded_dimensions"):
        add("Evaluation coverage", "N/A",
            "Some readiness dimensions could not be measured in this run.",
            "Excluded: " + ", ".join(
                dims[k]["label"] for k in score["excluded_dimensions"]) + ".",
            "Reported for transparency about the score's basis; not a model defect.")

    found.sort(key=lambda d: SEVERITY_ORDER.get(d["severity"], 9))
    for i, row in enumerate(found, start=1):
        row["id"] = f"F-{i:02d}"
    return found


# ── per-category verdicts, reused by the report tables ───────────────────────
def category_verdict(rate: float | None) -> str:
    """Pass / Partial / Fail from a success rate."""
    if rate is None:
        return "n/a"
    if rate >= config.CATEGORY_PASS:
        return "Pass"
    if rate >= config.CATEGORY_PARTIAL:
        return "Partial"
    return "Fail"

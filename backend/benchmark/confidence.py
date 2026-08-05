"""
Confidence analysis (report §7) and the calibration dimension of the readiness score.

A confidence score is only useful in production if it *separates correct output
from incorrect output*. That is a stronger claim than "the model emits a number",
and it is the claim this module tests. Three things get measured:

  1. **Separation** — do correct transcripts carry higher confidence than wrong
     ones? Reported as the gap between mean confidence on each side, plus the
     point-biserial correlation between confidence and correctness. If the gap is
     ~0 the score is decorative and the report must say so.
  2. **Calibration** — when the model says 0.9, is it right about 90% of the time?
     Measured as expected calibration error (ECE) over equal-width bins, which is
     what a reliability diagram plots.
  3. **The two operationally dangerous tails** — high-confidence failures (the
     model is confidently wrong, so a downstream system will trust bad output) and
     low-confidence correct predictions (needless human review, wasted cost).

Pure functions over result rows. No I/O, no API calls, no torch — all of it
testable offline.

Design note: "correct" is thresholded on WER rather than exact match
(``config.CALIBRATION_CORRECT_WER``). Exact match is too brittle for spontaneous
speech, where a transcript can be entirely usable while differing in one word.
"""

import math
import statistics

from . import config


def _confidences(rows: list[dict], model_key: str) -> list[tuple[float, float]]:
    """(confidence, wer) pairs for rows where BOTH are present."""
    out = []
    for r in rows:
        if "error" in r:
            continue
        entry = (r.get("models") or {}).get(model_key) or {}
        conf, wer = entry.get("confidence"), entry.get("wer")
        if conf is None or wer is None:
            continue
        out.append((float(conf), float(wer)))
    return out


def is_correct(wer: float) -> bool:
    """Whether a transcript counts as correct for calibration purposes."""
    return wer <= config.CALIBRATION_CORRECT_WER


def availability(rows: list[dict], model_key: str) -> dict:
    """Whether confidence is usable at all, before analysing it.

    This exists because a previous ARTPARK integration in this repo returned a
    constant 0.0 for every utterance. A histogram of a constant is not a finding,
    it is a bug being rendered as one — so callers check ``usable`` first and the
    report states plainly when confidence is unavailable rather than plotting it.
    """
    pairs = _confidences(rows, model_key)
    total = len([r for r in rows if "error" not in r])
    values = [c for c, _ in pairs]
    distinct = len(set(round(v, 6) for v in values))

    if not values:
        reason = "the model returned no confidence scores"
    elif distinct == 1:
        reason = (f"every utterance returned the same confidence "
                  f"({values[0]:.3f}) — the score carries no information")
    elif distinct < 3:
        reason = f"only {distinct} distinct confidence values across {len(values)} utterances"
    else:
        reason = ""

    return {
        "usable": not reason,
        "reason": reason,
        "reported": len(values),
        "of_total": total,
        "distinct_values": distinct,
    }


def distribution(rows: list[dict], model_key: str, bins: int | None = None) -> dict:
    """Confidence histogram, split by whether the transcript was correct.

    The split is the point: two overlapping humps mean the score does not
    discriminate, and that is visible in the figure as well as in the numbers.
    """
    bins = bins or config.CONFIDENCE_BINS
    pairs = _confidences(rows, model_key)
    edges = [i / bins for i in range(bins + 1)]
    correct = [0] * bins
    wrong = [0] * bins

    for conf, wer in pairs:
        idx = min(bins - 1, max(0, int(conf * bins)))
        (correct if is_correct(wer) else wrong)[idx] += 1

    return {
        "bins": bins,
        "edges": [round(e, 3) for e in edges],
        "correct": correct,
        "incorrect": wrong,
        "n": len(pairs),
    }


def separation(rows: list[dict], model_key: str) -> dict:
    """Does confidence actually separate correct from incorrect output?

    Reports both sides' mean confidence, the gap, and the point-biserial
    correlation between confidence and correctness. A gap at or below zero means
    the score is worse than useless — it would actively mislead a routing rule.
    """
    pairs = _confidences(rows, model_key)
    if not pairs:
        return {"available": False}

    ok = [c for c, w in pairs if is_correct(w)]
    bad = [c for c, w in pairs if not is_correct(w)]

    mean_ok = round(statistics.fmean(ok), 4) if ok else None
    mean_bad = round(statistics.fmean(bad), 4) if bad else None
    gap = round(mean_ok - mean_bad, 4) if (mean_ok is not None and mean_bad is not None) else None

    # Point-biserial correlation = Pearson between confidence and a 0/1 label.
    corr = None
    if len(pairs) >= 3 and ok and bad:
        confs = [c for c, _ in pairs]
        labels = [1.0 if is_correct(w) else 0.0 for _, w in pairs]
        mc, ml = statistics.fmean(confs), statistics.fmean(labels)
        num = sum((c - mc) * (l - ml) for c, l in zip(confs, labels))
        den = math.sqrt(sum((c - mc) ** 2 for c in confs)
                        * sum((l - ml) ** 2 for l in labels))
        if den:
            corr = round(num / den, 4)

    # Three bands, not two. A gap of a few hundredths is technically positive but far
    # too small to route work on: with confidences clustered around 0.85, a 0.09 gap
    # means no threshold separates correct from incorrect cleanly. Calling that
    # "discriminates" would license a recommendation the data does not support.
    if gap is None:
        strength = "unknown"
    elif gap >= config.CONFIDENCE_STRONG_GAP:
        strength = "strong"
    elif gap >= config.CONFIDENCE_WEAK_GAP:
        strength = "weak"
    else:
        strength = "none"

    return {
        "available": True,
        "n_correct": len(ok),
        "n_incorrect": len(bad),
        "mean_confidence_correct": mean_ok,
        "mean_confidence_incorrect": mean_bad,
        "gap": gap,
        "correlation": corr,
        "strength": strength,
        "discriminates": strength == "strong",
        "usable_for_routing": strength == "strong",
    }


def calibration(rows: list[dict], model_key: str, bins: int | None = None) -> dict:
    """Expected calibration error and the reliability curve behind it.

    ECE is the weighted mean absolute gap between a bin's mean confidence and its
    actual accuracy. 0 is perfect; a model that says 0.9 and is right 60% of the
    time contributes 0.3 for that bin. ``overconfident`` is the signed version and
    is the more actionable number for a model developer: positive means the model
    systematically claims more certainty than it earns.
    """
    bins = bins or config.CONFIDENCE_BINS
    pairs = _confidences(rows, model_key)
    if not pairs:
        return {"available": False}

    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for conf, wer in pairs:
        idx = min(bins - 1, max(0, int(conf * bins)))
        buckets[idx].append((conf, wer))

    curve = []
    ece = 0.0
    signed = 0.0
    total = len(pairs)
    for i, bucket in enumerate(buckets):
        if not bucket:
            curve.append({"bin": i, "lo": round(i / bins, 3),
                          "hi": round((i + 1) / bins, 3), "count": 0,
                          "mean_confidence": None, "accuracy": None})
            continue
        mean_conf = statistics.fmean(c for c, _ in bucket)
        acc = sum(1 for _, w in bucket if is_correct(w)) / len(bucket)
        weight = len(bucket) / total
        ece += weight * abs(mean_conf - acc)
        signed += weight * (mean_conf - acc)
        curve.append({
            "bin": i, "lo": round(i / bins, 3), "hi": round((i + 1) / bins, 3),
            "count": len(bucket), "mean_confidence": round(mean_conf, 4),
            "accuracy": round(acc, 4),
        })

    ece = round(ece, 4)
    return {
        "available": True,
        "ece": ece,
        "signed_error": round(signed, 4),
        "overconfident": signed > 0,
        "curve": curve,
        "n": total,
        # Bands for the report's plain-language verdict.
        "verdict": ("well calibrated" if ece < 0.05 else
                    "acceptably calibrated" if ece < 0.15 else
                    "poorly calibrated"),
    }


def confidence_vs_error(rows: list[dict], model_key: str, bins: int | None = None) -> dict:
    """Mean WER and CER per confidence bin — the figure that shows whether
    confidence predicts error magnitude, not merely correctness."""
    bins = bins or config.CONFIDENCE_BINS
    buckets: list[list[tuple[float, float]]] = [[] for _ in range(bins)]
    for r in rows:
        if "error" in r:
            continue
        e = (r.get("models") or {}).get(model_key) or {}
        conf, wer, cer = e.get("confidence"), e.get("wer"), e.get("cer")
        if conf is None or wer is None:
            continue
        idx = min(bins - 1, max(0, int(float(conf) * bins)))
        buckets[idx].append((float(wer), float(cer) if cer is not None else float("nan")))

    out = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            out.append({"bin": i, "lo": round(i / bins, 3), "count": 0,
                        "wer": None, "cer": None})
            continue
        cers = [c for _, c in bucket if not math.isnan(c)]
        out.append({
            "bin": i, "lo": round(i / bins, 3), "count": len(bucket),
            "wer": round(statistics.fmean(w for w, _ in bucket), 4),
            "cer": round(statistics.fmean(cers), 4) if cers else None,
        })
    return {"bins": bins, "curve": out}


def _example(row: dict, model_key: str) -> dict:
    e = (row.get("models") or {}).get(model_key) or {}
    return {
        "id": row.get("id"),
        "language": row.get("language"),
        "track": row.get("track"),
        "condition": row.get("condition"),
        "reference": row.get("reference", ""),
        "hypothesis": e.get("text", ""),
        "confidence": e.get("confidence"),
        "wer": e.get("wer"),
    }


def tails(rows: list[dict], model_key: str, limit: int = 12) -> dict:
    """The two operationally important tails.

    ``high_confidence_failures`` is the dangerous one: a downstream system with no
    human in the loop will act on these. ``low_confidence_correct`` is the
    expensive one: output that was fine but would be routed for review anyway.
    Both are returned with worked examples because the report has to show them,
    not just count them.
    """
    hi_fail, lo_ok = [], []
    for r in rows:
        if "error" in r:
            continue
        e = (r.get("models") or {}).get(model_key) or {}
        conf, wer = e.get("confidence"), e.get("wer")
        if conf is None or wer is None:
            continue
        conf, wer = float(conf), float(wer)
        if conf >= config.HIGH_CONFIDENCE and not is_correct(wer):
            hi_fail.append(_example(r, model_key))
        elif conf <= config.LOW_CONFIDENCE and is_correct(wer):
            lo_ok.append(_example(r, model_key))

    scored = len(_confidences(rows, model_key))
    hi_fail.sort(key=lambda x: (-(x["confidence"] or 0), -(x["wer"] or 0)))
    lo_ok.sort(key=lambda x: (x["confidence"] or 0))

    return {
        "high_confidence_threshold": config.HIGH_CONFIDENCE,
        "low_confidence_threshold": config.LOW_CONFIDENCE,
        "high_confidence_failures": hi_fail[:limit],
        "low_confidence_correct": lo_ok[:limit],
        "high_confidence_failure_count": len(hi_fail),
        "low_confidence_correct_count": len(lo_ok),
        "high_confidence_failure_rate": round(len(hi_fail) / scored, 4) if scored else None,
        "low_confidence_correct_rate": round(len(lo_ok) / scored, 4) if scored else None,
    }


def analyse(rows: list[dict], model_key: str) -> dict:
    """The whole §7 payload for one model. Short-circuits when confidence is
    unusable so nothing downstream plots a constant."""
    avail = availability(rows, model_key)
    out = {"availability": avail}
    if not avail["usable"]:
        return out
    out.update({
        "distribution": distribution(rows, model_key),
        "separation": separation(rows, model_key),
        "calibration": calibration(rows, model_key),
        "vs_error": confidence_vs_error(rows, model_key),
        "tails": tails(rows, model_key),
    })
    return out

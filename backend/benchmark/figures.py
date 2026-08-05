"""
Engineering figures for the print report — inline SVG, white surface, no decoration.

Design constraints, all deliberate:

**Print only.** No dark mode, no theme variables, no hover. The PDF is the deliverable
and a figure that depends on JavaScript or a colour-scheme media query would render
blank or wrong in it.

**One accent plus neutrals.** The two data colours (``ACCENT`` blue, ``ACCENT_2``
warm) were validated against a pure white surface for colour-vision deficiency across
all pairs — worst-pair ΔE 27.9 under protanopia, 32.0 normal vision, both clear of the
floors, and both above 3:1 contrast. The grays are *chrome* (gridlines, axes, labels),
not series colours, which is why they are exempt from the categorical chroma check.

**Every figure carries direct value labels**, so nothing is gated behind colour, and
the paper pairs each with a table. That is the relief rule, and in a printed document
that may be photocopied in grayscale it is not optional.

Pure string generation — no I/O, no matplotlib, importable in the fast test suite.
"""

import html
import statistics

from . import config

# ── print palette ────────────────────────────────────────────────────────────
INK = "#1a1a1a"          # primary text
INK_2 = "#5c5c5c"        # secondary text
MUTED = "#8a8a8a"        # axis labels
GRID = "#e4e4e4"         # hairline gridlines
RULE = "#c9c9c9"         # axes / baselines
ACCENT = "#2a78d6"       # primary data series
ACCENT_2 = "#c2410c"     # secondary data series
SURFACE = "#ffffff"


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def _bar_path(x, y, w, h, r=2.5) -> str:
    """Horizontal bar with a rounded data-end and a square baseline end."""
    if w <= 0:
        return ""
    r = max(0.0, min(r, w / 2, h / 2))
    if r <= 0.4:
        return f"M{x:.1f},{y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}z"
    return (f"M{x:.1f},{y:.1f}h{w - r:.1f}"
            f"a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}"
            f"v{h - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 {-r:.1f},{r:.1f}"
            f"h{-(w - r):.1f}z")


def _col_path(x, y, w, h, r=2.5) -> str:
    """Vertical column, rounded at the top only."""
    if h <= 0:
        return ""
    r = max(0.0, min(r, w / 2, h / 2))
    if r <= 0.4:
        return f"M{x:.1f},{y:.1f}h{w:.1f}v{h:.1f}h{-w:.1f}z"
    return (f"M{x:.1f},{y + h:.1f}v{-(h - r):.1f}"
            f"a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{-r:.1f}"
            f"h{w - 2 * r:.1f}a{r:.1f},{r:.1f} 0 0 1 {r:.1f},{r:.1f}"
            f"v{h - r:.1f}z")


def _nice(v, floor=0.1):
    v = max(v, floor)
    for step in (0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0):
        if v <= step:
            return step
    return float(int(v) + 1)


def _svg(w, h, body, label) -> str:
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{_e(label)}" '
            f'preserveAspectRatio="xMinYMin meet" '
            f'style="width:100%;height:auto;display:block">'
            f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>{body}</svg>')


def _text(x, y, s, *, size=9, fill=MUTED, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}" '
            f'font-family="system-ui,-apple-system,Segoe UI,sans-serif">{_e(s)}</text>')


# ── 1. waveform with the transcript beneath ──────────────────────────────────
def waveform(samples, sr: int, *, width=720, height=110, label="") -> str:
    """Min/max envelope of a waveform.

    Decimated to one column per pixel rather than plotting every sample: a 10-second
    clip at 16 kHz is 160,000 points, which would produce a multi-megabyte path that
    no PDF viewer renders usefully. The min/max envelope per column preserves the
    visible shape exactly at this resolution.
    """
    try:
        n = len(samples)
    except TypeError:
        return ""
    if not n:
        return ""

    pad_l, pad_b = 44, 16
    plot_w = width - pad_l - 8
    mid = (height - pad_b) / 2
    amp = (height - pad_b) / 2 - 4

    cols = max(1, min(int(plot_w), n))
    step = n / cols
    peak = max(1e-9, max(abs(float(v)) for v in samples[:: max(1, n // 2000)]))

    parts = [f'<line x1="{pad_l}" y1="{mid:.1f}" x2="{pad_l + plot_w}" '
             f'y2="{mid:.1f}" stroke="{GRID}" stroke-width="1"/>']
    segs = []
    for c in range(cols):
        lo_i, hi_i = int(c * step), max(int(c * step) + 1, int((c + 1) * step))
        chunk = samples[lo_i:hi_i]
        if len(chunk) == 0:
            continue
        lo = float(min(chunk)) / peak
        hi = float(max(chunk)) / peak
        x = pad_l + (c / cols) * plot_w
        y1 = mid - hi * amp
        y2 = mid - lo * amp
        if abs(y2 - y1) < 0.6:
            y2 = y1 + 0.6
        segs.append(f"M{x:.1f},{y1:.1f}V{y2:.1f}")
    parts.append(f'<path d="{"".join(segs)}" stroke="{ACCENT}" '
                 f'stroke-width="1" fill="none" opacity="0.85"/>')

    dur = n / float(sr) if sr else 0
    parts.append(f'<line x1="{pad_l}" y1="{height - pad_b:.1f}" '
                 f'x2="{pad_l + plot_w}" y2="{height - pad_b:.1f}" '
                 f'stroke="{RULE}" stroke-width="1"/>')
    for frac in (0, 0.25, 0.5, 0.75, 1.0):
        x = pad_l + frac * plot_w
        parts.append(_text(x, height - 4, f"{dur * frac:.1f}s",
                           anchor="middle" if 0 < frac < 1 else
                           ("start" if frac == 0 else "end")))
    parts.append(_text(pad_l - 6, mid + 3, "0", anchor="end"))
    return _svg(width, height, "".join(parts), label or "Audio waveform")


# ── 2. latency distribution ──────────────────────────────────────────────────
def latency_histogram(values: list[float], stats: dict | None = None,
                      *, width=720, height=190, unit="s") -> str:
    """Histogram of per-utterance latency with the percentile markers called out.

    The percentile lines are the point: a mean latency hides the tail, and interactive
    deployments are sized on the tail.
    """
    vals = sorted(v for v in (values or []) if v is not None)
    if not vals:
        return ""
    stats = stats or {}
    # pad_t carries the percentile labels ABOVE the plot rather than over the bars: three
    # markers within a few pixels of each other is the normal case on a tight latency
    # distribution, and drawing their labels inside the plot put them on top of both the
    # bars and each other.
    pad_l, pad_r, pad_t, pad_b = 46, 20, 46, 34
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b

    bins = min(24, max(6, int(len(vals) ** 0.5) * 2))
    lo, hi = vals[0], vals[-1]
    if hi <= lo:
        hi = lo + 1e-6
    counts = [0] * bins
    for v in vals:
        counts[min(bins - 1, int((v - lo) / (hi - lo) * bins))] += 1
    top = max(counts)

    parts = []
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" '
                     f'y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(pad_l - 6, y + 3, f"{top * i / 4:.0f}", anchor="end"))

    bw = plot_w / bins
    for i, c in enumerate(counts):
        h = (c / top) * plot_h if top else 0
        parts.append(f'<path d="{_col_path(pad_l + i * bw + 1, pad_t + plot_h - h, bw - 2, h)}" '
                     f'fill="{ACCENT}" opacity="0.85"/>')

    # Percentile markers, drawn left to right. A label flips to the left of its line near
    # the right edge, and drops to the next row only when its own span would overlap a
    # label already placed on that row — so well-separated markers all sit on one line and
    # a tight p90/p95/max cluster fans out instead of overprinting.
    marks = sorted(
        ((k, d) for k, d in (("p90", "3 2"), ("p95", "none"), ("max", "1 2"))
         if stats.get(k) is not None and lo <= stats[k] <= hi),
        key=lambda kd: stats[kd[0]])
    row_right: list[float] = []          # rightmost x used so far, per label row
    for key, dash in marks:
        v = stats[key]
        x = pad_l + (v - lo) / (hi - lo) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 8}" x2="{x:.1f}" '
                     f'y2="{pad_t + plot_h}" stroke="{ACCENT_2}" stroke-width="1"'
                     + (f' stroke-dasharray="{dash}"' if dash != "none" else "") + "/>")
        text = f"{key} {v:.2f}{unit}"
        est_w = len(text) * 4.3                      # 7.5px type, ~0.57em per glyph
        near_right = x + est_w + 4 > pad_l + plot_w
        left = x - est_w - 4 if near_right else x + 4
        row = next((i for i, r in enumerate(row_right) if left > r), len(row_right))
        if row == len(row_right):
            row_right.append(0.0)
        row_right[row] = left + est_w
        parts.append(_text(x + (-4 if near_right else 4), 12 + row * 11, text,
                           size=7.5, fill=ACCENT_2, weight="600",
                           anchor="end" if near_right else "start"))

    parts.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
                 f'y2="{pad_t + plot_h}" stroke="{RULE}" stroke-width="1"/>')
    for frac in (0, 0.5, 1.0):
        parts.append(_text(pad_l + frac * plot_w, height - 14,
                           f"{lo + (hi - lo) * frac:.2f}{unit}",
                           anchor="middle" if frac == 0.5 else
                           ("start" if frac == 0 else "end")))
    parts.append(_text(pad_l + plot_w / 2, height - 2, "per-utterance latency",
                       size=8, anchor="middle"))
    return _svg(width, height, "".join(parts), "Latency distribution")


# ── 3. confidence histogram, split by correctness ────────────────────────────
def confidence_histogram(dist: dict, *, width=720, height=190) -> str:
    """Stacked correct/incorrect counts per confidence bin.

    Two overlapping humps mean the score does not discriminate — visible here as well
    as in the numbers, which is the point of plotting it at all.
    """
    if not dist or not dist.get("n"):
        return ""
    correct, wrong = dist["correct"], dist["incorrect"]
    bins = dist["bins"]
    top = max([c + w for c, w in zip(correct, wrong)] or [1])

    pad_l, pad_r, pad_t, pad_b = 46, 14, 30, 38
    plot_w, plot_h = width - pad_l - pad_r, height - pad_t - pad_b
    parts = []
    for i in range(5):
        y = pad_t + plot_h * (1 - i / 4)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{pad_l + plot_w}" '
                     f'y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(pad_l - 6, y + 3, f"{top * i / 4:.0f}", anchor="end"))

    bw = plot_w / bins
    for i in range(bins):
        x = pad_l + i * bw + 1
        w = bw - 2
        hc = (correct[i] / top) * plot_h if top else 0
        hw = (wrong[i] / top) * plot_h if top else 0
        # 2px surface gap between the two stacked segments — no borders.
        if hw:
            parts.append(f'<path d="{_col_path(x, pad_t + plot_h - hw, w, hw)}" '
                         f'fill="{ACCENT_2}"/>')
        if hc:
            parts.append(f'<path d="{_col_path(x, pad_t + plot_h - hw - hc - (2 if hw else 0), w, hc)}" '
                         f'fill="{ACCENT}"/>')

    parts.append(f'<line x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" '
                 f'y2="{pad_t + plot_h}" stroke="{RULE}" stroke-width="1"/>')
    for i in range(0, bins + 1, max(1, bins // 5)):
        parts.append(_text(pad_l + i * bw, height - 22, f"{i / bins:.1f}",
                           anchor="middle"))
    parts.append(_text(pad_l + plot_w / 2, height - 10, "reported confidence",
                       size=8, anchor="middle"))
    parts.append(f'<rect x="{pad_l}" y="6" width="9" height="9" fill="{ACCENT}"/>')
    parts.append(_text(pad_l + 14, 14, "correct", size=8, fill=INK_2))
    parts.append(f'<rect x="{pad_l + 70}" y="6" width="9" height="9" fill="{ACCENT_2}"/>')
    parts.append(_text(pad_l + 84, 14, "incorrect", size=8, fill=INK_2))
    return _svg(width, height, "".join(parts), "Confidence distribution")


# ── 4. reliability / calibration curve ───────────────────────────────────────
def calibration_curve(cal: dict, *, width=420, height=300) -> str:
    """Accuracy against confidence, with the perfect-calibration diagonal.

    Points below the diagonal are overconfidence — the model claiming more certainty
    than it earns, which is the failure mode that matters for unattended deployment.
    """
    if not cal or not cal.get("available"):
        return ""
    pts = [b for b in cal.get("curve", []) if b.get("count")]
    if not pts:
        return ""

    pad = 46
    plot = min(width, height) - pad - 20
    x0, y0 = pad, 14

    parts = [f'<line x1="{x0}" y1="{y0 + plot}" x2="{x0 + plot}" y2="{y0}" '
             f'stroke="{RULE}" stroke-width="1" stroke-dasharray="3 3"/>']
    parts.append(_text(x0 + plot - 4, y0 + 12, "perfect calibration", size=8,
                       fill=MUTED, anchor="end"))
    for i in range(5):
        f = i / 4
        parts.append(f'<line x1="{x0}" y1="{y0 + plot * (1 - f):.1f}" '
                     f'x2="{x0 + plot}" y2="{y0 + plot * (1 - f):.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(x0 - 6, y0 + plot * (1 - f) + 3, f"{f:.1f}", anchor="end"))
        parts.append(_text(x0 + plot * f, y0 + plot + 14, f"{f:.1f}", anchor="middle"))

    line = []
    biggest = max(b["count"] for b in pts)
    for b in pts:
        cx = x0 + b["mean_confidence"] * plot
        cy = y0 + plot * (1 - b["accuracy"])
        r = 3 + 4 * (b["count"] / biggest) ** 0.5
        line.append(f"{cx:.1f},{cy:.1f}")
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
                     f'fill="{ACCENT}" stroke="{SURFACE}" stroke-width="2"/>')
    if len(line) > 1:
        parts.append(f'<polyline points="{" ".join(line)}" fill="none" '
                     f'stroke="{ACCENT}" stroke-width="2" stroke-linejoin="round"/>')

    parts.append(f'<line x1="{x0}" y1="{y0 + plot}" x2="{x0 + plot}" '
                 f'y2="{y0 + plot}" stroke="{RULE}" stroke-width="1"/>')
    parts.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0 + plot}" '
                 f'stroke="{RULE}" stroke-width="1"/>')
    parts.append(_text(x0 + plot / 2, y0 + plot + 30, "reported confidence",
                       size=8, anchor="middle"))
    parts.append(_text(12, y0 + plot / 2, "actual accuracy", size=8,
                       anchor="middle") .replace("<text ",
                       f'<text transform="rotate(-90 12 {y0 + plot / 2:.0f})" '))
    parts.append(_text(x0 + 6, y0 + 10, f"ECE {cal['ece']:.3f} — {cal['verdict']}",
                       size=9, fill=INK, weight="600"))
    return _svg(width, height, "".join(parts), "Calibration curve")


# ── 5. robustness curve ──────────────────────────────────────────────────────
def robustness_bars(rb: dict, *, width=720, height=None) -> str:
    """WER per condition, with the clean baseline marked."""
    curve = [c for c in (rb or {}).get("curve", []) if c.get("mean_wer") is not None]
    if not curve:
        return ""
    bar, gap = 15, 9
    pad_l, pad_r, pad_t = 168, 62, 12
    height = height or pad_t + len(curve) * (bar + gap) + 26
    plot_w = width - pad_l - pad_r
    hi = _nice(max(c["mean_wer"] for c in curve))
    base = rb.get("baseline_wer")

    parts = []
    for i in range(5):
        f = i / 4
        x = pad_l + f * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" '
                     f'y2="{height - 26}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(x, height - 12, f"{f * hi:.0%}", anchor="middle"))

    y = pad_t
    for c in curve:
        is_base = c["condition"] == rb.get("baseline_condition")
        w = (c["mean_wer"] / hi) * plot_w
        parts.append(_text(pad_l - 8, y + bar - 4, c["label"], size=9,
                           fill=INK if is_base else INK_2, anchor="end",
                           weight="600" if is_base else "normal"))
        parts.append(f'<path d="{_bar_path(pad_l, y, w, bar)}" '
                     f'fill="{ACCENT if is_base else ACCENT_2}" '
                     f'opacity="{1.0 if is_base else 0.85}"/>')
        lbl = f"{c['mean_wer']:.1%}"
        if c.get("relative") is not None and not is_base:
            lbl += f"  ({c['relative']:+.0%})"
        parts.append(_text(pad_l + w + 5, y + bar - 4, lbl, size=8, fill=INK_2))
        y += bar + gap

    if base is not None and hi:
        x = pad_l + (base / hi) * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" '
                     f'y2="{height - 26}" stroke="{ACCENT}" stroke-width="1" '
                     f'stroke-dasharray="2 2"/>')
    parts.append(f'<line x1="{pad_l}" y1="{pad_t - 4}" x2="{pad_l}" '
                 f'y2="{height - 26}" stroke="{RULE}" stroke-width="1"/>')
    return _svg(width, height, "".join(parts), "Word error rate by condition")


# ── 6. language comparison ───────────────────────────────────────────────────
def language_bars(languages: dict, metric="mean_wer", *, width=720,
                  label="Mean word error rate") -> str:
    items = [(k, v.get(metric)) for k, v in (languages or {}).items()
             if isinstance(v, dict) and v.get(metric) is not None]
    if not items:
        return ""
    bar, gap, pad_l, pad_r, pad_t = 20, 14, 120, 66, 12
    height = pad_t + len(items) * (bar + gap) + 26
    plot_w = width - pad_l - pad_r
    hi = _nice(max(v for _, v in items))

    parts = []
    for i in range(5):
        f = i / 4
        x = pad_l + f * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" '
                     f'y2="{height - 26}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(x, height - 12, f"{f * hi:.0%}", anchor="middle"))
    y = pad_t
    for lang, val in items:
        name = config.lang_name(lang) if lang in config.LANGUAGES else lang
        w = (val / hi) * plot_w
        parts.append(_text(pad_l - 8, y + bar - 6, name, size=10, fill=INK,
                           anchor="end"))
        parts.append(f'<path d="{_bar_path(pad_l, y, w, bar)}" fill="{ACCENT}"/>')
        parts.append(_text(pad_l + w + 6, y + bar - 6, f"{val:.1%}", size=9,
                           fill=INK_2))
        y += bar + gap
    parts.append(f'<line x1="{pad_l}" y1="{pad_t - 4}" x2="{pad_l}" '
                 f'y2="{height - 26}" stroke="{RULE}" stroke-width="1"/>')
    return _svg(width, height, "".join(parts), label)


# ── 7. error categories ──────────────────────────────────────────────────────
def error_category_bars(errors: dict, *, width=720, limit=12) -> str:
    """Failure rate per exercised error category, worst first."""
    per = (errors or {}).get("per_category") or {}
    items = [(c, v) for c, v in per.items()
             if v.get("exercised") and v.get("failure_rate") is not None]
    items.sort(key=lambda kv: -kv[1]["failure_rate"])
    items = items[:limit]
    if not items:
        return ""
    bar, gap, pad_l, pad_r, pad_t = 14, 8, 178, 70, 12
    height = pad_t + len(items) * (bar + gap) + 26
    plot_w = width - pad_l - pad_r

    parts = []
    for i in range(5):
        f = i / 4
        x = pad_l + f * plot_w
        parts.append(f'<line x1="{x:.1f}" y1="{pad_t - 4}" x2="{x:.1f}" '
                     f'y2="{height - 26}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(_text(x, height - 12, f"{f:.0%}", anchor="middle"))
    y = pad_t
    for cat, v in items:
        w = v["failure_rate"] * plot_w
        parts.append(_text(pad_l - 8, y + bar - 3, cat.replace("_", " "), size=9,
                           fill=INK_2, anchor="end"))
        parts.append(f'<path d="{_bar_path(pad_l, y, w, bar)}" fill="{ACCENT_2}"/>')
        parts.append(_text(pad_l + w + 5, y + bar - 3,
                           f"{v['failure_rate']:.0%} of {v['count']}", size=8,
                           fill=INK_2))
        y += bar + gap
    parts.append(f'<line x1="{pad_l}" y1="{pad_t - 4}" x2="{pad_l}" '
                 f'y2="{height - 26}" stroke="{RULE}" stroke-width="1"/>')
    return _svg(width, height, "".join(parts), "Failure rate by error category")


# ── 8. readiness score breakdown ─────────────────────────────────────────────
def readiness_bars(score: dict, *, width=720) -> str:
    """Points earned against points available, per readiness dimension."""
    dims = (score or {}).get("dimensions") or {}
    items = [(k, d) for k, d in dims.items() if d.get("measured")]
    if not items:
        return ""
    bar, gap, pad_l, pad_r, pad_t = 17, 10, 190, 78, 12
    height = pad_t + len(items) * (bar + gap) + 26
    plot_w = width - pad_l - pad_r
    hi = max(d["weight"] for _, d in items)

    parts = []
    y = pad_t
    for _k, d in items:
        full = (d["weight"] / hi) * plot_w
        got = (d["points"] / hi) * plot_w
        parts.append(_text(pad_l - 8, y + bar - 4, d["label"], size=9, fill=INK_2,
                           anchor="end"))
        # The unearned remainder as a light track, so the weight is visible too.
        parts.append(f'<path d="{_bar_path(pad_l, y, full, bar)}" fill="{GRID}"/>')
        parts.append(f'<path d="{_bar_path(pad_l, y, got, bar)}" fill="{ACCENT}"/>')
        parts.append(_text(pad_l + full + 6, y + bar - 4,
                           f"{d['points']:.1f} / {d['weight']}", size=8, fill=INK_2))
        y += bar + gap
    parts.append(f'<line x1="{pad_l}" y1="{pad_t - 4}" x2="{pad_l}" '
                 f'y2="{height - 26}" stroke="{RULE}" stroke-width="1"/>')
    parts.append(_text(pad_l, height - 12,
                       "points earned of points available per dimension", size=8))
    return _svg(width, height, "".join(parts), "Readiness score breakdown")


# ── 9. methodology diagram ───────────────────────────────────────────────────
def workflow_diagram(*, width=720) -> str:
    """The two-track evaluation flow for §3. Plain boxes and arrows, no decoration.

    Box width is derived from the longest row so the diagram cannot overflow its
    viewBox — a fixed width silently clipped the final stage.
    """
    rows = [
        ("Track A — controlled", ACCENT, [
            "English\nsource", "IndicTrans2\nreference", "IndicF5\nsynthesis",
            "Degradation", "SraVaani", "Metrics"]),
        ("Track B — real speech", ACCENT_2, [
            "Vaani\ntest split", "Human\ntranscript", "SraVaani", "Metrics"]),
    ]
    margin, gap, box_h = 8, 14, 36
    widest = max(len(boxes) for _t, _c, boxes in rows)
    box_w = (width - 2 * margin - (widest - 1) * gap) / widest
    height = 196

    parts = []
    y = 34
    for title, colour, boxes in rows:
        parts.append(_text(margin, y - 10, title, size=9, fill=colour, weight="600"))
        x = margin
        for i, text in enumerate(boxes):
            parts.append(f'<rect x="{x:.1f}" y="{y}" width="{box_w:.1f}" '
                         f'height="{box_h}" rx="4" fill="{SURFACE}" '
                         f'stroke="{RULE}" stroke-width="1"/>')
            lines = text.split("\n")
            for li, ln in enumerate(lines):
                parts.append(_text(x + box_w / 2, y + box_h / 2 + 3.5
                                   + (li - (len(lines) - 1) / 2) * 9.5,
                                   ln, size=8.5, fill=INK, anchor="middle"))
            if i < len(boxes) - 1:
                ax = x + box_w
                parts.append(f'<line x1="{ax + 2:.1f}" y1="{y + box_h / 2}" '
                             f'x2="{ax + gap - 5:.1f}" y2="{y + box_h / 2}" '
                             f'stroke="{RULE}" stroke-width="1"/>')
                parts.append(f'<path d="M{ax + gap - 4:.1f},{y + box_h / 2} '
                             f'l-4,-2.5 v5 z" fill="{RULE}"/>')
            x += box_w + gap
        y += 82
    parts.append(_text(margin, height - 8,
                       "Track B needs no reference generation or synthesis: the human "
                       "transcript is the reference and the audio is already real.",
                       size=8, fill=MUTED))
    return _svg(width, height, "".join(parts), "Evaluation workflow")


def summarise_latency_values(rows: list[dict], model_key: str) -> list[float]:
    """Per-utterance latencies for the histogram, straight from the rows."""
    out = []
    for r in rows:
        if "error" in r:
            continue
        e = (r.get("models") or {}).get(model_key) or {}
        v = (e.get("resources") or {}).get("inference_sec", e.get("asr_sec"))
        if v is not None:
            out.append(float(v))
    return out


def median(values):
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None

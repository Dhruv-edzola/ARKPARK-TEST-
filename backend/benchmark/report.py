"""
Aggregate per-sentence results into report.json and a self-contained, interactive
HTML dashboard (inline CSS + SVG + vanilla JS, no external assets — opens offline).

The dashboard is built to make it obvious, at a glance, WHY one ASR model beats the
other — Neo (Vaani-FastConformer-Telugu) vs Sarvam (Saaras STT):
- A verdict row of KPI tiles, each showing Neo's value, Sarvam's value, and the
  signed lead between them (meaning preserved, number/entity accuracy, WER, CER).
- A "meaning vs surface" panel separating genuine meaning loss from Telugu
  measurement noise (spacing/ZWNJ, digit-vs-word), so a scary-looking WER is put
  in context.
- Category robustness: mean WER by difficulty category, Neo vs Sarvam, plus a
  compact per-category table (who wins where).
- A side-by-side error table: the perfect reference Telugu vs EACH model's
  transcript (word-level diff) and back-translated English, with the judge's
  plain-language reason for the difference.

Visual language is light-first and editorial (cream surface, deep-navy ink, one
teal accent for Neo + a warm accent for Sarvam), with a dark-mode variant. Includes
the honesty caveat about Sarvam's home-field advantage.
"""

import collections
import html
import json
import math
import re
import statistics
import unicodedata
from pathlib import Path

from . import config

CAVEAT = (
    "Sarvam has a structural home-field advantage: it produced the reference "
    "translation and the synthesized voice, then transcribes its own voice — and "
    "its STT emits the same numeral format its translator used, which flatters its "
    "WER on number sentences. Read the Neo-vs-Sarvam gap as indicative, not a verdict."
)

_ZERO_WIDTH = "‌‍"
_DIGIT_RE = re.compile(r"[0-9]")
_MARK_RE = re.compile(r"[.,!?;:\"'`()\[\]{}<>/\\|@#$%^&*_+=~—–\-।॥‘’“”…₹]")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), 4) if xs else None


def _preserve_rate(scores, thresh):
    """Fraction of judge scores at or above the meaning-preservation threshold."""
    scores = [s for s in scores if s is not None]
    if not scores:
        return None
    return round(sum(1 for s in scores if s >= thresh) / len(scores), 4)


def _strip_marks(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    for z in _ZERO_WIDTH:
        s = s.replace(z, "")
    s = _MARK_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


# Root-cause taxonomy for Neo error rows. "(real)" = genuine meaning risk;
# "noise"/"format" = the transcript is right, WER just disagrees on surface form.
CAUSES = [
    "number error (real)",
    "grammar error (real)",
    "phonetic error (real)",
    "digit→words (format)",
    "spacing/ZWNJ (noise)",
    "minor variant (noise)",
]


def classify_cause(r: dict) -> str:
    """Assign a single root cause to a scored row (only meaningful when WER > 0)."""
    if "error" in r or r["nemo"]["wer"] == 0:
        return "correct"
    fc = (r.get("judge") or {}).get("nemo_failure_category", "none")
    if fc in ("numbers", "truncation"):
        return "number error (real)"
    if fc == "grammar":
        return "grammar error (real)"
    if fc == "phonetic_confusion":
        return "phonetic error (real)"
    ref, neo = r["reference_telugu"], r["nemo"]["telugu"]
    if _DIGIT_RE.search(ref) and not _DIGIT_RE.search(neo):
        return "digit→words (format)"
    if _strip_marks(ref).replace(" ", "") == _strip_marks(neo).replace(" ", ""):
        return "spacing/ZWNJ (noise)"
    return "minor variant (noise)"


def aggregate(results: list[dict]) -> dict:
    """Compute all summary statistics from the per-sentence result records."""
    mt = config.MEANING_THRESHOLD
    ok = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]

    nemo_wer = [r["nemo"]["wer"] for r in ok]
    nemo_cer = [r["nemo"]["cer"] for r in ok]
    sarvam_wer = [r["sarvam"]["wer"] for r in ok]
    sarvam_cer = [r["sarvam"]["cer"] for r in ok]

    def _wins(rows):
        nw = sw = ties = 0
        for r in rows:
            a, b = r["nemo"]["wer"], r["sarvam"]["wer"]
            if abs(a - b) < 1e-9:
                ties += 1
            elif a < b:
                nw += 1
            else:
                sw += 1
        return nw, sw, ties

    nemo_wins, sarvam_wins, ties = _wins(ok)

    judged = [r for r in ok if r.get("judge")]
    nemo_scores = [r["judge"]["nemo_score"] for r in judged]
    sarvam_scores = [r["judge"]["sarvam_score"] for r in judged]

    # ── Meaning-preserving rate (the headline metric) ──────────────────────────
    m_nemo = _preserve_rate(nemo_scores, mt)
    m_sarvam = _preserve_rate(sarvam_scores, mt)
    meaning = {
        "threshold": mt,
        "nemo": m_nemo,
        "sarvam": m_sarvam,
        "delta": (round(m_nemo - m_sarvam, 4) if m_nemo is not None and m_sarvam is not None else None),
    }

    def _subset_accuracy(cat):
        rows = [r for r in judged if cat in r.get("categories", [])]
        return {
            "count": len(rows),
            "nemo": _preserve_rate([r["judge"]["nemo_score"] for r in rows], mt),
            "sarvam": _preserve_rate([r["judge"]["sarvam_score"] for r in rows], mt),
        }

    number_accuracy = _subset_accuracy("has_number")
    entity_accuracy = _subset_accuracy("named_entity")

    # ── Per-category robustness ────────────────────────────────────────────────
    per_category: dict[str, dict] = {}
    for cat in config.CATEGORIES:
        members = [r for r in ok if cat in r.get("categories", [])]
        if not members:
            continue
        cat_judged = [r for r in members if r.get("judge")]
        c_nw, c_sw, c_ties = _wins(members)
        per_category[cat] = {
            "count": len(members),
            "nemo_wer": _mean([r["nemo"]["wer"] for r in members]),
            "sarvam_wer": _mean([r["sarvam"]["wer"] for r in members]),
            "nemo_score": _mean([r["judge"]["nemo_score"] for r in cat_judged]),
            "sarvam_score": _mean([r["judge"]["sarvam_score"] for r in cat_judged]),
            "nemo_preserve": _preserve_rate([r["judge"]["nemo_score"] for r in cat_judged], mt),
            "sarvam_preserve": _preserve_rate([r["judge"]["sarvam_score"] for r in cat_judged], mt),
            "nemo_wins": c_nw,
            "sarvam_wins": c_sw,
            "ties": c_ties,
            # semantic error = 1 - judge/100, comparable in scale to WER
            "nemo_sem_err": (round(1 - _mean([r["judge"]["nemo_score"] for r in cat_judged]) / 100, 4)
                             if cat_judged else None),
        }

    failure_dist: dict[str, int] = {c: 0 for c in config.FAILURE_CATEGORIES}
    for r in judged:
        fc = r["judge"].get("nemo_failure_category", "none")
        failure_dist[fc] = failure_dist.get(fc, 0) + 1

    # Root-cause split across all error rows → the meaning-vs-surface reframe.
    error_rows = [r for r in ok if r["nemo"]["wer"] > 0]
    cause_dist = collections.Counter(classify_cause(r) for r in error_rows)
    real = sum(v for k, v in cause_dist.items() if "(real)" in k)
    noise = sum(v for k, v in cause_dist.items() if "noise" in k or "format" in k)

    scatter = [
        {"confidence": r["nemo"]["confidence"], "wer": r["nemo"]["wer"]}
        for r in ok if r["nemo"].get("confidence")  # non-zero only
    ]

    return {
        "total": len(results), "succeeded": len(ok), "errored": len(errors),
        "nemo": {"mean_wer": _mean(nemo_wer), "median_wer": _median(nemo_wer),
                 "mean_cer": _mean(nemo_cer), "mean_score": _mean(nemo_scores)},
        "sarvam": {"mean_wer": _mean(sarvam_wer), "median_wer": _median(sarvam_wer),
                   "mean_cer": _mean(sarvam_cer), "mean_score": _mean(sarvam_scores)},
        "head_to_head": {"nemo_wins": nemo_wins, "sarvam_wins": sarvam_wins, "ties": ties,
                         "nemo_win_rate": round(nemo_wins / len(ok), 3) if ok else None},
        "meaning": meaning,
        "number_accuracy": number_accuracy,
        "entity_accuracy": entity_accuracy,
        "per_category": per_category,
        "failure_distribution": failure_dist,
        "reframe": {
            "error_rows": len(error_rows), "perfect": len(ok) - len(error_rows),
            "real": real, "noise": noise,
            "semantic_accuracy": _mean(nemo_scores),
            "cause_distribution": dict(cause_dist),
            "confidence_dead": len(scatter) == 0,
        },
        "scatter": scatter,
        "caveat": CAVEAT,
    }


# ── HTML dashboard rendering ──────────────────────────────────────────────────

def _esc(x) -> str:
    return html.escape(str(x)) if x is not None else ""


def _fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{x * 100:.1f}%" if pct else f"{x}"


def _kpi(label, nemo, sarvam, higher_better=True):
    """A verdict tile: Neo's value large, Sarvam's beneath, plus the signed lead."""
    nv, sv = _fmt(nemo, True), _fmt(sarvam, True)
    if nemo is None or sarvam is None:
        badge = "<span class='delta tie'>no judge data</span>"
    elif abs(nemo - sarvam) < 1e-9:
        badge = "<span class='delta tie'>■ dead heat</span>"
    else:
        gap = abs(nemo - sarvam) * 100
        neo_better = (nemo > sarvam) if higher_better else (nemo < sarvam)
        cls = "good" if neo_better else "bad"
        who = "Neo leads" if neo_better else "Sarvam leads"
        arrow = "▲" if neo_better else "▼"
        badge = f"<span class='delta {cls}'>{arrow} {who} by {gap:.1f} pts</span>"
    return (f"<div class='card'><div class='klabel'>{_esc(label)}</div>"
            f"<div class='kval nemo'>{nv}</div>"
            f"<div class='kcmp'><span class='dot sarvam'></span>Sarvam {sv} {badge}</div></div>")


def _winrate_card(h2h):
    return (f"<div class='card'><div class='klabel'>Neo WER win rate</div>"
            f"<div class='kval nemo'>{_fmt(h2h['nemo_win_rate'], True)}</div>"
            f"<div class='kcmp'>Neo {h2h['nemo_wins']} · Sarvam {h2h['sarvam_wins']} · "
            f"{h2h['ties']} ties (lower WER)</div></div>")


def _nice_top(max_v):
    """Round a fractional max up to a clean axis top (nearest 10%), min 10%."""
    return max(0.1, math.ceil(max(max_v, 0.001) * 10) / 10)


def _hbars_svg(rows, top, w=640, row_h=22, gap=26, pad_l=150, pad_r=56, pad_t=26, pad_b=10):
    """Generic horizontal bar chart. rows = [(label, sublabel, value, css_class), ...]."""
    if not rows:
        return "<p class='muted'>No data.</p>"
    h = pad_t + pad_b + len(rows) * (row_h + gap)
    plot_w = w - pad_l - pad_r
    parts, ticks = [], 4
    for t in range(ticks + 1):
        gx = pad_l + plot_w * t / ticks
        parts.append(f"<line x1='{gx:.1f}' y1='{pad_t - 4}' x2='{gx:.1f}' y2='{h - pad_b}' class='grid'/>")
        parts.append(f"<text x='{gx:.1f}' y='{pad_t - 10}' class='axlabel' text-anchor='middle'>{top * t / ticks * 100:.0f}%</text>")
    for i, (label, sub, val, cls) in enumerate(rows):
        y = pad_t + i * (row_h + gap)
        v = val or 0
        bw = v / top * plot_w
        parts.append(
            f"<text x='{pad_l - 12}' y='{y + row_h * 0.55:.1f}' class='rowlabel'>{_esc(label)}</text>"
            + (f"<text x='{pad_l - 12}' y='{y + row_h * 0.55 + 14:.1f}' class='rowsub'>{_esc(sub)}</text>" if sub else "")
            + f"<rect x='{pad_l}' y='{y}' width='{max(bw, 1):.1f}' height='{row_h}' rx='4' class='{cls}'/>"
            + f"<text x='{pad_l + max(bw, 1) + 8:.1f}' y='{y + row_h * 0.72:.1f}' class='barval'>{_fmt(val, True)}</text>"
        )
    return (f"<svg viewBox='0 0 {w} {h}' class='chart' preserveAspectRatio='xMinYMin meet' role='img'>"
            f"{''.join(parts)}</svg>")


def _category_bars_svg(per_category) -> str:
    """Mean WER by category, Neo vs Sarvam, as paired horizontal bars."""
    cats = [c for c in config.CATEGORIES if c in per_category]
    if not cats:
        return "<p class='muted'>No category data.</p>"
    vals = []
    for c in cats:
        vals += [per_category[c].get("nemo_wer") or 0, per_category[c].get("sarvam_wer") or 0]
    top = _nice_top(max(vals + [0.01]))
    row_h, gap, pair_gap, pad_l, pad_r, pad_t, pad_b = 15, 24, 5, 150, 56, 26, 10
    w = 640
    block = row_h * 2 + pair_gap
    h = pad_t + pad_b + len(cats) * (block + gap)
    plot_w = w - pad_l - pad_r
    parts, ticks = [], 4
    for t in range(ticks + 1):
        gx = pad_l + plot_w * t / ticks
        parts.append(f"<line x1='{gx:.1f}' y1='{pad_t - 4}' x2='{gx:.1f}' y2='{h - pad_b}' class='grid'/>")
        parts.append(f"<text x='{gx:.1f}' y='{pad_t - 10}' class='axlabel' text-anchor='middle'>{top * t / ticks * 100:.0f}%</text>")
    for i, c in enumerate(cats):
        y = pad_t + i * (block + gap)
        a = per_category[c].get("nemo_wer") or 0
        b = per_category[c].get("sarvam_wer") or 0
        aw, bw = a / top * plot_w, b / top * plot_w
        winner = "Neo" if a < b - 1e-9 else ("Sarvam" if b < a - 1e-9 else "tie")
        parts.append(
            f"<text x='{pad_l - 12}' y='{y + row_h * 0.7:.1f}' class='rowlabel'>{_esc(c)}</text>"
            f"<text x='{pad_l - 12}' y='{y + row_h * 0.7 + 14:.1f}' class='rowsub'>n={per_category[c]['count']} · {winner} wins</text>"
            f"<rect x='{pad_l}' y='{y}' width='{max(aw, 1):.1f}' height='{row_h}' rx='3' class='b-nemo'/>"
            f"<text x='{pad_l + max(aw, 1) + 6:.1f}' y='{y + row_h * 0.8:.1f}' class='barval'>{_fmt(a, True)}</text>"
            f"<rect x='{pad_l}' y='{y + row_h + pair_gap}' width='{max(bw, 1):.1f}' height='{row_h}' rx='3' class='b-sarvam'/>"
            f"<text x='{pad_l + max(bw, 1) + 6:.1f}' y='{y + row_h + pair_gap + row_h * 0.8:.1f}' class='barval'>{_fmt(b, True)}</text>"
        )
    return (f"<svg viewBox='0 0 {w} {h}' class='chart' preserveAspectRatio='xMinYMin meet' role='img'>"
            f"{''.join(parts)}</svg>")


def _wer_vs_meaning_svg(agg) -> str:
    """Two bars: Neo's raw WER vs the meaning it actually lost — the gap is noise."""
    nwer = agg["nemo"]["mean_wer"] or 0
    sem = agg["reframe"]["semantic_accuracy"]
    meaning_lost = (1 - sem / 100) if sem is not None else 0
    top = _nice_top(max(nwer, meaning_lost, 0.01))
    rows = [
        ("Raw word-error rate", "what WER reports", nwer, "b-nemo"),
        ("Meaning actually lost", "1 − judge score", meaning_lost, "b-crit"),
    ]
    return _hbars_svg(rows, top, row_h=26, gap=30)


def _hist_svg(results: list[dict]) -> str:
    """Grouped WER histogram, Neo vs Sarvam, over 0–100% buckets."""
    ok = [r for r in results if "error" not in r]
    if not ok:
        return "<p class='muted'>No data.</p>"
    labels = [f"{i * 10}" for i in range(10)] + ["100+"]
    nemo_bins = [0] * 11
    sarvam_bins = [0] * 11

    def _bin(v):
        return min(int(v * 10), 10)

    for r in ok:
        nemo_bins[_bin(r["nemo"]["wer"])] += 1
        sarvam_bins[_bin(r["sarvam"]["wer"])] += 1
    w, h, pad_l, pad_b, pad_t = 640, 250, 30, 40, 16
    n = len(labels)
    max_v = max(nemo_bins + sarvam_bins + [1])
    plot_w = w - pad_l - 12
    plot_h = h - pad_b - pad_t
    slot = plot_w / n
    bw = slot / 2 - 3
    parts = []
    for t in range(4 + 1):
        gy = pad_t + plot_h * t / 4
        parts.append(f"<line x1='{pad_l}' y1='{gy:.1f}' x2='{w - 6}' y2='{gy:.1f}' class='grid'/>")
        parts.append(f"<text x='{pad_l - 6}' y='{gy + 3:.1f}' class='axlabel' text-anchor='end'>{max_v * (4 - t) / 4:.0f}</text>")
    parts.append(f"<line x1='{pad_l}' y1='{h - pad_b}' x2='{w - 6}' y2='{h - pad_b}' class='axis'/>")
    for i in range(n):
        x0 = pad_l + i * slot + 3
        nh = nemo_bins[i] / max_v * plot_h
        sh = sarvam_bins[i] / max_v * plot_h
        parts.append(
            f"<rect x='{x0:.1f}' y='{h - pad_b - nh:.1f}' width='{bw:.1f}' height='{nh:.1f}' rx='2' class='b-nemo'/>"
            f"<rect x='{x0 + bw + 2:.1f}' y='{h - pad_b - sh:.1f}' width='{bw:.1f}' height='{sh:.1f}' rx='2' class='b-sarvam'/>"
            f"<text x='{x0 + bw:.1f}' y='{h - pad_b + 15}' class='axlabel' text-anchor='middle'>{labels[i]}</text>"
        )
    parts.append(f"<text x='{pad_l + plot_w / 2:.1f}' y='{h - 4}' class='axlabel' text-anchor='middle'>WER bucket (%) — bars to the left = better</text>")
    return (f"<svg viewBox='0 0 {w} {h}' class='chart' preserveAspectRatio='xMinYMin meet' role='img'>"
            f"{''.join(parts)}</svg>")


def _category_table(per_category) -> str:
    cats = [c for c in config.CATEGORIES if c in per_category]
    if not cats:
        return ""
    head = ("<tr><th>Category</th><th class='num'>n</th><th class='num'>Neo WER</th>"
            "<th class='num'>Sarvam WER</th><th class='num'>Neo meaning</th>"
            "<th class='num'>Sarvam meaning</th><th>Winner</th></tr>")
    body = []
    for c in cats:
        d = per_category[c]
        a, b = d.get("nemo_wer"), d.get("sarvam_wer")
        winner = ("Neo" if (a is not None and b is not None and a < b - 1e-9)
                  else ("Sarvam" if (a is not None and b is not None and b < a - 1e-9) else "tie"))
        wc = "win-nemo" if winner == "Neo" else ("win-sarvam" if winner == "Sarvam" else "muted")
        body.append(
            f"<tr><td>{_esc(c)}</td><td class='num'>{d['count']}</td>"
            f"<td class='num'>{_fmt(a, True)}</td><td class='num'>{_fmt(b, True)}</td>"
            f"<td class='num'>{_fmt(d.get('nemo_preserve'), True)}</td>"
            f"<td class='num'>{_fmt(d.get('sarvam_preserve'), True)}</td>"
            f"<td class='{wc}'>{winner}</td></tr>"
        )
    return f"<table class='cattbl'><thead>{head}</thead><tbody>{''.join(body)}</tbody></table>"


def _verdict(agg) -> str:
    m, n, s, rf = agg["meaning"], agg["nemo"], agg["sarvam"], agg["reframe"]
    if m["nemo"] is None:
        return "Judge disabled for this run — semantic comparison unavailable."
    parts = [
        f"Neo preserves the meaning of <b>{_fmt(m['nemo'], True)}</b> of sentences, "
        f"versus Sarvam's <b>{_fmt(m['sarvam'], True)}</b>."
    ]
    if n["mean_wer"] is not None and s["mean_wer"] is not None:
        if s["mean_wer"] < n["mean_wer"]:
            parts.append(
                f"Sarvam posts a lower raw word-error rate ({_fmt(s['mean_wer'], True)} "
                f"vs {_fmt(n['mean_wer'], True)}), but {rf['noise']} of Neo's {rf['error_rows']} "
                f"flagged sentences are Telugu surface-form differences — not lost meaning."
            )
        else:
            parts.append(
                f"Neo also leads on raw word-error rate ({_fmt(n['mean_wer'], True)} "
                f"vs {_fmt(s['mean_wer'], True)})."
            )
    return " ".join(parts)


_CSS = """
:root{
  --page:#f4f3ee; --surface:#fbfaf7; --card:#ffffff;
  --ink:#161d2b; --ink2:#52514e; --muted:#7c7a74;
  --grid:#e7e6df; --axis:#c9c8c0; --border:rgba(11,11,11,.10);
  --nemo:#1baf7a; --sarvam:#eb6834; --crit:#d03b3b;
  --good:#0a7a28; --bad:#c0392b; --warn:#b8860b; --neutral:#7c7a74;
  --shadow:0 1px 2px rgba(20,29,43,.06),0 6px 20px rgba(20,29,43,.05);
}
@media (prefers-color-scheme: dark){
  :root{
    --page:#0f0f0e; --surface:#1a1a19; --card:#201f1d;
    --ink:#f3f3ee; --ink2:#c3c2b7; --muted:#928f88;
    --grid:#2c2c2a; --axis:#3a3a37; --border:rgba(255,255,255,.10);
    --nemo:#199e70; --sarvam:#d95926; --crit:#e26a6a;
    --good:#22b34a; --bad:#e26a6a; --warn:#e0a93a; --neutral:#928f88;
    --shadow:none;
  }
}
/* Explicit theme selection (viewer toggle) wins over the OS media query. */
:root[data-theme="light"]{
  --page:#f4f3ee; --surface:#fbfaf7; --card:#ffffff;
  --ink:#161d2b; --ink2:#52514e; --muted:#7c7a74;
  --grid:#e7e6df; --axis:#c9c8c0; --border:rgba(11,11,11,.10);
  --nemo:#1baf7a; --sarvam:#eb6834; --crit:#d03b3b;
  --good:#0a7a28; --bad:#c0392b; --warn:#b8860b; --neutral:#7c7a74;
  --shadow:0 1px 2px rgba(20,29,43,.06),0 6px 20px rgba(20,29,43,.05);
}
:root[data-theme="dark"]{
  --page:#0f0f0e; --surface:#1a1a19; --card:#201f1d;
  --ink:#f3f3ee; --ink2:#c3c2b7; --muted:#928f88;
  --grid:#2c2c2a; --axis:#3a3a37; --border:rgba(255,255,255,.10);
  --nemo:#199e70; --sarvam:#d95926; --crit:#e26a6a;
  --good:#22b34a; --bad:#e26a6a; --warn:#e0a93a; --neutral:#928f88;
  --shadow:none;
}
*{box-sizing:border-box;}
body{margin:0;background:var(--page);color:var(--ink);
  font:15px/1.6 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  -webkit-font-smoothing:antialiased;}
.page{max-width:1180px;margin:0 auto;padding:48px 32px 96px;}
.te{font-family:'Nirmala UI','Noto Sans Telugu',system-ui,sans-serif;}
header{margin-bottom:8px;}
h1{margin:0 0 6px;font-size:30px;font-weight:700;letter-spacing:-.02em;line-height:1.15;}
.sub{color:var(--ink2);margin:0;font-size:14px;}
.sub b{color:var(--ink);font-weight:600;}
.section{margin-top:64px;}
.secnum{font-size:12px;font-weight:700;letter-spacing:.14em;color:var(--nemo);
  text-transform:uppercase;display:block;margin-bottom:4px;}
h2{margin:0 0 6px;font-size:22px;font-weight:700;letter-spacing:-.01em;}
.lede{color:var(--ink2);margin:0 0 22px;max-width:70ch;font-size:14.5px;}
.verdict{background:var(--surface);border:1px solid var(--border);border-radius:16px;
  box-shadow:var(--shadow);padding:22px 26px;margin:20px 0 4px;font-size:16px;line-height:1.55;}
.verdict b{color:var(--nemo);}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px;margin-top:22px;}
.card{background:var(--card);border:1px solid var(--border);border-radius:16px;
  box-shadow:var(--shadow);padding:20px 22px;}
.klabel{color:var(--muted);font-size:11.5px;text-transform:uppercase;letter-spacing:.07em;font-weight:600;}
.kval{font-size:38px;font-weight:700;line-height:1.05;margin:8px 0 6px;letter-spacing:-.02em;}
.kval.nemo{color:var(--nemo);}
.kcmp{color:var(--ink2);font-size:13px;display:flex;align-items:center;flex-wrap:wrap;gap:6px;}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block;}
.dot.sarvam{background:var(--sarvam);}
.delta{font-size:11.5px;font-weight:600;padding:2px 9px;border-radius:20px;white-space:nowrap;}
.delta.good{color:var(--good);background:color-mix(in srgb,var(--good) 14%,transparent);}
.delta.bad{color:var(--bad);background:color-mix(in srgb,var(--bad) 14%,transparent);}
.delta.tie{color:var(--muted);background:color-mix(in srgb,var(--muted) 14%,transparent);}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:20px;}
.panel{background:var(--card);border:1px solid var(--border);border-radius:16px;
  box-shadow:var(--shadow);padding:22px 24px;}
.panel h3{margin:0 0 4px;font-size:13px;color:var(--muted);font-weight:700;
  text-transform:uppercase;letter-spacing:.06em;}
.panel .note{color:var(--ink2);font-size:13px;margin:0 0 16px;}
.chart{width:100%;height:auto;margin-top:4px;}
.b-nemo{fill:var(--nemo);} .b-sarvam{fill:var(--sarvam);} .b-crit{fill:var(--crit);}
.rowlabel{fill:var(--ink);font-size:12.5px;text-anchor:end;font-weight:600;}
.rowsub{fill:var(--muted);font-size:10.5px;text-anchor:end;}
.barval{fill:var(--ink2);font-size:11.5px;font-variant-numeric:tabular-nums;}
.grid{stroke:var(--grid);stroke-width:1;}
.axis{stroke:var(--axis);stroke-width:1;}
.axlabel{fill:var(--muted);font-size:11px;font-variant-numeric:tabular-nums;}
.legend{font-size:12.5px;color:var(--muted);margin:14px 0 0;display:flex;gap:18px;flex-wrap:wrap;}
.legend span{display:inline-flex;align-items:center;gap:7px;}
.legend i{width:12px;height:12px;border-radius:3px;display:inline-block;}
.i-nemo{background:var(--nemo);} .i-sarvam{background:var(--sarvam);} .i-crit{background:var(--crit);}
.strip{display:flex;flex-wrap:wrap;gap:14px;margin-top:8px;}
.stat{background:var(--card);border:1px solid var(--border);border-radius:14px;
  box-shadow:var(--shadow);padding:14px 18px;flex:1;min-width:150px;}
.stat .n{font-size:26px;font-weight:700;letter-spacing:-.01em;}
.stat .l{color:var(--muted);font-size:12px;margin-top:2px;}
.stat.real .n{color:var(--crit);} .stat.noise .n{color:var(--ink2);} .stat.ok .n{color:var(--nemo);}
.cattbl{width:100%;border-collapse:collapse;margin-top:20px;font-size:13px;}
.cattbl th,.cattbl td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--border);}
.cattbl th{color:var(--muted);font-weight:600;font-size:11.5px;text-transform:uppercase;letter-spacing:.05em;}
.cattbl td.num,.cattbl th.num{text-align:right;font-variant-numeric:tabular-nums;}
.win-nemo{color:var(--nemo);font-weight:700;} .win-sarvam{color:var(--sarvam);font-weight:700;}
.caveat{color:var(--ink2);font-size:13px;margin:18px 0 0;padding:14px 18px;
  background:color-mix(in srgb,var(--warn) 10%,var(--surface));
  border:1px solid var(--border);border-left:3px solid var(--warn);border-radius:10px;}
.controls{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin:16px 0 14px;}
.controls input[type=text],.controls select{background:var(--card);color:var(--ink);
  border:1px solid var(--border);border-radius:10px;padding:9px 12px;font-size:13px;}
.controls input[type=text]{min-width:240px;flex:1;}
.controls label{color:var(--ink2);font-size:13px;display:flex;gap:7px;align-items:center;}
.count{color:var(--muted);font-size:12.5px;margin-left:auto;}
.wrap{overflow-x:auto;border:1px solid var(--border);border-radius:16px;box-shadow:var(--shadow);}
table.data{width:100%;border-collapse:collapse;background:var(--card);}
table.data th,table.data td{padding:12px 14px;text-align:left;border-bottom:1px solid var(--border);
  vertical-align:top;font-size:13px;}
table.data th{color:var(--muted);font-weight:600;cursor:default;white-space:nowrap;
  position:sticky;top:0;background:var(--card);user-select:none;font-size:11.5px;
  text-transform:uppercase;letter-spacing:.04em;}
table.data th[data-k]{cursor:pointer;}
table.data th[aria-sort=descending]::after{content:' ▾';color:var(--nemo);}
table.data th[aria-sort=ascending]::after{content:' ▴';color:var(--nemo);}
td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;}
td.en{max-width:210px;color:var(--ink);}
td.te.ref{max-width:220px;color:var(--ink2);}
td.te.ref audio{margin-top:8px;height:30px;width:170px;display:block;}
td.mcell{max-width:290px;}
td.mcell .te{color:var(--ink);}
td.mcell .backen{color:var(--ink2);font-size:12px;margin-top:6px;font-style:italic;}
td.why{max-width:230px;color:var(--ink2);font-size:12.5px;}
.chip{display:inline-block;background:var(--surface);border:1px solid var(--border);
  border-radius:20px;padding:2px 9px;margin:1px 3px 1px 0;font-size:11px;color:var(--muted);}
.badges{margin-top:9px;display:flex;gap:6px;flex-wrap:wrap;}
.badge{font-size:11px;font-weight:600;padding:2px 8px;border-radius:6px;
  background:var(--surface);border:1px solid var(--border);color:var(--ink2);
  font-variant-numeric:tabular-nums;}
.badge.s-good{color:var(--good);border-color:color-mix(in srgb,var(--good) 40%,var(--border));}
.badge.s-warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 40%,var(--border));}
.badge.s-bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 40%,var(--border));}
.badge.w-better{color:var(--good);} .badge.w-worse{color:var(--bad);}
.ins{background:color-mix(in srgb,var(--crit) 16%,transparent);
  border-bottom:2px solid var(--crit);border-radius:2px;padding:0 1px;}
.del{color:var(--muted);text-decoration:line-through;opacity:.8;margin-left:4px;}
.muted{color:var(--muted);}
audio{height:30px;}
"""


def render_html(agg: dict, results: list[dict], meta: dict) -> str:
    n, s, h2h, rf = agg["nemo"], agg["sarvam"], agg["head_to_head"], agg["reframe"]
    m, na, ea = agg["meaning"], agg["number_accuracy"], agg["entity_accuracy"]

    results_json = json.dumps(results, ensure_ascii=False).replace("<", "\\u003c")
    cats_json = json.dumps(config.CATEGORIES)

    kpis = "".join([
        _kpi("Meaning preserved", m["nemo"], m["sarvam"], higher_better=True),
        _kpi("Number accuracy", na["nemo"], na["sarvam"], higher_better=True),
        _kpi("Named-entity accuracy", ea["nemo"], ea["sarvam"], higher_better=True),
        _kpi("Mean word-error rate", n["mean_wer"], s["mean_wer"], higher_better=False),
        _kpi("Mean char-error rate", n["mean_cer"], s["mean_cer"], higher_better=False),
        _winrate_card(h2h),
    ])

    judge_label = config.JUDGE_MODEL if meta.get("judge") else "off"

    head = (
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"<title>Neo vs Sarvam — Telugu ASR Gap Analysis — {_esc(meta.get('run_id', ''))}</title>\n"
        f"<style>{_CSS}</style></head><body><div class=\"page\">\n"
    )

    header = (
        "<header>"
        "<h1>Neo vs Sarvam — Telugu ASR Gap Analysis</h1>"
        f"<p class=\"sub\">Run <b>{_esc(meta.get('run_id', ''))}</b> · "
        f"{agg['succeeded']} of {agg['total']} sentences scored · "
        f"ASR <b>Vaani-FastConformer-Telugu (Neo)</b> vs <b>Sarvam Saaras</b> · "
        f"reference voice + translation <b>Sarvam (Mayura / Bulbul)</b> · "
        f"judge <b>{_esc(judge_label)}</b> · meaning threshold ≥ {m['threshold']}</p>"
        "</header>"
    )

    sec1 = (
        "<div class=\"section\">"
        "<span class=\"secnum\">01 — Verdict</span>"
        "<h2>Which model understands Telugu speech better?</h2>"
        f"<div class=\"verdict\">{_verdict(agg)}</div>"
        f"<div class=\"cards\">{kpis}</div>"
        "<p class=\"legend\"><span><i class=\"i-nemo\"></i>Neo (our model)</span>"
        "<span><i class=\"i-sarvam\"></i>Sarvam</span>"
        "<span>“pts” = percentage-point lead · meaning = share of sentences the judge scored ≥ "
        f"{m['threshold']}/100</span></p>"
        "</div>"
    )

    sec2 = (
        "<div class=\"section\">"
        "<span class=\"secnum\">02 — Meaning vs surface</span>"
        "<h2>Most of Neo’s “errors” aren’t meaning errors</h2>"
        "<p class=\"lede\">Word-error rate counts every spacing, ZWNJ, and "
        "digit-vs-word mismatch as a mistake. The judge measures whether the meaning "
        "actually survived. The gap between the two bars is measurement noise, not lost information.</p>"
        "<div class=\"panel\">"
        "<h3>Neo — raw error vs meaning lost</h3>"
        f"{_wer_vs_meaning_svg(agg)}"
        "<div class=\"legend\"><span><i class=\"i-nemo\"></i>Raw WER</span>"
        "<span><i class=\"i-crit\"></i>Meaning actually lost</span></div>"
        "</div>"
        "<div class=\"strip\">"
        f"<div class=\"stat real\"><div class=\"n\">{rf['real']}</div>"
        "<div class=\"l\">genuine meaning risk (numbers · grammar · phonetic)</div></div>"
        f"<div class=\"stat noise\"><div class=\"n\">{rf['noise']}</div>"
        "<div class=\"l\">surface-form noise (spacing · ZWNJ · digit format)</div></div>"
        f"<div class=\"stat ok\"><div class=\"n\">{rf['perfect']}</div>"
        "<div class=\"l\">exact matches to the reference</div></div>"
        "</div>"
        f"<p class=\"caveat\">⚠ {_esc(agg['caveat'])}</p>"
        "</div>"
    )

    sec3 = (
        "<div class=\"section\">"
        "<span class=\"secnum\">03 — Category robustness</span>"
        "<h2>Where each model is strong and weak</h2>"
        "<p class=\"lede\">Mean word-error rate by difficulty category — lower is better. "
        "The distribution shows how often each model lands a near-perfect transcript.</p>"
        "<div class=\"grid2\">"
        "<div class=\"panel\"><h3>Mean WER by category</h3>"
        f"{_category_bars_svg(agg['per_category'])}"
        "<div class=\"legend\"><span><i class=\"i-nemo\"></i>Neo</span>"
        "<span><i class=\"i-sarvam\"></i>Sarvam</span></div></div>"
        "<div class=\"panel\"><h3>WER distribution</h3>"
        f"{_hist_svg(results)}"
        "<div class=\"legend\"><span><i class=\"i-nemo\"></i>Neo</span>"
        "<span><i class=\"i-sarvam\"></i>Sarvam</span></div></div>"
        "</div>"
        f"{_category_table(agg['per_category'])}"
        "</div>"
    )

    sec4 = (
        "<div class=\"section\">"
        "<span class=\"secnum\">04 — Every sentence</span>"
        "<h2>Reference vs each model, side by side</h2>"
        "<p class=\"lede\">The perfect (reference) meaning against what each model heard. "
        "In each model’s Telugu, <span class=\"ins\">highlighted</span> words are extra/wrong "
        "and ⟨missing: …⟩ marks words it dropped. The italic line is that transcript translated "
        "back to English. “Why it differs” is the judge’s plain-language reason.</p>"
        "<div class=\"controls\">"
        "<input type=\"text\" id=\"q\" placeholder=\"Search English / Telugu…\">"
        "<select id=\"catf\"><option value=\"\">All categories</option></select>"
        "<label><input type=\"checkbox\" id=\"disonly\"> only where the models disagree</label>"
        "<span class=\"count\" id=\"count\"></span>"
        "</div>"
        "<div class=\"wrap\"><table class=\"data\" id=\"tbl\"><thead><tr>"
        "<th data-k=\"id\" data-num=\"1\">#</th>"
        "<th data-k=\"categories\">Categories</th>"
        "<th data-k=\"english\">Original English (perfect)</th>"
        "<th>Reference Telugu (spoken)</th>"
        "<th data-k=\"nemo_score\" data-num=\"1\">Neo — heard &amp; meaning</th>"
        "<th data-k=\"sarvam_score\" data-num=\"1\">Sarvam — heard &amp; meaning</th>"
        "<th>Why it differs</th>"
        "</tr></thead><tbody id=\"tbody\"></tbody></table></div>"
        "</div>"
    )

    script = (
        "<script>\nconst RESULTS = " + results_json + ";\n"
        "const CATEGORIES = " + cats_json + ";\n"
        + _TABLE_JS + "\n</script>\n"
    )

    return head + header + sec1 + sec2 + sec3 + sec4 + script + "</div></body></html>"


_TABLE_JS = r"""
const $=id=>document.getElementById(id);
const DASH='—';
CATEGORIES.forEach(c=>$('catf').add(new Option(c,c)));

function fpct(x){ return (x==null||x===Infinity)?DASH:(x*100).toFixed(1)+'%'; }
function norm(t){ return (t||'').normalize('NFC').replace(/[‌‍]/g,'').replace(/[.,!?;:"'()\[\]{}<>/\\|@#$%^&*_+=~—–\-।॥‘’“”…₹]/g,' ').replace(/\s+/g,' ').trim(); }
function jscore(r,m){ return (r.judge && r.judge[m+'_score']!=null)? r.judge[m+'_score'] : null; }

const acc={
  id:r=>r.id,
  categories:r=>(r.categories||[]).join(' '),
  english:r=>r.english||'',
  nemo_score:r=>{const v=jscore(r,'nemo');return v==null?-1:v;},
  sarvam_score:r=>{const v=jscore(r,'sarvam');return v==null?-1:v;},
  worst:r=>{const vals=[jscore(r,'nemo'),jscore(r,'sarvam')].filter(v=>v!=null);
            return vals.length?Math.min.apply(null,vals):101;},
};
let sortKey='worst', sortDir=1;   // worst meaning first

// Word-level diff vs the reference: mark hyp tokens absent from ref (ins),
// then append reference tokens the hyp dropped (del). Cheap, set-based.
function diffFrag(ref,hyp){
  const frag=document.createElement('span');
  const refSet=new Set(norm(ref).split(' '));
  const hypSet=new Set(norm(hyp).split(' '));
  norm(hyp).split(' ').forEach((w,i)=>{ const sp=document.createElement('span');
    if(w && !refSet.has(w)) sp.className='ins';
    sp.textContent=(i?' ':'')+w; frag.appendChild(sp); });
  const dropped=norm(ref).split(' ').filter(w=>w && !hypSet.has(w));
  if(dropped.length){ const d=document.createElement('span'); d.className='del';
    d.textContent=' ⟨missing: '+dropped.join(' ')+'⟩'; frag.appendChild(d); }
  return frag;
}
function scoreCls(v){ return v==null?'':(v>=80?'s-good':(v>=50?'s-warn':'s-bad')); }
function cell(txt,cls){ const td=document.createElement('td'); if(cls)td.className=cls; td.textContent=txt; return td; }

function modelCell(r,model,other){
  const td=document.createElement('td'); td.className='mcell';
  const m=r[model]||{}, om=r[other]||{};
  const te=document.createElement('div'); te.className='te';
  te.appendChild(diffFrag(r.reference_telugu, m.telugu||'')); td.appendChild(te);
  if(m.english){ const en=document.createElement('div'); en.className='backen'; en.textContent='“'+m.english+'”'; td.appendChild(en); }
  const badges=document.createElement('div'); badges.className='badges';
  const sc=jscore(r,model);
  const sb=document.createElement('span'); sb.className='badge '+scoreCls(sc);
  sb.textContent='meaning '+(sc==null?DASH:sc); badges.appendChild(sb);
  const wb=document.createElement('span'); wb.className='badge '+(m.wer<om.wer?'w-better':(m.wer>om.wer?'w-worse':''));
  wb.textContent='WER '+fpct(m.wer); badges.appendChild(wb);
  td.appendChild(badges);
  return td;
}
function whyText(r){
  const j=r.judge; if(!j) return '';
  const tag=(c)=>(c && c!=='none')?' ['+c+']':'';
  const out=[];
  if(j.nemo_note) out.push('Neo: '+j.nemo_note+tag(j.nemo_failure_category));
  if(j.sarvam_note) out.push('Sarvam: '+j.sarvam_note+tag(j.sarvam_failure_category));
  if(!out.length && j.explanation) out.push(j.explanation);
  return out.join('  •  ');
}

function render(){
  const q=$('q').value.trim().toLowerCase(), cf=$('catf').value, dis=$('disonly').checked;
  let rows=RESULTS.filter(r=>{
    if(r.error) return false;
    if(cf && !(r.categories||[]).includes(cf)) return false;
    if(dis){ const a=jscore(r,'nemo'),b=jscore(r,'sarvam');
      if(!(a!=null && b!=null && Math.abs(a-b)>=15)) return false; }
    if(q){ const hay=[r.english,r.reference_telugu,r.nemo&&r.nemo.telugu,r.nemo&&r.nemo.english,
      r.sarvam&&r.sarvam.telugu,r.sarvam&&r.sarvam.english].join(' ').toLowerCase();
      if(!hay.includes(q)) return false; }
    return true;
  });
  const get=acc[sortKey]||acc.id;
  rows.sort((a,b)=>{ let x=get(a),y=get(b);
    if(typeof x==='string') return sortDir*x.localeCompare(y);
    return sortDir*((x>y)-(x<y)); });
  const tb=$('tbody'); tb.innerHTML='';
  for(const r of rows){
    const tr=document.createElement('tr');
    tr.appendChild(cell(r.id,'num'));
    const catd=document.createElement('td');
    (r.categories||[]).forEach(c=>{const sp=document.createElement('span');sp.className='chip';sp.textContent=c;catd.appendChild(sp);});
    tr.appendChild(catd);
    tr.appendChild(cell(r.english,'en'));
    const refTd=document.createElement('td'); refTd.className='te ref';
    const rt=document.createElement('div'); rt.textContent=r.reference_telugu||''; refTd.appendChild(rt);
    if(r.audio_path){ const au=document.createElement('audio'); au.controls=true; au.preload='none'; au.src=r.audio_path; refTd.appendChild(au); }
    tr.appendChild(refTd);
    tr.appendChild(modelCell(r,'nemo','sarvam'));
    tr.appendChild(modelCell(r,'sarvam','nemo'));
    tr.appendChild(cell(whyText(r),'why'));
    tb.appendChild(tr);
  }
  $('count').textContent=rows.length+' shown';
  document.querySelectorAll('th[data-k]').forEach(th=>{
    th.setAttribute('aria-sort', th.dataset.k===sortKey?(sortDir===1?'ascending':'descending'):'none'); });
}
document.querySelectorAll('th[data-k]').forEach(th=>th.addEventListener('click',()=>{
  const k=th.dataset.k;
  if(k===sortKey) sortDir=-sortDir; else { sortKey=k; sortDir=th.dataset.num?-1:1; }
  render(); }));
['q','catf','disonly'].forEach(id=>$(id).addEventListener('input',render));
render();
"""


def write_report(results: list[dict], out_dir: Path, meta: dict) -> dict:
    """Write report.json + report.html into out_dir. Returns the aggregate dict."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    agg = aggregate(results)
    (out_dir / "report.json").write_text(
        json.dumps({"meta": meta, "summary": agg}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "report.html").write_text(render_html(agg, results, meta), encoding="utf-8")
    return agg

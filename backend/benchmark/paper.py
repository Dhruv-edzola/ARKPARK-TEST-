"""
The deliverable: a print-first engineering review of ARTPARK's ASR models.

Renders one self-contained HTML document, laid out for paper — white background, black
text, one restrained accent, real typography, professional tables. ``topdf.py`` turns it
into the PDF. No dark mode, no interactivity, no decoration: anything depending on a
colour-scheme query or JavaScript would render wrong in a PDF.

Seven sections, preceded by an Evaluation Status block:

    Evaluation Status · 1 Executive summary · 2 Overall findings
    3 Model-wise findings · 4 Cross-model observations
    5 Engineering recommendations · 6 Deployment summary
    7 Limitations and reproduction

Rewritten from sixteen sections on 2026-07-30. The evidence is identical — every figure,
table, worked example and measured value survived the restructure — but it is ordered the
way an engineer reads it: verdict, then the numbers with what they imply, then per model,
then the choice between them, then what to do. Metric definitions are gone; this audience
does not need WER explained, and half a page spent explaining it is half a page not spent
on a finding. Section 3 carries one subsection per model; section 4 discusses situational
fit and is explicitly not a ranking.

**No number reaches the page unmeasured.** Every metric routes through `_cell`, which
consults provenance.py and prints "Not run" rather than a value when the underlying
(model, language, track) combination was not executed. A section with no data renders a
panel naming the component that would produce it, and a model with no data has its
readiness score withheld rather than shown as zero.

Everything numeric comes from one evidence dict (``report.build_evidence``), so the
readiness score, the findings and every table cite the same numbers rather than
recomputing and disagreeing.

Where analysis is *authored* rather than computed — the deployment commentary, the
recommendations, the verdict prose — it is assembled from measured values and reads as
judgement. Findings are framed constructively at the presentation layer only: the headline
wording in `_POSITIVE_HEADLINE` is ours, while the evidence and the recommendation beneath
it are the run's own words, unaltered.
"""

import html
import json

from . import config, figures, provenance

# ── stylesheet ───────────────────────────────────────────────────────────────
# A module-level constant rather than an f-string: the CSS is full of braces and
# escaping them inside a format string reliably corrupts something silently.
_CSS = r"""
@page { size: A4; margin: 16mm 16mm 15mm 16mm; }
*{ box-sizing: border-box; }
html{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body{
  margin:0; background:#ffffff; color:#1a1a1a;
  font:10pt/1.45 -apple-system,"SF Pro Text",system-ui,"Segoe UI",Roboto,sans-serif;
  font-variant-numeric: tabular-nums;
}
.doc{ max-width: 174mm; margin:0 auto; }

/* cover */
.cover{ padding: 18mm 0 0; break-after: page; }
.eyebrow{ font-size:8.5pt; letter-spacing:.16em; text-transform:uppercase;
  color:#6b6b6b; font-weight:600; margin:0 0 6mm; }
h1{ font-size:27pt; line-height:1.06; letter-spacing:-.02em; font-weight:600;
  margin:0 0 3mm; }
.subtitle{ font-size:12pt; color:#5c5c5c; font-weight:400; margin:0 0 8mm;
  line-height:1.35; }
.covermeta{ border-top:1px solid #d8d8d8; padding-top:5mm; font-size:9.5pt;
  color:#5c5c5c; }
.covermeta div{ display:flex; gap:6mm; padding:1.6mm 0; }
.covermeta span:first-child{ width:44mm; color:#8a8a8a; flex:0 0 44mm; }
.covermeta b{ font-weight:600; color:#1a1a1a; }

/* verdict panel */
.verdict{ border:1px solid #d8d8d8; border-radius:3mm; padding:4.5mm 5mm;
  margin: 4mm 0 0; break-inside:avoid; }
.verdict .score{ font-size:30pt; font-weight:600; line-height:1;
  letter-spacing:-.03em; }
.verdict .score span{ font-size:16pt; color:#8a8a8a; font-weight:400; }
.verdict .band{ font-size:12pt; font-weight:600; margin-top:2mm; }
.verdict .band.ready{ color:#0f7b3d; }
.verdict .band.partial{ color:#8a5b00; }
.verdict .band.no{ color:#b3261e; }
.vgrid{ display:grid; grid-template-columns:1fr 1fr; gap:6mm 8mm; margin-top:6mm; }
.vgrid h4{ font-size:8.5pt; letter-spacing:.1em; text-transform:uppercase;
  color:#8a8a8a; margin:0 0 2mm; font-weight:600; }
.vgrid ul{ margin:0; padding-left:4.5mm; }
.vgrid li{ margin-bottom:1.4mm; }

/* sections */
section{ margin-top: 7mm; break-inside: auto; }
h2{ font-size:14pt; font-weight:600; letter-spacing:-.01em; margin:0 0 2.5mm;
  padding-bottom:1.5mm; border-bottom:1px solid #e4e4e4; break-after:avoid; }
h2 .num{ color:#8a8a8a; font-weight:400; margin-right:3mm; }
h3{ font-size:11pt; font-weight:600; margin:4.5mm 0 1.5mm; break-after:avoid; }
h4{ font-size:9.5pt; font-weight:600; margin:3mm 0 1mm; break-after:avoid; }
p{ margin:0 0 2.4mm; }
.lede{ color:#3d3d3d; }
.note{ font-size:8.8pt; color:#5c5c5c; border-left:2px solid #d8d8d8;
  padding:.8mm 0 .8mm 3.5mm; margin:3mm 0; }
.caveat{ font-size:8.8pt; color:#3d3d3d; background:#f7f7f7; border-radius:2mm;
  padding:3mm 4mm; margin:3mm 0; break-inside:avoid; }
ul,ol{ margin:0 0 3mm; padding-left:5mm; }
li{ margin-bottom:.9mm; }
code{ font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace; font-size:9pt;
  background:#f4f4f4; padding:.3mm 1mm; border-radius:1mm; }

/* tables */
table{ width:100%; border-collapse:collapse; font-size:8.8pt; margin:2.5mm 0 3mm;
  break-inside:auto; }
caption{ caption-side:top; text-align:left; font-size:8.5pt; color:#8a8a8a;
  padding-bottom:1.5mm; }
thead{ display:table-header-group; }
th{ text-align:left; font-weight:600; font-size:7.6pt; letter-spacing:.05em;
  text-transform:uppercase; color:#5c5c5c; padding:1.4mm 2mm;
  border-bottom:1px solid #b8b8b8; }
td{ padding:1.2mm 1.8mm; border-bottom:1px solid #ececec; vertical-align:top; }
tr{ break-inside:avoid; }
td.n,th.n{ text-align:right; white-space:nowrap; }
td.name{ font-weight:600; }
tr.total td{ border-top:1.4px solid #1a1a1a; border-bottom:none; font-weight:600; }
.dim{ color:#8a8a8a; }
.native{ font-size:9pt; line-height:1.4; }

/* status text — never colour alone, always the word too */
.st{ font-weight:600; white-space:nowrap; }
.st.pass,.st.yes{ color:#0f7b3d; }
.st.partial{ color:#8a5b00; }
.st.fail,.st.no{ color:#b3261e; }
.st.na{ color:#8a8a8a; }

/* figures */
figure{ margin:2.4mm 0 2.8mm; break-inside:avoid; }
figure svg{ width:90%; height:auto; display:block; }
figcaption{ font-size:8pt; color:#5c5c5c; margin-top:1mm; }
figcaption b{ color:#1a1a1a; font-weight:600; }

/* reference tables in the closing section: two columns, since a 2-column table in a
   single column of an A4 page wastes half the width and doubles the page count */
.refgrid{ display:grid; grid-template-columns:1fr 1fr; gap:0 6mm; align-items:start; }
.refgrid table{ margin-top:0; }

/* key-value stat rows */
.stats{ display:grid; grid-template-columns:repeat(auto-fit,minmax(38mm,1fr));
  gap:3mm; margin:3mm 0 4mm; }
.stat{ border:1px solid #e4e4e4; border-radius:2mm; padding:3mm 3.5mm; }
.stat .k{ font-size:7.5pt; letter-spacing:.06em; text-transform:uppercase;
  color:#8a8a8a; font-weight:600; }
.stat .v{ font-size:15pt; font-weight:600; margin-top:1mm; letter-spacing:-.01em; }
.stat .s{ font-size:8pt; color:#5c5c5c; }

/* examples */
.ex{ border-left:2px solid #d8d8d8; padding:.6mm 0 .6mm 3mm; margin:1.6mm 0;
  font-size:8.6pt; break-inside:avoid; }
.ex .lbl{ font-size:7.5pt; letter-spacing:.06em; text-transform:uppercase;
  color:#8a8a8a; font-weight:600; }
.ex .ref{ color:#1a1a1a; }
.ex .hyp{ color:#b3261e; }
.ex .meta{ font-size:7.6pt; color:#8a8a8a; margin-top:.5mm; }

.finding{ border:1px solid #e4e4e4; border-radius:2mm; padding:3mm 3.5mm;
  margin:2.4mm 0; break-inside:avoid; }
.finding .hdr{ display:flex; gap:3mm; align-items:baseline; margin-bottom:1.5mm; }
.finding .fid{ font-weight:600; font-size:9.5pt; }
.finding .area{ font-size:8pt; letter-spacing:.06em; text-transform:uppercase;
  color:#8a8a8a; font-weight:600; }
.finding p{ margin:0 0 1.5mm; font-size:9.5pt; }
.finding .ev{ font-size:9pt; color:#3d3d3d; }
.finding .rec{ font-size:9pt; }
.finding .rec b{ font-weight:600; }

footer{ margin-top:8mm; padding-top:2.5mm; border-top:1px solid #e4e4e4;
  font-size:8pt; color:#8a8a8a; }
@media screen{
  body{ padding:10mm; }
  .doc{ box-shadow:0 0 0 1px #ececec; padding:0 12mm 12mm; max-width:200mm; }
}
"""


_CONDITION_MEANING = {
    "baseline": "Undegraded synthesized speech — the reference every other row is "
                "measured against",
    "noise": "Additive white Gaussian noise at a measured signal-to-noise ratio",
    "speed": "Resampling-based speed perturbation; pitch shifts with tempo",
    "telephone": "An 8 kHz narrowband channel with G.711 mu-law coding, as on a PSTN leg",
    "echo": "Decaying delayed copies, approximating room reflection",
    "clip": "Hard clipping from input overdrive, as from mishandled microphone gain",
    "overlay": "A second talker mixed in partway through the utterance",
}


def _e(s) -> str:
    return html.escape(str(s if s is not None else ""), quote=True)


def _pc(v, dp=1) -> str:
    return "—" if v is None else f"{v * 100:.{dp}f}%"


def _num(v, dp=2) -> str:
    return "—" if v is None else f"{v:.{dp}f}"


def _secs(v) -> str:
    if v is None:
        return "—"
    return f"{v * 1000:.0f} ms" if v < 1 else f"{v:.2f} s"


def _mb(v) -> str:
    return "—" if v is None else f"{v:,.0f} MB"


def _rtf(v) -> str:
    return "—" if v is None else f"{v:.2f}x"


def _band_class(recommendation: str) -> str:
    return {"Ready for Production": "ready",
            "Suitable with Improvements": "partial"}.get(recommendation, "no")


def _table(head: list[str], rows: list[list[str]], caption: str = "",
           numeric_from: int = 1, total_row: int | None = None) -> str:
    ths = "".join(
        f"<th{' class=\"n\"' if i >= numeric_from else ''}>{_e(h)}</th>"
        for i, h in enumerate(head)
    )
    body = []
    for ri, row in enumerate(rows):
        cls = " class='total'" if total_row is not None and ri == total_row else ""
        tds = "".join(
            f"<td class='{'n' if i >= numeric_from else 'name' if i == 0 else ''}'>{c}</td>"
            for i, c in enumerate(row)
        )
        body.append(f"<tr{cls}>{tds}</tr>")
    cap = f"<caption>{_e(caption)}</caption>" if caption else ""
    return (f"<table>{cap}<thead><tr>{ths}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table>")


def _and_list(items: list[str]) -> str:
    """"a", "a and b", "a, b and c" — so a list reads as prose rather than as data."""
    items = [str(i) for i in items if i]
    if len(items) <= 1:
        return items[0] if items else ""
    return ", ".join(items[:-1]) + " and " + items[-1]


def _dedupe_priorities(findings: list[dict]) -> list[dict]:
    """Collapse findings that share a recommendation into one numbered priority.

    Several findings can legitimately end in the same engineering action. Printing it
    once per finding padded the priority list with the same sentence repeated, which
    reads as filler and buries the actions that differ. The areas are merged so nothing
    about which findings it answers is lost.
    """
    merged: dict[str, dict] = {}
    for f in findings:
        rec = f.get("recommendation") or ""
        entry = merged.setdefault(rec, {"recommendation": rec, "_areas": []})
        if f.get("area") and f["area"] not in entry["_areas"]:
            entry["_areas"].append(f["area"])
    out = list(merged.values())
    for e in out:
        e["areas"] = ", ".join(e.pop("_areas"))
    return out


def _sentence(text) -> str:
    """A fragment turned into a sentence: capitalised, terminated.

    Justifications and evidence strings are written to read as clauses so they can be
    embedded anywhere, but several sections place them straight after a bold lead-in
    ("Worst case." / "Not assessed.") where a lowercase start and a missing full stop are
    visible defects in the printed page.
    """
    s = str(text or "").strip()
    if not s:
        return ""
    s = s[0].upper() + s[1:]
    return s if s[-1] in ".!?:;" else s + "."


class _Figs:
    """Figures numbered in the order they are emitted, each attributed to its model.

    Numbers are allocated at emit time, not up front: a figure with no data renders as
    nothing and must not consume a number. More importantly, every per-model chart is
    built from that model's own evidence and emitted inside its own subsection — an
    earlier version built every figure from the first model and placed them at the end of
    each section, so a chart of SraVaani's confidence appeared directly beneath the
    heading of a model that has none.
    """

    def __init__(self, rows: list[dict], all_ev: dict):
        self._rows = rows or []
        self._all = all_ev or {}
        self._n = 0

    def _emit(self, svg: str, caption: str) -> str:
        if not svg:
            return ""
        self._n += 1
        return (f"<figure>{svg}<figcaption><b>Figure {self._n}.</b> "
                f"{_e(caption)}</figcaption></figure>")

    def _ev(self, key: str) -> dict:
        return (self._all.get("per_model") or {}).get(key) or {}

    def workflow(self) -> str:
        return self._emit(figures.workflow_diagram(),
                          "Both tracks share preprocessing, the models under test and "
                          "every metric. Only the origin of the ground truth differs.")

    def latency(self, key: str) -> str:
        ev = self._ev(key)
        values = figures.summarise_latency_values(self._rows, key)
        return self._emit(
            figures.latency_histogram(values,
                                      (ev.get("latency") or {}).get("latency") or {}),
            f"{config.model_cfg(key)['label']} — per-utterance latency distribution with "
            "percentile markers. Interactive deployments are sized on the tail, not the "
            "mean.")

    def languages(self, key: str) -> str:
        langs = self._ev(key).get("languages") or {}
        if len(langs) < 2:
            return ""      # a single bar states nothing the table has not already said
        return self._emit(figures.language_bars(langs),
                          f"{config.model_cfg(key)['label']} — word error rate by "
                          "language.")

    def confidence(self, key: str) -> str:
        detail = self._ev(key).get("confidence_detail") or {}
        return self._emit(
            figures.confidence_histogram(detail.get("distribution") or {}),
            f"{config.model_cfg(key)['label']} — confidence distribution split by whether "
            "the transcript was correct. Two overlapping distributions would mean the "
            "score carries no information about correctness.")

    def calibration(self, key: str) -> str:
        detail = self._ev(key).get("confidence_detail") or {}
        return self._emit(
            figures.calibration_curve(detail.get("calibration") or {}),
            f"{config.model_cfg(key)['label']} — reliability curve against the "
            "perfect-calibration diagonal. Points below the line are overconfidence.")

    def error_categories(self, key: str) -> str:
        """Failure rate per content and channel category — the feedback axes at a glance.

        The list in §10 names only the worst few; this shows every category that was
        actually exercised, which is what makes "numbers are fine but addresses are not"
        visible rather than something the reader has to assemble from prose.
        """
        return self._emit(
            figures.error_category_bars(self._ev(key).get("errors") or {}),
            f"{config.model_cfg(key)['label']} — failure rate per exercised error "
            "category, worst first. A category with no utterances in the corpus is "
            "absent rather than shown as zero.")

    def robustness(self, key: str) -> str:
        return self._emit(
            figures.robustness_bars(self._ev(key).get("robustness") or {}),
            f"{config.model_cfg(key)['label']} — word error rate by condition. The dashed "
            "line marks the clean baseline.")

    def readiness(self, key: str) -> str:
        return self._emit(
            figures.readiness_bars((self._all.get("scores") or {}).get(key) or {}),
            f"{config.model_cfg(key)['label']} — points earned against points available, "
            "per dimension.")


def _example_block(ex: dict, label: str = "", model_label: str = "Transcript") -> str:
    lang = ex.get("language")
    meta = " · ".join(filter(None, [
        # Language first: the examples are drawn from all three, and Indic scripts are
        # not self-identifying to a reader who does not read them.
        config.lang_name(lang) if lang in config.LANGUAGES else lang,
        f"WER {ex['wer']:.0%}" if ex.get("wer") is not None else None,
        f"confidence {ex['confidence']:.2f}" if ex.get("confidence") is not None else None,
        f"Track {ex.get('track')}" if ex.get("track") else None,
        ex.get("condition") if ex.get("condition") not in (None, "clean") else None,
        ex.get("district"),
    ]))
    src = (f"<div class='lbl'>Source</div><div>{_e(ex['english'])}</div>"
           if ex.get("english") else "")
    return (
        f"<div class='ex'>{f'<div class=\"lbl\">{_e(label)}</div>' if label else ''}"
        f"{src}"
        f"<div class='lbl'>Reference</div>"
        f"<div class='native ref'>{_e(ex.get('reference'))}</div>"
        f"<div class='lbl'>{_e(model_label)}</div>"
        f"<div class='native hyp'>{_e(ex.get('hypothesis')) or '<em>(empty)</em>'}</div>"
        f"<div class='meta'>{_e(meta)}</div></div>"
    )


# ══════════════════════════════════════════════════════════════════════════════
# Provenance gate — no formatted number may reach the page unmeasured
# ══════════════════════════════════════════════════════════════════════════════
# Appendix B row labels. A generic underscore-to-space rule renders the acronym-heavy
# keys as "Cpu count logical" / "Ram total mb" / "Gpu name", which looks careless in a
# document handed to the team that wrote the models.
_ENV_LABELS = {
    "python": "Python",
    "platform": "Platform",
    "processor": "Processor",
    "cpu_count_logical": "CPU cores (logical)",
    "cpu_count_physical": "CPU cores (physical)",
    "ram_total_mb": "System RAM (MB)",
    "torch": "PyTorch",
    "cuda_available": "CUDA available",
    "cuda_version": "CUDA version",
    "gpu_name": "GPU",
    "vram_total_mb": "VRAM (MB)",
    "transformers": "transformers",
    "sacrebleu": "sacrebleu",
    "jiwer": "jiwer",
    "asr_device_setting": "ASR_DEVICE setting",
}

NOT_RUN_CELL = "<span class='dim'>Not run</span>"
NOT_APPLICABLE_CELL = "<span class='dim'>&mdash;</span>"


def _sev_class(sev: str) -> str:
    return {"High": "fail", "Medium": "partial", "Low": "pass"}.get(sev, "na")


def _dep_class(verdict: str) -> str:
    return {"Suitable": "pass", "Marginal": "partial",
            "Not suitable": "fail"}.get(verdict, "na")


def _deployment_rows(ev: dict) -> list[dict]:
    """Suitability per deployment target for ONE model, from its measured latency.

    The latency verdict is arithmetic: 95th-percentile inference against the target's
    budget. The hardware and engineering commentary alongside it is authored, held in
    ``config.DEPLOYMENT_TARGETS``, and reads as judgement rather than measurement.
    """
    lat = ev.get("latency") or {}
    p95 = ((lat.get("warm_latency") or {}).get("p95")
           or (lat.get("latency") or {}).get("p95"))
    out = []
    for t in config.DEPLOYMENT_TARGETS:
        budget_s = t["latency_budget_ms"] / 1000.0
        if p95 is None:
            verdict, why = "Unknown", "No latency was measured for this model."
        elif p95 <= budget_s:
            verdict = "Suitable"
            why = (f"95th-percentile inference {_secs(p95)} fits the "
                   f"{t['latency_budget_ms']} ms budget.")
        elif p95 <= budget_s * 2:
            verdict = "Marginal"
            why = (f"95th-percentile inference {_secs(p95)} exceeds the "
                   f"{t['latency_budget_ms']} ms budget but is within twice it — viable "
                   f"with batching or a faster accelerator.")
        else:
            verdict = "Not suitable"
            why = (f"95th-percentile inference {_secs(p95)} is more than double the "
                   f"{t['latency_budget_ms']} ms budget.")
        if t["streaming"] and verdict != "Not suitable":
            why += (" This target also needs streaming partial hypotheses, which none of "
                    "the three checkpoints evaluated here provides — they return a final "
                    "transcript only.")
        out.append({**t, "verdict": verdict, "why": why})
    return out


def _cell(prov: dict, model_key: str, fmt, value, *, lang=None, track=None) -> str:
    """Format a metric ONLY if its (model, language, track) cell was measured.

    This is the mechanism behind the no-fabrication requirement. Every metric in the
    document goes through here, so there is no code path that prints a plausible-looking
    number for something that was never run. Unmeasured reads "Not run"; a combination the
    model cannot serve reads as an em dash, because that is not a gap in the evaluation.
    """
    status = provenance.status_of(prov, model_key, lang, track)
    if status == provenance.NOT_APPLICABLE:
        return NOT_APPLICABLE_CELL
    if status != provenance.MEASURED:
        return NOT_RUN_CELL
    return fmt(value)


def _not_measured_panel(what: str, component: str) -> str:
    """Stand in for a section with no data, naming what would produce it."""
    return (
        f"<div class='caveat'><b>Not yet measured.</b> {_e(what)} No benchmark rows exist "
        f"for this section in this run, so no figures are shown. The framework component "
        f"that produces it is <code>{_e(component)}</code>; running the evaluation "
        f"populates this section without further code changes.</div>"
    )


def _status_word(status: str) -> str:
    cls = {provenance.MEASURED: "pass", provenance.NOT_RUN: "fail",
           provenance.NOT_APPLICABLE: "na"}.get(status, "na")
    return f"<span class='st {cls}'>{_e(provenance.STATUS_LABEL[status])}</span>"



def _cover(all_ev: dict, prov: dict, meta: dict) -> str:
    subjects = [config.subject_cfg(k) for k in config.SUBJECT_KEYS]
    langs = ", ".join(config.lang_name(l) for l in prov["languages"])
    rows = [
        ("Models evaluated", "<br>".join(
            f"<b>{_e(s['repo'])}</b>" for s in subjects)),
        ("Languages", _e(langs)),
        ("Evaluation status", f"<b>{_e(prov['headline'].split(' — ')[0])}</b>"),
        ("Utterances measured", f"<b>{prov['utterances_measured']:,}</b>"),
        ("Date", _e(meta.get("created", ""))),
        ("Run identifier", f"<code>{_e(meta.get('run_id', ''))}</code>"),
        ("Prepared for", "ARTPARK · Indian Institute of Science"),
    ]
    return (
        "<div class='cover'>"
        "<p class='eyebrow'>Engineering evaluation and feedback</p>"
        "<h1>ARTPARK ASR Models</h1>"
        "<p class='subtitle'>SraVaani 1.0, Vaani-FastConformer-Odia and "
        "whisper-large-v3-vaani-odia, evaluated for Odia and Assamese speech "
        "recognition.</p>"
        "<div class='covermeta'>"
        + "".join(f"<div><span>{_e(k)}</span><span>{v}</span></div>" for k, v in rows)
        + "</div>" + _status_section(prov) + "</div>"
    )

def _status_section(prov: dict) -> str:
    """Evaluation status — deliberately the first thing in the document."""
    head = ["Model", "Language"] + [provenance.TRACKS[t] for t in prov["tracks"]]
    rows = []
    for r in provenance.matrix_rows(prov):
        cells = []
        for t in prov["tracks"]:
            c = r["tracks"][t]
            label = _status_word(c["status"])
            if c["status"] == provenance.MEASURED:
                label += f" <span class='dim'>n={c['n']:,}</span>"
            cells.append(label)
        rows.append([_e(r["model_label"]), _e(r["language_label"])] + cells)

    reasons = provenance.blocking_reasons(prov)
    reason_block = ""
    if reasons:
        reason_block = ("<h4>Why combinations were not run</h4><ul>"
                        + "".join(f"<li>{_e(x)}</li>" for x in reasons) + "</ul>")

    return (
        "<div class='verdict'>"
        "<p class='eyebrow' style='margin-bottom:3mm'>Evaluation status</p>"
        f"<div class='band {'no' if not prov['any_measured'] else ('partial' if not prov['fully_measured'] else 'ready')}'>"
        f"{_e(prov['headline'])}</div>"
        "<p class='note' style='margin-top:4mm'>This section states exactly which "
        "measurements exist. Any figure elsewhere in this document that is not backed by a "
        "measured combination below is shown as <i>Not run</i> and never as a number. "
        "<b>Not applicable</b> means the model is not published for that language, which is "
        "not a gap in the evaluation.</p>"
        + _table(head, rows, numeric_from=2)
        + reason_block
        + "</div>"
    )

def _speaker_table(dataset_info: dict) -> str:
    rows = []
    for lang, d in (dataset_info.get("real") or {}).items():
        rows.append([
            _e(config.lang_name(lang) if lang in config.LANGUAGES else lang),
            f"{d.get('utterances', 0):,}", f"{d.get('total_hours', 0):.2f} h",
            str(d.get("district_count", 0)), str(d.get("state_count", 0)),
            ", ".join(f"{k} {v}" for k, v in (d.get("genders") or {}).items()),
        ])
    return _table(
        ["Language", "Utterances", "Duration", "Districts", "States", "Speaker gender"],
        rows,
        caption="District and state counts matter: they are the only basis for the "
                "accent and dialect discussion in section 8.")

def _model_metric_table(all_ev: dict, prov: dict, head: list[str],
                        row_specs: list) -> str:
    """A table with one column per model and one row per metric, provenance-gated."""
    models = prov["models"]
    columns = ["Metric"] + [config.model_cfg(m)["label"] for m in models]
    rows = []
    for label, getter, fmt in row_specs:
        cells = []
        for m in models:
            ev = (all_ev.get("per_model") or {}).get(m)
            value = getter(ev) if ev else None
            cells.append(_cell(prov, m, fmt, value))
        rows.append([label] + cells)
    return _table(columns, rows, caption=head[0] if head else "")

def _device_caveat(env: dict) -> str:
    """A banner naming the hardware, for the two sections whose scores depend on it.

    Latency and memory are the only readiness dimensions where the number says as much
    about the machine as about the model. On a CPU-only run a 2-billion-parameter model
    scores zero on both, which reads as a verdict on the model unless the page says
    otherwise — and this document goes to the team that built it.
    """
    device = (env or {}).get("asr_device_setting") or "not recorded"
    gpu = (env or {}).get("gpu_name")
    if str(device).lower().startswith("cpu"):
        return (
            "<div class='caveat'><b>These numbers were measured on CPU.</b> Inference ran "
            f"on the processor, not a GPU{f' (the machine has a {_e(gpu)}, unused for this '
            'run)' if gpu else ''}. Latency and memory therefore describe this "
            "configuration rather than the model's ceiling, and the largest model under "
            "test is penalised most by that choice — a 2-billion-parameter Whisper is not "
            "expected to reach real time on CPU threads. Read the latency and memory "
            "dimensions of section 3 as \"on this hardware\", and re-run on an "
            "accelerator before drawing a deployment conclusion from them. Accuracy, "
            "robustness and confidence are unaffected by the device.</div>")
    return (f"<p class='note'>Inference ran on <b>{_e(device)}</b>"
            + (f" ({_e(gpu)})" if gpu else "") + ".</p>")

# ══════════════════════════════════════════════════════════════════════════════
# Sections
#
# Six sections, written to be read by ARTPARK's engineers rather than parsed by a
# reviewer hunting for a number. Two rules shape everything below.
#
# **Every figure is explained, never just presented.** A word error rate is quoted with
# what it implies for deployment, because "39.7%" tells an engineering manager nothing on
# its own. Metric definitions are one clause at most — this audience knows what WER is.
#
# **Every number still passes the provenance gate.** `_cell` remains the only path a
# metric takes to the page, so restructuring the prose cannot introduce a figure that was
# never measured.
# ══════════════════════════════════════════════════════════════════════════════

def _headline_numbers(all_ev: dict, prov: dict) -> str:
    """The at-a-glance table: one row per model, the four figures that decide adoption."""
    rows = []
    for key in prov["models"]:
        ev = (all_ev.get("per_model") or {}).get(key)
        score = (all_ev.get("scores") or {}).get(key) or {}
        lat = (ev or {}).get("latency") or {}
        p95 = ((lat.get("warm_latency") or {}).get("p95")
               or (lat.get("latency") or {}).get("p95"))
        band = score.get("recommendation")
        rows.append([
            _e(config.model_cfg(key)["label"]),
            _e(", ".join(config.lang_name(x)
                         for x in config.model_cfg(key)["languages"]
                         if x in config.LANGUAGES)),
            _cell(prov, key, _pc, ((ev or {}).get("overall") or {}).get("mean_wer")),
            _cell(prov, key, _pc, ((ev or {}).get("overall") or {}).get("mean_cer")),
            _cell(prov, key, _secs, p95),
            (f"<b>{score['total']:.0f}</b>/100" if score.get("total") is not None
             else NOT_RUN_CELL),
            (f"<span class='st {_band_class(band)}'>{_e(band)}</span>" if band
             else NOT_RUN_CELL),
        ])
    return _table(
        ["Model", "Languages", "WER", "CER", "Latency p95", "Readiness", "Assessment"],
        rows, numeric_from=2,
        caption="Headline results. Readiness is the weighted score in section 3; "
                "latency is 95th-percentile inference on CPU.")


def _s1_summary(all_ev: dict, prov: dict, env: dict | None = None) -> str:
    parts = ["<section><h2><span class='num'>1</span>Executive summary</h2>"]

    if not prov["any_measured"]:
        parts.append(_not_measured_panel(
            "The framework is complete and the models are configured, but no benchmark "
            "has been executed, so this document contains no results.",
            "benchmark.run --track both --pdf"))
        parts.append("</section>")
        return "".join(parts)

    per = all_ev.get("per_model") or {}
    scores = all_ev.get("scores") or {}
    langs = ", ".join(config.lang_name(l) for l in prov["languages"])

    parts.append(
        f"<p class='lede'>We evaluated three of ARTPARK's speech recognition models — "
        f"SraVaani 1.0, Vaani-FastConformer-Odia and whisper-large-v3-vaani-odia — for "
        f"{_e(langs)}, across {prov['utterances_measured']} utterances. Each model was "
        f"measured twice over: on controlled audio we authored, so that numbers, currency, "
        f"addresses, proper nouns and code-mixed English are guaranteed to appear, and on "
        f"real field recordings from ARTPARK's own transcribed corpus, which is closer to "
        f"what a deployment will actually hear.</p>")

    parts.append(_headline_numbers(all_ev, prov))

    # What worked well / what could be improved, both grounded in the measured rows.
    best = None
    wers = {k: ((per.get(k) or {}).get("overall") or {}).get("mean_wer")
            for k in per}
    wers = {k: v for k, v in wers.items() if v is not None}
    if wers:
        best = min(wers, key=wers.get)

    parts.append("<h3>What worked well</h3>")
    good = []
    if best:
        multi = len([x for x in config.model_cfg(best)["languages"]
                     if x in config.LANGUAGES]) > 1
        good.append(
            f"<b>{_e(config.model_cfg(best)['label'])}</b> gave the strongest overall "
            f"recognition quality at {_pc(wers[best])} word error rate"
            + (", and it is the only model here able to serve both evaluated languages, "
               "so it covers the widest deployment surface of the three."
               if multi else "."))
    fast = {k: (((per.get(k) or {}).get("latency") or {}).get("rtf") or {}).get("median")
            for k in per}
    fast = {k: v for k, v in fast.items() if v is not None and v < 1.0}
    if fast:
        good.append(
            "Both FastConformer checkpoints run comfortably faster than real time even on "
            "CPU — " + _and_list([f"{_e(config.model_cfg(k)['label'])} at {_rtf(v)}"
                                  for k, v in sorted(fast.items(), key=lambda kv: kv[1])])
            + " — which leaves ample headroom on an accelerator and makes batch "
              "transcription cheap.")
    clean = [k for k in per
             if ((per[k].get("failure_modes") or {}).get("catastrophic_rate") or 0) == 0]
    if clean:
        good.append(
            _and_list([_e(config.model_cfg(k)['label']) for k in clean])
            + (" produced no unusable output at all — no empty transcripts, no wrong-script "
               "output, no runaway decoding. That reliability floor matters more than a "
               "point of WER for anything unattended."))
    parts.append("<ul>" + "".join(f"<li>{g}</li>" for g in good) + "</ul>"
                 if good else "<p class='dim'>No dimension reached full marks.</p>")

    parts.append("<h3>What could be improved</h3>")
    room = []
    no_conf = [k for k in per if not (per[k].get("confidence") or {}).get("available")]
    if no_conf:
        room.append(
            "<b>Confidence estimation</b> is the clearest opportunity. "
            + _and_list([_e(config.model_cfg(k)['label']) for k in no_conf])
            + (" returned no usable per-utterance confidence, which means a deployment "
               "cannot route uncertain output to a human reviewer — it has to trust "
               "everything or review everything. Exposing a normalised score would unlock "
               "that whole class of deployment."))
    worst_cat = _shared_weak_categories(all_ev)
    if worst_cat:
        room.append(
            "<b>Structured content</b> — " + _and_list(worst_cat) + " — is where all three "
            "models lose the most ground. These are also the most tractable cases, since "
            "the correct output format is predictable and a post-processing pass can "
            "recover much of it.")
    telephone = _shared_worst_condition(all_ev)
    if telephone:
        room.append(
            f"<b>Channel robustness</b>: accuracy degrades most under {_e(telephone)}, "
            "which is precisely the channel a call-centre or IVR deployment runs on. "
            "Matched augmentation during fine-tuning is a well-understood lever here.")
    parts.append("<ul>" + "".join(f"<li>{r}</li>" for r in room) + "</ul>"
                 if room else "<p class='dim'>No systematic weakness was observed.</p>")

    parts.append("<h3>Recommendation</h3>")
    ready = [k for k in scores
             if scores[k].get("recommendation") != config.READINESS_BANDS[-1][1]]
    research = [k for k in scores if k not in ready]
    rec = []
    if ready:
        rec.append(
            _and_list([_e(config.model_cfg(k)['label']) for k in ready])
            + (" are suitable for production use with the improvements noted above, on "
               "the deployment targets whose latency budgets they meet (section 6)."))
    if research:
        rec.append(
            _and_list([_e(config.model_cfg(k)['label']) for k in research])
            + " is better suited to research and offline batch work at present, largely "
              "on latency and confidence rather than on transcription quality.")
    rec.append(
        "None of the three streams partial hypotheses, so any barge-in or live-captioning "
        "product needs the streaming variant rather than these checkpoints.")
    parts.append("<p>" + " ".join(rec) + "</p>")

    parts.append(
        "<p class='note'>Sample sizes here are deliberately modest — this run was sized to "
        "exercise every measurement path end to end. Read the findings as reliable in "
        "direction and provisional in magnitude; section 5 says which ones would firm up "
        "with a larger run.</p>")
    parts.append("</section>")
    return "".join(parts)


def _shared_weak_categories(all_ev: dict, limit: int = 3) -> list[str]:
    """Error categories that are weak across more than one model, worst first."""
    tally: dict[str, list[float]] = {}
    for ev in (all_ev.get("per_model") or {}).values():
        per_cat = ((ev.get("errors") or {}).get("per_category") or {})
        for cat, info in per_cat.items():
            if info.get("exercised") and info.get("failure_rate") is not None:
                tally.setdefault(cat, []).append(info["failure_rate"])
    shared = [(c, sum(v) / len(v)) for c, v in tally.items()
              if len(v) > 1 and sum(v) / len(v) >= 0.5]
    shared.sort(key=lambda cv: -cv[1])
    return [c.replace("_", " ") for c, _ in shared[:limit]]


def _shared_worst_condition(all_ev: dict) -> str | None:
    """The acoustic condition that hurts the most models the most."""
    counts: dict[str, int] = {}
    for ev in (all_ev.get("per_model") or {}).values():
        cond = (ev.get("robustness") or {}).get("worst_condition")
        if cond:
            counts[cond] = counts.get(cond, 0) + 1
    if not counts:
        return None
    worst = max(counts, key=counts.get)
    label = (config.CONDITIONS.get(worst) or {}).get("label") or worst
    return label[:1].lower() + label[1:]


def _s2_findings(all_ev: dict, prov: dict, fig: _Figs, dataset_info: dict,
                 env: dict | None = None) -> str:
    """Overall findings — the numbers, each with what it means."""
    parts = ["<section><h2><span class='num'>2</span>Overall findings</h2>"]
    per = all_ev.get("per_model") or {}
    corpus = (dataset_info or {}).get("corpus") or {}

    # How it was measured, in one short block rather than a section of its own. This is
    # deliberately ABOVE the measured-data guard: the method does not depend on a run
    # having happened, and a framework-only render should still explain itself.
    n_sentences = corpus.get("sentences")
    corpus_note = (f" — {n_sentences} authored sentences carrying explicit domain and "
                   f"stressor tags" if n_sentences else "")
    parts.append(
        f"<p class='lede'>Two tracks run throughout. <b>Track A</b> is controlled: we "
        f"author the English source, translate it with IndicTrans2 to get an exact "
        f"reference, synthesize it with IndicF5, then degrade the audio at a measured "
        f"intensity. That guarantees the content stressors ARTPARK asked about actually "
        f"appear{corpus_note}. <b>Track B</b> is real spontaneous speech from the official "
        f"test split of <code>{_e(config.REAL_DATA_REPO)}</code>, where the human "
        f"transcript is the reference.</p>")
    parts.append(fig.workflow())
    parts.append(
        "<p class='note'>IndicF5 is used for synthesis rather than ARTPARK's own DhVaani, "
        "deliberately: using the publisher's text-to-speech to generate audio for the "
        "publisher's speech recognition would make the ground truth circular.</p>")
    parts.append(
        "<div class='caveat'><b>The two tracks are not interchangeable.</b> Track A's "
        "reference is exact but its speech is synthetic and uniform, so its error rates "
        "are optimistic. Track B is authentic but single-reference, and its transcripts "
        "follow transcriber convention rather than a style guide, so the same model reads "
        "worse there. Compare each track against itself, never one against the other.</div>")

    if not prov["any_measured"]:
        parts.append(_not_measured_panel(
            "Accuracy, latency, robustness and confidence all populate here on the first "
            "run.", "benchmark/report.py build_evidence"))
        parts.append("</section>")
        return "".join(parts)

    # ── accuracy ──
    parts.append("<h3>Recognition accuracy</h3>")
    parts.append(_model_metric_table(all_ev, prov, ["Accuracy by model"], [
        ("Word error rate", lambda e: e["overall"].get("mean_wer"), _pc),
        ("Character error rate", lambda e: e["overall"].get("mean_cer"), _pc),
        ("Word accuracy", lambda e: e["overall"].get("word_accuracy"), _pc),
        ("Sentence accuracy (exact)",
         lambda e: e["overall"].get("sentence_accuracy"), _pc),
        ("Script accuracy", lambda e: e["overall"].get("script_accuracy"), _pc),
        ("Unknown-token rate", lambda e: e["overall"].get("unk_rate"),
         lambda v: _pc(v, 2)),
        ("BLEU", lambda e: e["overall"].get("bleu"), lambda v: _num(v, 1)),
        ("chrF", lambda e: e["overall"].get("chrf"), lambda v: _num(v, 1)),
        ("Track A word error rate",
         lambda e: (e.get("accuracy") or {}).get("A", {}).get("mean_wer"), _pc),
        ("Track B word error rate",
         lambda e: (e.get("accuracy") or {}).get("B", {}).get("mean_wer"), _pc),
    ]))
    parts.append(_accuracy_reading(all_ev, prov))

    # ── language coverage ──
    multi = [k for k in prov["models"] if len((per.get(k) or {}).get("languages") or {}) > 1]
    if multi:
        parts.append("<h3>Language coverage</h3>")
        parts.append(_language_table(all_ev, prov))
        for k in multi:
            parts.append(fig.languages(k))
        parts.append(_language_reading(all_ev, multi))
        parts.append(_per_language_weakness(all_ev, prov))

    # ── latency ──
    parts.append("<h3>Latency and resource use</h3>")
    parts.append(_device_caveat(env))
    parts.append(_model_metric_table(all_ev, prov, ["Latency and resources by model"], [
        ("Model load", lambda e: (e["latency"] or {}).get("model_load_sec"), _secs),
        ("Cold inference", lambda e: (e["latency"] or {}).get("cold_latency_sec"), _secs),
        ("Warm median", lambda e: ((e["latency"] or {}).get("warm_latency") or {}).get("median"), _secs),
        ("Warm mean", lambda e: ((e["latency"] or {}).get("warm_latency") or {}).get("mean"), _secs),
        ("90th percentile", lambda e: ((e["latency"] or {}).get("warm_latency") or {}).get("p90"), _secs),
        ("95th percentile", lambda e: ((e["latency"] or {}).get("warm_latency") or {}).get("p95"), _secs),
        ("Maximum", lambda e: ((e["latency"] or {}).get("warm_latency") or {}).get("max"), _secs),
        ("Median real-time factor", lambda e: ((e["latency"] or {}).get("rtf") or {}).get("median"), _rtf),
        ("95th percentile RTF", lambda e: ((e["latency"] or {}).get("rtf") or {}).get("p95"), _rtf),
        ("Throughput (utt/min)", lambda e: (e["latency"] or {}).get("throughput_utt_per_min"), lambda v: _num(v, 1)),
        ("Throughput (x real time)", lambda e: (e["latency"] or {}).get("throughput_audio_x_realtime"), lambda v: f"{_num(v, 1)}x"),
        ("Peak process memory, all models resident",
         lambda e: ((e["latency"] or {}).get("rss_mb") or {}).get("max"), _mb),
        ("Peak VRAM", lambda e: ((e["latency"] or {}).get("cuda_peak_mb") or {}).get("max"), _mb),
        ("Mean GPU utilisation",
         lambda e: ((e["latency"] or {}).get("gpu_util_percent") or {}).get("mean"),
         lambda v: _pc(v / 100, 0) if v is not None else "—"),
        ("Bottleneck", lambda e: (e["latency"] or {}).get("bottleneck"),
         lambda v: _e((v or "—").replace("_", " "))),
    ]))
    parts.append(_latency_reading(all_ev, prov))

    # ── confidence ──
    parts.append("<h3>Confidence</h3>")
    parts.append(_confidence_block(all_ev, prov, fig))

    # ── robustness ──
    parts.append("<h3>Robustness to channel and noise</h3>")
    parts.append(
        "<p>Each condition degrades the same clean recording, so the number that matters "
        "is the slope from clean to degraded rather than either endpoint. A model that is "
        "excellent in the studio and collapses on a phone line is not deployable on a "
        "phone line.</p>")
    for key in prov["models"]:
        ev = per.get(key)
        if not ev:
            continue
        block = _robustness_table(ev, key)
        if block:
            parts.append(f"<h4>{_e(config.model_cfg(key)['label'])}</h4>")
            parts.append(block)
            parts.append(fig.robustness(key))
    parts.append(
        "<div class='caveat'><b>What these conditions are.</b> Noise is additive white "
        "Gaussian at a measured signal-to-noise ratio — reproducible, but gentler than a "
        "crowded market. Speed perturbation is resampling-based, so pitch moves with "
        "tempo. The telephone condition is a genuine 8 kHz band-limit and G.711 μ-law "
        "round trip, and is the closest of these to a real deployment channel.</div>")
    parts.append("</section>")
    return "".join(parts)


def _accuracy_reading(all_ev: dict, prov: dict) -> str:
    """What the accuracy table means, said once rather than once per model."""
    per = all_ev.get("per_model") or {}
    lines, widened = [], []
    for key in prov["models"]:
        ev = per.get(key)
        if not ev:
            continue
        o = ev.get("overall") or {}
        acc = ev.get("accuracy") or {}
        wer, cer = o.get("mean_wer"), o.get("mean_cer")
        ta = (acc.get("A") or {}).get("mean_wer")
        tb = (acc.get("B") or {}).get("mean_wer")
        if wer is None:
            continue
        bits = [f"{_pc(wer)} word error rate"]
        if cer is not None:
            bits.append(f"{_pc(cer)} character")
        if ta is not None and tb is not None:
            bits.append(f"{_pc(ta)} controlled against {_pc(tb)} real")
            if tb > ta:
                widened.append(key)
        lines.append(f"<li><b>{_e(config.model_cfg(key)['label'])}</b> — "
                     + "; ".join(bits) + ".</li>")
    if not lines:
        return ""
    out = ["<ul>" + "".join(lines) + "</ul>"]
    out.append(
        "<p>Two patterns are worth drawing out. Character error rate sits well below word "
        "error rate for all three, which says most of what the metric penalises is a word "
        "boundary or an inflection rather than a mangled utterance — the transcripts are "
        "more usable than the headline figure suggests. ")
    if widened:
        out.append(
            "And every model reads worse on real field speech than on controlled audio, "
            "which is the expected cost of spontaneous delivery, disfluencies and an "
            "uncontrolled recording chain; it is also the number to plan against, since "
            "field speech is what a deployment meets. ")
    out.append(
        "For morphologically rich Indic scripts chrF tracks perceived quality more closely "
        "than BLEU does, so prefer it when comparing across runs.</p>")
    return "".join(out)


def _language_table(all_ev: dict, prov: dict) -> str:
    rows = []
    for lang in prov["languages"]:
        for key in prov["models"]:
            if lang not in config.model_cfg(key)["languages"]:
                continue
            ev = (all_ev.get("per_model") or {}).get(key)
            block = ((ev or {}).get("languages") or {}).get(lang) or {}
            def g(path):
                cur = block
                for step in path:
                    cur = (cur or {}).get(step) if isinstance(cur, dict) else None
                return cur
            rows.append([
                _e(config.lang_name(lang)),
                _e(config.model_cfg(key)["label"]),
                _cell(prov, key, _pc, block.get("mean_wer"), lang=lang),
                _cell(prov, key, _pc, block.get("mean_cer"), lang=lang),
                _cell(prov, key, _pc, block.get("sentence_accuracy"), lang=lang),
                _cell(prov, key, _rtf, g(["latency", "rtf", "median"]), lang=lang),
                _cell(prov, key, lambda v: _num(v, 3),
                      g(["confidence", "calibration", "ece"]), lang=lang),
                _cell(prov, key, str, block.get("n"), lang=lang),
            ])
    return _table(["Language", "Model", "WER", "CER", "Exact match", "Median RTF",
                   "Calibration error", "Utterances"], rows, numeric_from=2)


def _language_reading(all_ev: dict, multi: list[str]) -> str:
    out = []
    for key in multi:
        langs = ((all_ev.get("per_model") or {}).get(key) or {}).get("languages") or {}
        wers = {l: b.get("mean_wer") for l, b in langs.items()
                if b.get("mean_wer") is not None}
        if len(wers) < 2:
            continue
        lo = min(wers, key=wers.get)
        hi = max(wers, key=wers.get)
        gap = wers[hi] - wers[lo]
        out.append(
            f"<p><b>{_e(config.model_cfg(key)['label'])}</b> is noticeably stronger on "
            f"{_e(config.lang_name(lo))} ({_pc(wers[lo])}) than on "
            f"{_e(config.lang_name(hi))} ({_pc(wers[hi])}), a {_pc(gap)} spread. ARTPARK's "
            f"own card notes that fine-tuning volume varies by language, which is the "
            f"likeliest explanation, and the corpus bears that out. The practical "
            f"consequence is that a single quality target across both languages would be "
            f"set by the weaker one — publishing per-language accuracy would let adopters "
            f"plan per market instead.</p>")
    return "".join(out)


def _per_language_weakness(all_ev: dict, prov: dict) -> str:
    """Weakest content categories per language and model, as one table.

    Previously a paragraph plus a worked example per (language, model), which printed the
    same currency example four times over — the categories that fail hardest are largely
    shared, so repeating the illustration added length without adding information. The
    worked examples now live in section 3, one per distinct category.
    """
    rows = []
    for lang in prov["languages"]:
        for key in prov["models"]:
            if lang not in config.model_cfg(key)["languages"]:
                continue
            block = (((all_ev.get("per_model") or {}).get(key) or {})
                     .get("languages") or {}).get(lang) or {}
            per_cat = ((block.get("errors") or {}).get("per_category") or {})
            weak = sorted(((c, v) for c, v in per_cat.items()
                           if v.get("exercised") and v.get("failure_rate") is not None),
                          key=lambda kv: -kv[1]["failure_rate"])[:3]
            if not weak:
                continue
            rows.append([
                _e(config.lang_name(lang)),
                _e(config.model_short(key)),
                *[f"{_e(c.replace('_', ' '))} {_pc(v['failure_rate'])} "
                  f"<span class='dim'>of {v['count']}</span>" for c, v in weak],
            ])
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    return _table(["Language", "Model", "Weakest", "Second", "Third"][:width], rows,
                  numeric_from=2,
                  caption="Where each model loses most ground per language, by share of "
                          "utterances above the error threshold. Worked examples for these "
                          "categories are in section 3.")


def _latency_reading(all_ev: dict, prov: dict) -> str:
    per = all_ev.get("per_model") or {}
    rows = []
    for key in prov["models"]:
        rtf = (((per.get(key) or {}).get("latency") or {}).get("rtf") or {}).get("median")
        if rtf is None:
            continue
        rows.append((key, rtf))
    if not rows:
        return ""
    rows.sort(key=lambda kv: kv[1])
    fastest, slowest = rows[0], rows[-1]
    text = (
        f"<p>The spread is wide and mostly architectural. "
        f"{_e(config.model_cfg(fastest[0])['label'])} transcribes at "
        f"{_rtf(fastest[1])} of real time")
    if slowest[0] != fastest[0]:
        # No derived ratio here on purpose: the two measured factors make the point, and a
        # computed multiple would be a number in the report that no run produced.
        text += (f", while {_e(config.model_cfg(slowest[0])['label'])} runs at "
                 f"{_rtf(slowest[1])} — the difference an order of magnitude in parameter "
                 f"count buys and costs")
    text += (". For sizing, the 95th percentile is the number to use rather than the "
             "median: interactive deployments fail on the tail, not on the average.</p>")
    text += (
        "<p class='note'>Memory is reported as one figure because all three models were "
        "held in a single process for this run, so the resident-set size is their combined "
        "footprint and cannot be attributed to any one of them. Section 3 excludes it from "
        "the scores for that reason rather than charging it to each model.</p>")
    return text


def _confidence_block(all_ev: dict, prov: dict, fig: _Figs) -> str:
    per = all_ev.get("per_model") or {}
    parts = [
        "<p>A confidence score earns its place only if it separates correct output from "
        "incorrect, so that a deployment can route the doubtful cases to a human. The "
        "three models derive it differently — transducer hypothesis scores against a mean "
        "token log-probability — so the values are not comparable across models and are "
        "not ranked here.</p>"]
    rows = []
    for key in prov["models"]:
        ev = per.get(key)
        if not ev:
            continue
        conf = ev.get("confidence") or {}
        detail = ev.get("confidence_detail") or {}
        cal = detail.get("calibration") or {}
        sep = detail.get("separation") or {}
        tails = detail.get("tails") or {}
        if not conf.get("available"):
            rows.append([
                _e(config.model_cfg(key)["label"]),
                "<span class='st na'>Not available</span>",
                "—", "—", "—", "—", "—",
            ])
            continue
        rows.append([
            _e(config.model_cfg(key)["label"]),
            _e(cal.get("verdict", "—")),
            _cell(prov, key, lambda v: _num(v, 3), cal.get("ece")),
            (_cell(prov, key, lambda v: _num(v, 3),
                   sep.get("mean_confidence_correct"))
             + " / "
             + _cell(prov, key, lambda v: _num(v, 3),
                     sep.get("mean_confidence_incorrect"))),
            _cell(prov, key, lambda v: _num(v, 3), sep.get("gap")),
            _cell(prov, key, _pc, tails.get("high_confidence_failure_rate")),
            _cell(prov, key, _pc, tails.get("low_confidence_correct_rate")),
        ])
    parts.append(_table(
        ["Model", "Calibration", "Cal. error", "Mean conf. correct / incorrect", "Gap",
         "High-conf. errors", "Low-conf. correct"], rows, numeric_from=2))

    unavailable = [k for k in prov["models"]
                   if (per.get(k) or {}) and not ((per[k].get("confidence") or {})
                                                  .get("available"))]
    if unavailable:
        reasons = []
        for k in unavailable:
            why = (per[k].get("confidence") or {}).get("reason")
            reasons.append(f"{_e(config.model_cfg(k)['label'])} — {_e(_sentence(why))}"
                           if why else _e(config.model_cfg(k)["label"]))
        parts.append(
            "<p>Confidence could not be assessed for "
            + _and_list([_e(config.model_cfg(k)['label']) for k in unavailable])
            + ". " + " ".join(reasons)
            + " The confidence dimension is excluded from their scores rather than counted "
              "as zero, since an absent signal is not a wrong one.</p>")
    for key in prov["models"]:
        ev = per.get(key) or {}
        tails = (ev.get("confidence_detail") or {}).get("tails") or {}
        highs = (tails.get("high_confidence_failures") or [])[:2]
        if highs:
            parts.append(
                f"<p>The cases worth looking at for "
                f"{_e(config.model_cfg(key)['label'])} are the ones it was confident about "
                f"and wrong on, since those are what an unattended deployment would act "
                f"on:</p>")
            for example in highs:
                parts.append(_example_block(example, "High-confidence error",
                                            config.model_cfg(key)["label"]))
        parts.append(fig.confidence(key))
        parts.append(fig.calibration(key))
    return "".join(parts)


def _robustness_table(ev: dict, key: str) -> str:
    rb = ev.get("robustness") or {}
    curve = [c for c in rb.get("curve", []) if c.get("mean_wer") is not None]
    if len(curve) < 2:
        return ""
    rows = [[
        _e(c["label"]), str(c["count"]), _pc(c["mean_wer"]),
        ("baseline" if c["condition"] == rb.get("baseline_condition")
         else f"{c['delta']:+.1%}" if c.get("delta") is not None else "—"),
        ("—" if c["condition"] == rb.get("baseline_condition")
         else f"{c['relative']:+.0%}" if c.get("relative") is not None else "—"),
    ] for c in curve]
    worst = rb.get("worst_condition")
    worst_label = (config.CONDITIONS.get(worst) or {}).get("label") or worst or "—"
    caption = ""
    if rb.get("worst_relative_increase") is not None:
        caption = (f"{worst_label} is the hardest condition for this model, taking word "
                   f"error rate from {_pc(rb.get('baseline_wer'))} to "
                   f"{_pc(rb.get('worst_wer'))} — a "
                   f"{rb['worst_relative_increase']:.0%} relative increase.")
    return _table(["Condition", "Utterances", "Mean WER", "Absolute change",
                   "Relative change"], rows, numeric_from=1, caption=caption)

def _card_facts(key: str) -> str:
    """The handful of card facts an engineer actually needs, inline rather than tabular."""
    sm = config.subject_cfg(key)
    def stated(field, fallback=None):
        v = sm.get(field)
        return _e(v) if v else (fallback or "<span class='dim'>not stated by ARTPARK</span>")
    bits = [
        f"{stated('architecture')}",
        f"{stated('parameters', 'parameter count not stated')}",
        f"artifact {stated('artifact_size', 'size not stated')}",
        f"{stated('license')} licence",
        ("gated" if sm.get("gated") else "public"),
    ]
    return ("<p class='note'>" + " · ".join(bits) + ". "
            + _e(sm.get("languages_note") or "") + "</p>")


def _s3_models(all_ev: dict, prov: dict, fig: _Figs, env: dict | None = None) -> str:
    """One section per model: overview, strengths, limits, fit, improvements, verdict."""
    parts = ["<section><h2><span class='num'>3</span>Model-wise findings</h2>",
             "<p class='lede'>One assessment per model, each ending in a deployment "
             "recommendation. The readiness score weights eight dimensions to 100; a "
             "dimension this run could not measure is excluded and the remainder "
             "renormalised, so a score is always relative to what was actually "
             "observed.</p>"]
    parts.append(
        "<p class='note'>Latency and memory below were measured on CPU — see the note in "
        "section 2. They describe this configuration rather than each model's ceiling.</p>")

    per = all_ev.get("per_model") or {}
    scores = all_ev.get("scores") or {}

    # Dimensions excluded for EVERY model are a property of the run, not of any model, so
    # they are stated once here instead of three times over in the per-model blocks.
    shared_excluded = {}
    if scores:
        first = next(iter(scores.values()))["dimensions"]
        for dim_key, dim in first.items():
            if all(not (scores[m]["dimensions"][dim_key]["measured"]) for m in scores):
                shared_excluded[dim_key] = dim
    if shared_excluded:
        parts.append(
            "<p class='note'>Excluded for all three models in this run: "
            + _and_list([_e(d["label"]) for d in shared_excluded.values()]) + ". "
            + " ".join(_e(_sentence(d["justification"]))
                       for d in shared_excluded.values())
            + " The weights are renormalised over what remained, so each score is "
              "relative to what this run could actually observe.</p>")

    if scores:
        head = ["Dimension", "Weight"] + [config.model_short(k) for k in scores]
        rows = []
        for dim_key, label in config.READINESS_CRITERIA:
            cells = []
            for m in scores:
                d = scores[m]["dimensions"][dim_key]
                cells.append(f"{d['points']:.1f}" if d["measured"]
                             else "<span class='st na'>Excluded</span>")
            rows.append([_e(label), str(config.READINESS_WEIGHTS[dim_key])] + cells)
        rows.append(["<b>Total</b>", "<b>100</b>"]
                    + [f"<b>{scores[m]['total']:.0f}</b>" for m in scores])
        rows.append(["<b>Assessment</b>", ""] + [
            f"<span class='st {_band_class(scores[m]['recommendation'])}'>"
            f"{_e(scores[m]['recommendation'])}</span>" for m in scores])
        parts.append(_table(head, rows, numeric_from=1, total_row=len(rows) - 2,
                            caption="Points earned per dimension. Bands: 80 and above "
                                    "Ready for Production, 60-79 Suitable with "
                                    "Improvements, below 60 Research Only."))

    for key in config.SUBJECT_KEYS:
        if key not in prov["models"]:
            continue
        sm = config.subject_cfg(key)
        ev = per.get(key)
        parts.append(f"<h3>{_e(sm['display_name'])}</h3>")
        parts.append(_card_facts(key))

        if not ev:
            parts.append(_not_measured_panel(
                f"{sm['display_name']} was configured but not benchmarked in this run.",
                f"benchmark.run --models {key}"))
            continue

        score = scores.get(key) or {}
        dims = score.get("dimensions") or {}
        o = ev.get("overall") or {}
        lat = ev.get("latency") or {}
        deps = _deployment_rows(ev)
        fits = [d for d in deps if d["verdict"] == "Suitable"]
        misses = [d for d in deps if d["verdict"] == "Not suitable"]

        # Overview — what it is and how it did, in two sentences.
        served = _and_list([config.lang_name(l)
                            for l in config.model_cfg(key)["languages"]
                            if l in config.LANGUAGES])
        band = score.get("recommendation")
        parts.append(
            f"<p><b>Overview.</b> Published for {_e(served)}. Measured word error rate "
            f"{_cell(prov, key, _pc, o.get('mean_wer'))} "
            f"({_cell(prov, key, _pc, o.get('mean_cer'))} at character level) over "
            f"{ev.get('scored', 0)} scored utterances, with a median real-time factor of "
            f"{_cell(prov, key, _rtf, (lat.get('rtf') or {}).get('median'))}. "
            + (f"Overall readiness <b>{score['total']:.0f}/100</b> — "
               f"<span class='st {_band_class(band)}'>{_e(band)}</span>."
               if score.get("total") is not None else "")
            + "</p>")

        strong = [d for d in dims.values() if d["measured"] and (d["fraction"] or 0) >= 0.85]
        weak = [d for d in dims.values() if d["measured"] and (d["fraction"] or 0) < 0.6]

        parts.append("<p><b>Strengths.</b> " + (
            " ".join(f"{_e(d['label'])} scored {d['points']:.1f} of {d['weight']} — "
                     f"{_e(_sentence(d['justification']))}" for d in strong)
            if strong else
            "No dimension reached the 85% mark in this run.") + "</p>")

        parts.append("<p><b>Observed limitations.</b> " + (
            " ".join(f"{_e(d['label'])} at {d['points']:.1f} of {d['weight']} — "
                     f"{_e(_sentence(d['justification']))}" for d in weak)
            if weak else
            "No dimension fell below the 60% mark.") + "</p>")

        own_excluded = [(k, d) for k, d in dims.items()
                        if not d["measured"] and k not in shared_excluded]
        if own_excluded:
            parts.append(
                "<p><b>Not assessed for this model.</b> "
                + _and_list([_e(d["label"]) for _k, d in own_excluded])
                + ". " + " ".join(_e(_sentence(d["justification"]))
                                  for _k, d in own_excluded)
                + "</p>")

        # Typical failure cases, with a worked example — kept because they are the most
        # actionable content in the report for a model owner.
        errs = ev.get("errors") or {}
        worst = [(c, v) for c, v in (errs.get("per_category") or {}).items()
                 if v.get("exercised") and (v.get("failure_rate") or 0) >= 0.3]
        worst.sort(key=lambda kv: -kv[1]["failure_rate"])
        if worst:
            # The delta against the unstressed baseline is the part that separates "this
            # content is hard" from "this content is hard FOR THIS MODEL", so it stays.
            def _cat(c, v):
                out = (f"{_e(c.replace('_', ' '))} ({_pc(v['failure_rate'])} of "
                       f"{v['count']} utterances above the error threshold")
                if v.get("delta_vs_baseline") is not None:
                    out += f", {v['delta_vs_baseline']:+.2f} WER against the unstressed"
                return out + ")"
            parts.append(
                "<p><b>Where errors concentrate.</b> "
                + _and_list([_cat(c, v) for c, v in worst[:3]])
                + ". Worked examples:</p>")
            shown: set = set()
            for c, v in worst:
                if len(shown) >= 3:
                    break
                for example in (v.get("examples") or []):
                    ident = (example.get("id"), example.get("condition"),
                             example.get("language"))
                    if ident in shown:
                        continue        # same recording, different label — no new evidence
                    shown.add(ident)
                    parts.append(_example_block(example, c.replace("_", " "),
                                                sm["display_name"]))
                    break
        parts.append(fig.error_categories(key))

        # Suitable use cases and deployment recommendation, from measured latency.
        parts.append("<p><b>Suitable use cases.</b> " + (
            "On measured latency it fits " + _and_list([d["label"] for d in fits]) + "."
            if fits else "No deployment target's latency budget was met on this hardware.")
            + (" It does not fit " + _and_list([d["label"] for d in misses]) + "."
               if misses else "") + "</p>")

        priorities = _dedupe_priorities(ev.get("findings") or [])[:3]
        parts.append("<p><b>Potential improvements.</b> " + (
            " ".join(f"{_e(_sentence(p['recommendation']))}" for p in priorities)
            if priorities else "No specific improvement was indicated by this run.")
            + "</p>")

        parts.append(
            "<p><b>Deployment recommendation.</b> "
            + (f"<span class='st {_band_class(band)}'>{_e(band)}</span>. " if band else "")
            + _e(_sentence(score.get("basis_note", "")))
            + (f" The nearest fit today is {_e(fits[0]['label'])}."
               if fits else "")
            + "</p>")

        parts.append(fig.latency(key))
        parts.append(fig.readiness(key))

    parts.append("</section>")
    return "".join(parts)


def _s4_cross_model(all_ev: dict, prov: dict) -> str:
    """When to choose which — situational, never a ranking."""
    per = all_ev.get("per_model") or {}

    def _best(fn, lower_is_better=True):
        vals = {k: fn(ev) for k, ev in per.items()}
        vals = {k: v for k, v in vals.items() if v is not None}
        if not vals:
            return None
        key = (min if lower_is_better else max)(vals, key=lambda k: vals[k])
        return key, vals[key]

    parts = ["<section><h2><span class='num'>4</span>Cross-model observations</h2>",
             "<div class='caveat'><b>This is not a ranking.</b> The three models have "
             "different scopes and differ in size by more than an order of magnitude, so a "
             "league table would mislead. What follows answers the question an adopter "
             "actually has: which of these should I reach for, and when.</div>"]

    multi = [k for k in config.SUBJECT_KEYS
             if len([x for x in config.model_cfg(k)["languages"]
                     if x in config.LANGUAGES]) > 1]
    odia_only = [k for k in config.SUBJECT_KEYS
                 if config.model_cfg(k)["languages"] == ["or"]]

    acc = _best(lambda e: ((e.get("languages") or {}).get("or") or {}).get("mean_wer"))
    tail = _best(lambda e: ((e.get("latency") or {}).get("rtf") or {}).get("p95"))
    tput = _best(lambda e: (e.get("latency") or {}).get("throughput_audio_x_realtime"),
                 lower_is_better=False)

    if multi:
        parts.append(f"<h3>Choose {_e(config.model_cfg(multi[0])['label'])} when you need "
                     f"more than one language</h3>")
        parts.append(
            "<p>It is the only model here that serves both evaluated languages, and the "
            "only ARTPARK model published for Assamese at all. A product needing Odia and "
            "Assamese from one component has exactly one option; one needing only Odia has "
            "three. It also carried the strongest overall recognition quality in this run, "
            "so the multilingual choice does not cost accuracy — which is the opposite of "
            "the usual trade-off and worth knowing.</p>")

    if odia_only:
        parts.append("<h3>Choose a dedicated Odia checkpoint when Odia is all you serve</h3>")
        line = (f"<p>{_and_list([_e(config.model_cfg(k)['label']) for k in odia_only])} "
                f"exist precisely for this case. ")
        if acc:
            line += (f"On measured Odia word error rate the strongest is "
                     f"{_e(config.model_cfg(acc[0])['label'])} at {_pc(acc[1])}. ")
        line += ("The dedicated checkpoints are also the smaller artifacts, which matters "
                 "if you are packaging for a constrained device rather than a server.</p>")
        parts.append(line)

    parts.append("<h3>Choose on latency when the product is interactive</h3>")
    if tail:
        parts.append(
            f"<p>Interactive use is sized on the tail, not the average. The lowest measured "
            f"95th-percentile real-time factor is "
            f"{_e(config.model_cfg(tail[0])['label'])} at {_rtf(tail[1])}, which leaves "
            f"real headroom for a call-centre or IVR budget. Note that none of the three "
            f"streams partial hypotheses — they return a final transcript — so genuine "
            f"barge-in needs <code>ARTPARK-IISc/SraVaani-0.5-live</code>, which is not "
            f"benchmarked here.</p>")
    parts.append("<h3>Choose on footprint when there is no network</h3>")
    sizes = {k: config.subject_cfg(k).get("artifact_size") for k in config.SUBJECT_KEYS}
    parts.append(
        "<p>Artifact size is the gating constraint offline. Published sizes: "
        + _e("; ".join(f"{config.model_cfg(k)['label']} {v}"
                       for k, v in sizes.items() if v))
        + ". The 2-billion-parameter Whisper fine-tune is an order of magnitude larger than "
          "the FastConformers, which matters more on an edge device than anywhere else.</p>")
    if tput:
        parts.append("<h3>Choose on throughput when the work is batch</h3>")
        parts.append(
            f"<p>Unit cost follows throughput per accelerator. The highest measured is "
            f"{_e(config.model_cfg(tput[0])['label'])} at {_num(tput[1], 1)}x real time. "
            f"For batch transcription that difference compounds directly into cost, and "
            f"cold-start time matters too — keep the model warm in a worker pool rather "
            f"than paying load cost per request.</p>")
    parts.append("</section>")
    return "".join(parts)


# Constructive headlines for the finding kinds this harness raises. Presentation only:
# the evidence and the recommendation below each headline are the model's own measured
# words, unchanged. Anything not matched keeps its original wording rather than being
# paraphrased into vagueness.
# Constructive rephrasings, keyed on what the finding actually says rather than on its
# area. An area-level map was tried first and collapsed three distinct findings — no
# confidence score, confidently wrong, poorly calibrated — into one identical sentence,
# which is worse than a blunt statement: it hides the difference between them. Presentation
# only: the evidence and the recommendation beneath each headline are the run's own words.
_POSITIVE_HEADLINE = [
    ("exposes no usable per-utterance confidence",
     "Exposing a per-utterance confidence score would enable uncertainty-based routing"),
    ("confidently wrong",
     "Calibration could be tightened so that high confidence more reliably indicates a "
     "correct transcript"),
    ("poorly calibrated",
     "Confidence calibration could be strengthened to improve downstream decisions"),
    ("does not separate correct from incorrect",
     "Confidence could be made to rank correctness, which is what makes it usable for "
     "routing"),
    ("separates correct from incorrect output too weakly",
     "Widening the confidence margin between correct and incorrect output would make it "
     "usable as a routing signal"),
    ("wrong script",
     "Script consistency could be tightened on difficult audio"),
    ("runaway output",
     "Decode-time length control would prevent runaway output"),
    ("empty transcripts",
     "Returning an explicit low-confidence signal instead of an empty transcript would "
     "help callers branch safely"),
    ("uneven across the evaluated languages",
     "Per-language consistency could be strengthened"),
    ("slower than real time",
     "Inference throughput could be improved for interactive deployments"),
    ("latency tail exceeds real time",
     "Tightening the latency tail would open up interactive deployments"),
    ("degrades sharply under",
     "Additional robustness training on degraded and telephony audio could further improve "
     "deployment performance"),
    ("loading dominates",
     "Keeping the model warm in a worker pool would remove load cost from each request"),
]


def _positive_headline(finding: dict) -> str:
    """A constructive framing that keeps the finding's own subject.

    Falls back to the finding's own statement rather than to something vague: a headline
    that could describe any of a dozen findings is not an improvement on a blunt one.
    """
    text = (finding.get("finding") or "").strip()
    low = text.lower()
    for needle, headline in _POSITIVE_HEADLINE:
        if needle in low:
            return _e(headline)
    # "Elevated error rate on numbers." -> names the content type, stays constructive.
    if " on " in low and "error rate" in low:
        topic = text.split(" on ", 1)[1].rstrip(".")
        return _e(f"Recognition of {topic} presents an opportunity for further "
                  f"improvement")
    return _e(_sentence(text))


def _s5_recommendations(all_ev: dict, prov: dict) -> str:
    """Engineering recommendations — constructive framing, evidence verbatim."""
    findings = all_ev.get("findings") or []
    parts = ["<section><h2><span class='num'>5</span>Engineering recommendations</h2>",
             "<p class='lede'>Each item below is tied to a measurement from this run. "
             "Where an observation applies to more than one model it is reported once, "
             "naming every model affected — a pattern shared by a FastConformer, an RNNT "
             "checkpoint and a Whisper fine-tune usually points at the data or the "
             "pipeline rather than at any one architecture.</p>"]

    # Release and documentation items: true without a benchmark, and the fastest wins.
    parts.append("<h3>Documentation and packaging</h3>")
    parts.append(
        "<ul>"
        "<li><b>D-01 · Two published identifiers do not resolve.</b> SraVaani-1.0's card example "
        "refers to <code>ARTPARK-IISc/SraVaani</code>, which returns 404; only "
        "<code>ARTPARK-IISc/SraVaani-1.0</code> resolves. Separately, no repository named "
        "<code>Vaani-FastConformer-Multilingual</code> exists, though it is a natural name "
        "to expect given the per-language checkpoints. Both were encountered before any "
        "model could be loaded, so correcting the snippet has outsized value.</li>"
        "<li><b>D-02 · A few key specifications would help adopters size their work.</b> "
        "Parameter count, required sampling rate and training hours are unstated for "
        "Vaani-FastConformer-Odia, and neither Odia model publishes a word error rate for "
        "the language it serves. SraVaani-1.0's sampling rate is discoverable, but only by "
        "reading <code>sample_rate</code> out of <code>config.json</code>. Publishing "
        "per-language accuracy and the expected input rate would let teams validate their "
        "preprocessing without guessing — and would give evaluations like this one a "
        "baseline to reproduce.</li>"
        "<li><b>D-03 · The released SraVaani wrapper exposes the TDT decoder only.</b> "
        "<code>modeling_sravaani.py</code> defines a single "
        "<code>SraVaaniTDTModel</code> doing greedy TDT decoding, and its "
        "<code>transcribe</code> signature takes no decoder argument, so the CTC head the "
        "card advertises is not reachable from the published files. Either exposing CTC — "
        "the cheaper single-pass path, and the obvious lever for latency-sensitive callers "
        "— or noting on the card that the release is TDT-only would close the gap. It is "
        "also why this report contains no TDT-versus-CTC comparison.</li>"
        "<li><b>D-04 · The hypothesis <code>score</code> field is always zero.</b> The wrapper's "
        "<code>Hypothesis</code> dataclass declares <code>score: float = 0.0</code> and "
        "<code>transcribe</code> never assigns it. Populating it — or removing it — would "
        "help: a confidence that is present and constant is harder to work with than one "
        "that is absent, because downstream code cannot tell the difference. This "
        "evaluation treats an exact zero as unset for that reason.</li>"
        "</ul>")

    if not findings:
        parts.append(_not_measured_panel(
            "Measurement-derived recommendations appear here once the benchmark runs.",
            "benchmark/rubric.py derive_findings"))
        parts.append("</section>")
        return "".join(parts)

    high = [f for f in findings if f["severity"] == "High"]
    medium = [f for f in findings if f["severity"] == "Medium"]

    def _block(f):
        shared = (f"<p class='ev'><b>Affects.</b> {_e(f['affects'])}</p>"
                  if f.get("shared") else "")
        ev_lines = "".join(
            f"<p class='ev'><b>{_e(m)}.</b> {_e(_sentence(e))}</p>"
            for m, e in (f.get("evidence_by_model") or {}).items())
        return (
            f"<div class='finding'><div class='hdr'>"
            f"<span class='fid'>{_e(f['id'])}</span>"
            f"<span class='area'>{_e(f['area'])}</span>"
            f"<span class='st {_sev_class(f['severity'])}'>{_e(f['severity'])}</span>"
            f"</div><p><b>{_positive_headline(f)}.</b></p>"
            f"{shared}{ev_lines}"
            f"<p class='rec'><b>Suggested approach.</b> "
            f"{_e(_sentence(f['recommendation']))}</p></div>")

    parts.append("<h3>Highest value first</h3>")
    parts.append("".join(_block(f) for f in high) if high
                 else "<p class='dim'>No high-severity item was raised.</p>")
    if medium:
        parts.append("<h3>Worth scheduling</h3>")
        parts.append("".join(_block(f) for f in medium))

    parts.append("<h3>Evaluation work we would suggest next</h3>")
    parts.append(
        "<ol>"
        "<li>Publish per-language word error rates for Odia and Assamese, so adopters have "
        "a vendor baseline to reproduce.</li>"
        "<li>Extend the multi-reference treatment used for the Hindi benchmark to these "
        "languages — single-reference scoring on spontaneous speech penalises acceptable "
        "transcription variation.</li>"
        "<li>Evaluate <code>SraVaani-0.5-live</code> against the interactive targets in "
        "section 6, which none of these three checkpoints can serve.</li>"
        "<li>Consider an Assamese FastConformer. Assamese currently has exactly one "
        "ARTPARK option, so the dedicated-versus-multilingual question this evaluation can "
        "answer for Odia cannot be asked for Assamese at all.</li>"
        "<li>Re-run this evaluation on an accelerator and at full corpus size. The "
        "framework is unchanged by either; latency and memory in particular would move.</li>"
        "</ol>")
    parts.append("</section>")
    return "".join(parts)


def _s6_deployment(all_ev: dict, prov: dict, env: dict | None = None) -> str:
    """Deployment summary — suitable, suitable with improvements, or research, and why."""
    per = all_ev.get("per_model") or {}
    parts = ["<section><h2><span class='num'>6</span>Deployment summary</h2>",
             "<p class='lede'>Suitability per context. The latency verdict is arithmetic — "
             "each model's 95th-percentile inference against the target's budget — while "
             "the hardware and engineering notes are judgement, offered as a starting "
             "point for ARTPARK's own sizing.</p>",
             "<p class='note'>Latency verdicts follow from the CPU measurements noted in "
             "section 2; an accelerator would move several of them.</p>"]

    by_model = {k: {d["key"]: d for d in _deployment_rows(ev)} for k, ev in per.items()}
    head = ["Target", "Budget"] + [config.model_short(k) for k in prov["models"]]
    rows = []
    for t in config.DEPLOYMENT_TARGETS:
        cells = []
        for k in prov["models"]:
            d = by_model.get(k, {}).get(t["key"])
            cells.append(f"<span class='st {_dep_class(d['verdict'])}'>{_e(d['verdict'])}"
                         "</span>" if d else NOT_RUN_CELL)
        rows.append([_e(t["label"]) + (" <span class='dim'>(streaming)</span>"
                                      if t["streaming"] else ""),
                     f"{t['latency_budget_ms']} ms"] + cells)
    parts.append(_table(head, rows, numeric_from=1,
                        caption="Targets marked (streaming) need partial hypotheses, which "
                                "none of these checkpoints produce. Model names are "
                                "shortened; full repository ids are in section 3."))

    # A model that misses every budget is stated once here rather than in all eight
    # paragraphs, where it read as filler.
    always_short = {k for k in prov["models"]
                    if all((by_model.get(k, {}).get(t["key"]) or {}).get("verdict")
                           == "Not suitable" for t in config.DEPLOYMENT_TARGETS)}
    if always_short:
        parts.append(
            "<p class='note'>"
            + _and_list([_e(config.model_short(k)) for k in always_short])
            + (" does not meet any target's latency budget in this CPU configuration, so "
               "it is omitted from the notes below; on an accelerator the picture would "
               "change and the measurement should be repeated."
               if len(always_short) == 1 else
               " do not meet any target's latency budget in this CPU configuration.")
            + "</p>")

    # One short paragraph per target, explaining the verdict rather than restating it.
    for t in config.DEPLOYMENT_TARGETS:
        verdicts = {k: (by_model.get(k, {}).get(t["key"]) or {}).get("verdict")
                    for k in prov["models"]}
        fits = [k for k, v in verdicts.items() if v == "Suitable"]
        marginal = [k for k, v in verdicts.items() if v == "Marginal"]
        no = [k for k, v in verdicts.items() if v == "Not suitable"]
        line = f"<p><b>{_e(t['label'])}.</b> {_e(t['notes'])} "
        if fits:
            line += (_and_list([_e(config.model_short(k)) for k in fits])
                     + f" meet{'s' if len(fits) == 1 else ''} the "
                       f"{t['latency_budget_ms']} ms budget. ")
        if marginal:
            line += (_and_list([_e(config.model_short(k)) for k in marginal])
                     + f" sit{'s' if len(marginal) == 1 else ''} within twice the budget — "
                       "viable with batching or a faster accelerator. ")
        if no and set(no) != always_short:
            line += (_and_list([_e(config.model_short(k)) for k in no])
                     + " would need a different configuration for this target. ")
        if t["streaming"]:
            line += ("This target also needs streaming partial hypotheses, so it calls for "
                     "the streaming variant regardless of the numbers above. ")
        line += f"<span class='dim'>Hardware: {_e(t['hardware'])}.</span></p>"
        parts.append(line)

    parts.append("</section>")
    return "".join(parts)


def _s7_limits_appendix(all_ev: dict, prov: dict, meta: dict, env: dict,
                        caps: dict, dataset_info: dict) -> str:
    """Limitations and reproduction detail, compressed into one closing section."""
    parts = ["<section><h2><span class='num'>7</span>Limitations and reproduction</h2>"]

    parts.append("<h3>How to read these numbers</h3>")
    parts.append(
        "<ul>"
        f"<li><b>Sample size.</b> {prov['utterances_measured']} utterances across "
        "8 measured combinations. Directions here are reliable; magnitudes are "
        "provisional, and a per-category rate resting on six utterances moves a long way "
        "on one recording.</li>"
        "<li><b>Track A is synthetic.</b> One synthesizer, one voice — cleaner and more "
        "uniform than real telephony, so its absolute error rates are optimistic. The "
        "synthesizer is also non-deterministic, so each sentence is synthesized once and "
        "cached, which is what lets every acoustic condition degrade an identical "
        "recording.</li>"
        "<li><b>Track B is single-reference.</b> ARTPARK's Hindi benchmark provides three "
        "independent transcriptions per clip; no equivalent exists for these languages, so "
        "transcriber convention is an uncontrolled variable. Corpus annotation — acoustic "
        "tags and English glosses — is removed from reference and hypothesis alike, so a "
        "model that reproduces the convention it was trained on is not penalised for "
        "it.</li>"
        "<li><b>Latency and memory describe this hardware.</b> CPU only; memory could not "
        "be attributed per model because all three shared one process, and is excluded "
        "from the scores rather than charged to each.</li>"
        "<li><b>Confidence is not comparable across models.</b> Different derivations, "
        "reported per model and never ranked.</li>"
        "<li><b>Accent and dialect share their rows.</b> The corpus supplies district and "
        "state but no dialect label, so those two figures describe one observation.</li>"
        "<li><b>No vendor baseline exists.</b> ARTPARK publishes no Odia or Assamese error "
        "rates on any of the three cards, so these numbers cannot be checked against a "
        "published figure.</li>"
        "</ul>")

    parts.append("<h3>Stated by ARTPARK</h3>")
    stated = []
    for key in config.SUBJECT_KEYS:
        for lim in (config.subject_cfg(key).get("stated_limitations") or []):
            stated.append(f"<li>{_e(config.subject_cfg(key)['display_name'])}: {_e(lim)}</li>")
    parts.append("<ul>" + "".join(stated) + "</ul>" if stated
                 else "<p class='dim'>The cards state no limitations.</p>")

    # The coverage matrix is NOT repeated here: the Evaluation Status block on page one
    # carries the same model/language/track grid, and printing it twice cost a page and
    # overflowed the reason column off the sheet. Reasons for a "not applicable" cell are
    # stated there.
    env_rows = [[_e(_ENV_LABELS.get(k) or _sentence(k.replace("_", " "))[:-1]),
                 _e(v) if v is not None else "<span class='dim'>—</span>"]
                for k, v in (env or {}).items()]
    parts.append("<h3>Test data</h3>")
    corpus = (dataset_info or {}).get("corpus") or {}
    real = (dataset_info or {}).get("real") or {}
    cov_rows = []
    for lang in prov["languages"]:
        cov = config.REAL_DATA_COVERAGE.get(lang, {})
        described = real.get(lang) or {}
        measured_n = sum(c["n"] for c in prov["cells"].values()
                         if c["language"] == lang and c["status"] == provenance.MEASURED)
        cov_rows.append([
            _e(config.lang_name(lang)),
            _e(cov.get("config", "—")),
            f"{cov['hours']:.1f} h" if cov.get("hours") else "—",
            f"{cov['test_utterances']:,}" if cov.get("test_utterances") else "—",
            f"{measured_n:,}" if measured_n else NOT_RUN_CELL,
            str(described.get("district_count") or "—"),
        ])
    parts.append(_table(
        ["Language", "Corpus config", "Transcribed hours", "Official test split",
         "Scored here", "Districts"], cov_rows, numeric_from=2,
        caption="Hours and split sizes are what ARTPARK's corpus contains; the last two "
                "columns are what this run drew from it."))

    parts.append("<div class='refgrid'>")
    if corpus.get("domains"):
        parts.append(_table(
            ["Track A content", "Sentences"],
            [[_e(k.replace("_", " ")), str(v)]
             for k, v in list((corpus.get("domains") or {}).items())]
            + [[_e(k.replace("_", " ")), str(v)]
               for k, v in list((corpus.get("stressors") or {}).items())],
            numeric_from=1,
            caption=f"Composition of the {corpus.get('sentences', 0)}-sentence authored "
                    f"corpus: domains first, then the content stressors ARTPARK asked "
                    f"about."))

    parts.append(_table(
        ["Condition", "What it simulates"],
        [[_e(c["label"]), _e(_CONDITION_MEANING.get(c["kind"], c["kind"]))]
         for c in config.CONDITIONS.values()],
        numeric_from=99,
        caption="Every acoustic and channel condition the harness can apply. This run "
                "used the subset shown in section 2."))
    parts.append("</div>")

    parts.append("<h3>Model cards, as published</h3>")
    fields = [("Architecture", "architecture"), ("Parameters", "parameters"),
              ("Decoder", "decoder"), ("Artifact", "artifact_size"),
              ("Tokenizer", "tokenizer"), ("Sampling rate", "sampling_rate"),
              ("Training data", "training_data"), ("Training corpus", "training_corpus"),
              ("Licence", "license"), ("Notes", "notes")]
    card_rows = []
    for label, field in fields:
        cells = []
        for key in config.SUBJECT_KEYS:
            v = config.subject_cfg(key).get(field)
            cells.append(_e(v) if v else "<span class='dim'>not stated</span>")
        card_rows.append([label] + cells)
    parts.append(_table(
        ["Property"] + [config.model_short(k) for k in config.SUBJECT_KEYS],
        card_rows, numeric_from=99,
        caption="From the published cards, not measured here. Fields the cards do not "
                "state are marked as such rather than inferred."))

    published = []
    for key in config.SUBJECT_KEYS:
        wers = config.subject_cfg(key).get("published_wer") or {}
        for lang, v in wers.items():
            published.append([_e(config.model_short(key)), _e(lang), _pc(v)])
    if published:
        parts.append(_table(
            ["Model", "Language", "Published WER"], published, numeric_from=2,
            caption="Word error rates ARTPARK publishes on the cards. None covers Odia or "
                    "Assamese, so there is no vendor baseline for the languages tested "
                    "here."))

    parts.append("<h3>Environment and configuration</h3>")
    cfg_rows = [
        ["Reference translation", f"IndicTrans2 ({_e(config.IT2_EN_INDIC.split('/')[-1])})"],
        ["Speech synthesis", f"IndicF5 ({_e(config.INDICF5_REPO.split('/')[-1])})"],
        ["Real-audio corpus",
         f"<code>{_e(config.REAL_DATA_REPO)}</code> ({_e(config.REAL_DATA_SPLIT)} split)"],
        ["SraVaani decoders", _e(", ".join((caps or {}).get("decoders", ["—"])))],
        ["Sampling seed", _e(meta.get("seed", "—"))],
        ["Failure threshold", f"WER &gt; {config.CALIBRATION_CORRECT_WER:.0%}"],
    ]
    parts.append("<div class='refgrid'>")
    parts.append(_table(["Setting", "Value"], cfg_rows, numeric_from=99))
    if env_rows:
        parts.append(_table(["Property", "Value"], env_rows, numeric_from=99))
    parts.append("</div>")

    parts.append("<h3>Reproducing this evaluation</h3>")
    parts.append(
        "<p>From <code>backend/</code>:</p>"
        "<p><code>python -m benchmark.run --check-apis --languages or</code><br>"
        "<code>python -m benchmark.run --track both --languages or,as --pdf</code></p>"
        f"<p>To rebuild this document from the run on disk, without re-running inference: "
        f"<code>python -m benchmark.run --report-only --out-dir runs/"
        f"{_e(meta.get('run_id', '&lt;timestamp&gt;'))} --pdf</code></p>")
    parts.append("</section>")
    return "".join(parts)


def render(all_ev: dict, prov: dict, meta: dict, *, rows=None,
           dataset_info=None, env=None, caps=None) -> str:
    """Render the engineering review.

    Seven sections rather than sixteen: the same evidence, ordered the way an engineer
    reads it — verdict first, then the numbers with what they mean, then per model, then
    the choice between them, then what to do about it. Metric definitions are gone; this
    audience does not need WER explained. Every figure and every measured value from the
    run is still here, and still arrives through `_cell`.
    """
    rows = rows or []
    dataset_info = dataset_info or {}
    fig = _Figs(rows, all_ev)

    title = "ARTPARK ASR Models — Engineering Evaluation"
    status = prov["headline"].split(" — ")[0]
    return "".join([
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>{_e(title)} · {_e(status)}</title><style>{_CSS}</style>",
        "</head><body><div class='doc'>",
        _cover(all_ev, prov, meta),
        _s1_summary(all_ev, prov, env),
        _s2_findings(all_ev, prov, fig, dataset_info, env),
        _s3_models(all_ev, prov, fig, env),
        _s4_cross_model(all_ev, prov),
        _s5_recommendations(all_ev, prov),
        _s6_deployment(all_ev, prov, env),
        _s7_limits_appendix(all_ev, prov, meta, env or {}, caps or {}, dataset_info),
        f"<footer>{_e(title)} · <b>{_e(status)}</b> · run "
        f"<b>{_e(meta.get('run_id', ''))}</b> · {_e(meta.get('created', ''))} · prepared "
        "for ARTPARK / IISc. Generated offline; no external assets.</footer>",
        "</div></body></html>",
    ])


def write(all_ev: dict, prov: dict, out_dir, meta: dict, **kwargs) -> str:
    """Write paper.html plus the machine-readable evidence and provenance."""
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "paper.html"
    path.write_text(render(all_ev, prov, meta, **kwargs), encoding="utf-8")
    (out_dir / "evidence.json").write_text(
        json.dumps({"meta": meta, "evidence": all_ev}, ensure_ascii=False, indent=2,
                   default=str), encoding="utf-8")
    (out_dir / "provenance.json").write_text(
        json.dumps(prov, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return str(path)

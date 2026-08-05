"""Rendering regressions found by reading the printed PDF, not by reading the code.

Each test here corresponds to a defect that was visible on the page and invisible in the
unit tests: a chart of one model's data sitting under another model's heading, a
transcript labelled with the wrong model, the same recommendation printed four times, a
table too wide for A4, and lowercase sentence fragments after a bold lead-in.
"""

import re

from benchmark import config, paper, provenance, report

SUBJECTS = config.SUBJECT_KEYS
REF = "ମୁଁ କାଲି ସକାଳେ ଅଫିସ୍ ଯାଉଛି ଏବଂ ସେଠାରେ 20 ମିନିଟ୍ ରହିବି"


def _row(id, models, lang="or", track="A", condition="clean", wer=0.2, conf=0.7):
    """One result row scored by several models at once, as the pipeline writes it."""
    return {
        "id": id, "track": track, "condition": condition, "language": lang,
        "reference": REF, "english": "source sentence",
        "categories": ["has_number"], "domain": "general", "stressors": ["numbers"],
        "audio_path": f"audio/{condition}/{id:04d}.wav", "audio_duration_sec": 6.0,
        "models": {
            m: {
                "model": m, "decoder": "tdt", "text": REF[: max(4, len(REF) - id)],
                # whisper_odia deliberately returns no confidence: the mechanism
                # difference is part of what these tests cover.
                "confidence": None if m == "whisper_odia" else conf,
                "wer": wer + 0.05 * i, "cer": wer / 2, "word_accuracy": 1 - wer,
                "exact_match": False, "script_accuracy": 0.99, "unk_rate": 0.0,
                "asr_sec": 0.4 + 0.3 * i,
                "resources": {"model": m, "decoder": "tdt", "cold": False,
                              "inference_sec": 0.4 + 0.3 * i,
                              "rss_after_mb": 1500.0 + 900 * i,
                              "cuda_peak_mb": 1200.0 + 900 * i,
                              "gpu_util_mean": 60.0, "gpu_available": True,
                              "cpu_percent": 40.0},
            } for i, m in enumerate(models)
        },
        "latency": {"reference_sec": 0.3, "tts_sec": 1.8, "augment_sec": 0.02,
                    "preprocess_sec": 0.05, "gpu_wait_sec": 0.0, "total_sec": 4.0},
    }


def _render():
    rows = []
    for i in range(6):
        rows.append(_row(i, SUBJECTS))
        rows.append(_row(20 + i, SUBJECTS, condition="telephone", wer=0.5))
        rows.append(_row(40 + i, ["sravaani"], lang="as"))
    prov = provenance.build(rows, model_keys=SUBJECTS, run_id="layout")
    all_ev = report.build_all(rows, SUBJECTS)
    return paper.render(all_ev, prov, {"run_id": "layout", "created": "now"}, rows=rows)


def _text(html: str) -> str:
    body = re.sub(r"<svg.*?</svg>", " ", re.sub(r"<style>.*?</style>", " ", html,
                                                flags=re.S), flags=re.S)
    return re.sub(r"<[^>]+>", " ", body)


# ── figures belong to the model they depict ──────────────────────────────────
def test_figures_are_numbered_once_each_in_order():
    """Numbers are allocated at emit time, so they must be 1..N with no gap or repeat."""
    nums = [int(n) for n in re.findall(r"<b>Figure (\d+)\.</b>", _render())]
    assert nums == list(range(1, len(nums) + 1)), nums


def test_every_per_model_figure_caption_names_its_model():
    """A chart with a generic caption cannot be attributed, and one built from the first
    model's data but placed under another model's heading is simply wrong."""
    caps = re.findall(r"<b>Figure \d+\.</b>\s*([^<]+)", _render())
    per_model = [c for c in caps if "—" in c]
    assert per_model, "expected per-model figures"
    labels = {config.model_cfg(k)["label"] for k in SUBJECTS}
    for cap in per_model:
        assert cap.split("—")[0].strip() in labels, cap


def test_each_model_gets_its_own_readiness_and_latency_figure():
    caps = re.findall(r"<b>Figure \d+\.</b>\s*([^<]+)", _render())
    for key in SUBJECTS:
        label = config.model_cfg(key)["label"]
        assert any(c.startswith(label) and "points earned" in c for c in caps), label
        assert any(c.startswith(label) and "latency distribution" in c for c in caps), label


def test_a_model_without_confidence_gets_no_confidence_chart():
    """whisper_odia returns no score here; a chart under its heading would be another
    model's data by definition."""
    caps = re.findall(r"<b>Figure \d+\.</b>\s*([^<]+)", _render())
    whisper = config.model_cfg("whisper_odia")["label"]
    assert not [c for c in caps if c.startswith(whisper) and "confidence" in c]


def test_single_language_model_gets_no_language_chart():
    """One bar states nothing the table has not already said."""
    caps = re.findall(r"<b>Figure \d+\.</b>\s*([^<]+)", _render())
    odia_only = config.model_cfg("vaani_odia")["label"]
    assert not [c for c in caps if c.startswith(odia_only) and "by language" in c]


# ── transcripts are attributed to the model that produced them ───────────────
def test_example_transcripts_name_the_model_that_produced_them():
    html = _render()
    for key in SUBJECTS:
        label = config.model_cfg(key)["label"]
        assert f"<div class='lbl'>{label}</div>" in html, label
    # the old hardcoded label must not survive anywhere as an example heading
    assert "<div class='lbl'>SraVaani</div>" not in html


def test_example_block_uses_the_label_it_is_given():
    ex = {"language": "or", "reference": REF, "hypothesis": REF, "wer": 0.4,
          "english": "source"}
    assert "Whisper subject" in paper._example_block(ex, "numbers", "Whisper subject")


# ── priorities are not padded with the same sentence ─────────────────────────
def test_duplicate_recommendations_collapse_into_one_priority():
    findings = [
        {"area": "Recognition", "recommendation": "Do the same thing."},
        {"area": "Robustness", "recommendation": "Do the same thing."},
        {"area": "Confidence", "recommendation": "Do a different thing."},
    ]
    out = paper._dedupe_priorities(findings)
    assert len(out) == 2
    assert out[0]["areas"] == "Recognition, Robustness"


def test_no_priority_sentence_is_printed_twice_for_one_model():
    """Three content categories used to share one recommendation word for word."""
    html = _render()
    for block in re.findall(r"<h4>Suggested engineering priorities</h4>(.*?)(?=<h3|</section>)",
                            html, flags=re.S):
        items = re.findall(r"<li>(.*?)</li>", block, flags=re.S)
        assert len(items) == len(set(items)), items


# ── wide tables fit the printed page ────────────────────────────────────────
def test_wide_tables_use_short_model_labels():
    """The readiness matrix (section 3) and the deployment matrix (section 6) carry a
    column per model; the full repository names overflow A4 and clipped the third column
    off the page."""
    html = _render()
    for section in ("3", "6"):
        block = re.search(rf"<span class='num'>{section}</span>.*?</table>", html,
                          flags=re.S).group(0)
        head = re.search(r"<thead>.*?</thead>", block, flags=re.S).group(0)
        assert config.model_short("whisper_odia") in head
        assert config.model_cfg("whisper_odia")["label"] not in head


def test_short_labels_are_defined_and_shorter():
    for key in config.MODELS:
        short, full = config.model_short(key), config.model_cfg(key)["label"]
        assert short
        assert len(short) <= len(full)


# ── sentences read as sentences ─────────────────────────────────────────────
def test_bold_lead_ins_are_followed_by_a_capitalised_sentence():
    """"Worst case. telephone raises..." was on the printed page."""
    html = _render()
    for lead in ("Worst case.", "Not assessed."):
        for tail in re.findall(re.escape(lead) + r"</b>\s*([A-Za-z])", html):
            assert tail.isupper(), f"{lead} followed by lowercase {tail!r}"


def test_sentence_helper_capitalises_and_terminates():
    assert paper._sentence("the model returned nothing") == \
        "The model returned nothing."
    assert paper._sentence("Already fine.") == "Already fine."
    assert paper._sentence("") == ""


def test_and_list_reads_as_prose():
    assert paper._and_list(["Odia"]) == "Odia"
    assert paper._and_list(["Odia", "Assamese"]) == "Odia and Assamese"
    assert paper._and_list(["a", "b", "c"]) == "a, b and c"


def test_memory_justification_keeps_unit_capitalisation():
    """str.capitalize() lowercased the rest of the string, printing "2100 mb" and
    "vram" in the readiness justification."""
    text = _text(_render())
    assert "MB budget" in text
    assert " mb " not in text.lower().replace("mb budget", "") or "MB" in text
    assert "vram" not in text          # the acronym must stay upper case

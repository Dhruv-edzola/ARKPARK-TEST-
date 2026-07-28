import json

from benchmark import report


def _result(id, en, cats, nwer, swer, conf, nscore, sscore, fail="none"):
    return {
        "id": id, "english": en, "categories": cats,
        "reference_telugu": "రిఫ", "audio_path": f"audio/{id:04d}.wav",
        "audio_duration_sec": 2.0,
        "nemo": {"telugu": "న", "english": "n", "confidence": conf, "wer": nwer, "cer": nwer / 2},
        "sarvam": {"telugu": "స", "english": "s", "wer": swer, "cer": swer / 2},
        "processing_time_sec": 1.0,
        "judge": {"nemo_score": nscore, "sarvam_score": sscore,
                  "nemo_failure_category": fail, "explanation": "note"},
    }


def _fixture_results():
    return [
        _result(0, "There are 5 cats.", ["has_number"], 0.10, 0.20, 0.9, 90, 80, "none"),
        _result(1, "What is your name?", ["question", "short"], 0.50, 0.10, 0.4, 40, 95, "grammar"),
        _result(2, "Ramesh went to Delhi.", ["named_entity"], 0.30, 0.30, 0.7, 70, 70, "named_entity"),
        {"id": 3, "english": "boom", "categories": ["plain"], "error": "SarvamError: nope"},
    ]


def test_aggregate_counts_and_means():
    agg = report.aggregate(_fixture_results())
    assert agg["total"] == 4
    assert agg["succeeded"] == 3
    assert agg["errored"] == 1
    # mean NeMo WER over the 3 ok rows = (0.10+0.50+0.30)/3 = 0.30
    assert agg["nemo"]["mean_wer"] == 0.30
    assert agg["sarvam"]["mean_wer"] == 0.20


def test_head_to_head_counts():
    agg = report.aggregate(_fixture_results())
    h = agg["head_to_head"]
    # row0 NeMo wins, row1 Sarvam wins, row2 tie
    assert h["nemo_wins"] == 1
    assert h["sarvam_wins"] == 1
    assert h["ties"] == 1


def test_meaning_number_entity_accuracy():
    agg = report.aggregate(_fixture_results())
    # judged nemo scores [90,40,70]: only 90 clears the 80 threshold → 1/3
    assert agg["meaning"]["nemo"] == 0.3333
    # judged sarvam scores [80,95,70]: 80 and 95 clear → 2/3
    assert agg["meaning"]["sarvam"] == 0.6667
    assert agg["meaning"]["delta"] == round(0.3333 - 0.6667, 4)
    # number accuracy over the single has_number row (scores 90 / 80 → both clear)
    assert agg["number_accuracy"]["count"] == 1
    assert agg["number_accuracy"]["nemo"] == 1.0
    assert agg["number_accuracy"]["sarvam"] == 1.0
    # entity accuracy over the single named_entity row (scores 70 / 70 → neither clears)
    assert agg["entity_accuracy"]["count"] == 1
    assert agg["entity_accuracy"]["nemo"] == 0.0


def test_per_category_robustness_fields():
    agg = report.aggregate(_fixture_results())
    hn = agg["per_category"]["has_number"]
    assert hn["nemo_wins"] == 1 and hn["sarvam_wins"] == 0  # row0 Neo WER 0.10 < 0.20
    assert hn["sarvam_score"] == 80
    assert hn["nemo_preserve"] == 1.0


def test_per_category_and_failures():
    agg = report.aggregate(_fixture_results())
    assert "has_number" in agg["per_category"]
    assert agg["per_category"]["has_number"]["count"] == 1
    assert agg["failure_distribution"]["grammar"] == 1
    assert agg["failure_distribution"]["named_entity"] == 1
    assert len(agg["scatter"]) == 3  # all ok rows have confidence


def test_write_report_produces_self_contained_html(tmp_path):
    meta = {"run_id": "testrun", "translate_engine": "Sarvam", "judge": True}
    report.write_report(_fixture_results(), tmp_path, meta)

    report_json = tmp_path / "report.json"
    report_html = tmp_path / "report.html"
    assert report_json.exists() and report_html.exists()

    saved = json.loads(report_json.read_text(encoding="utf-8"))
    assert saved["meta"]["run_id"] == "testrun"
    assert saved["summary"]["succeeded"] == 3

    htmltext = report_html.read_text(encoding="utf-8")
    lowered = htmltext.lower()
    assert "<!doctype html>" in lowered
    assert "<svg" in lowered           # charts rendered
    assert "<audio" in lowered or "au.src" in lowered  # inline audio players
    # Self-contained: no external network dependencies (relative audio src is fine).
    assert "http://" not in lowered
    assert "https://" not in lowered
    assert "cdn" not in lowered
    # Interactive table data is embedded for client-side filter/sort.
    assert "const RESULTS =" in htmltext
    assert "What is your name?" in htmltext  # a fixture sentence made it in

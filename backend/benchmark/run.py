"""
Benchmark CLI — engineering evaluation of ARTPARK's ASR models.

Subjects: SraVaani 1.0 (multilingual), Vaani-FastConformer-Odia and
whisper-large-v3-vaani-odia, across Odia and Assamese.

    python -m benchmark.run --check-apis --languages or      # load each model, probe it
    python -m benchmark.run --track a --languages or --n 3    # quick smoke run
    python -m benchmark.run --track both --pdf                # the full evaluation
    python -m benchmark.run --report-only --out-dir runs/foo --pdf   # rebuild, no spend

Writes runs/<timestamp>/ containing the PDF deliverable, its HTML source, the full
evidence JSON, a triage dashboard, and per-track per-language results.

The full three-language run is a Colab-GPU job, not a laptop one — see
benchmark/colab_run.ipynb. Locally, keep --n small.
"""

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from . import config, dataset, indictrans2, pipeline, report


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _csv(value: str | None, default: list[str]) -> list[str]:
    if not value:
        return list(default)
    return [v.strip() for v in value.split(",") if v.strip()]


def check_apis(args: argparse.Namespace) -> int:
    """Load every requested model, probe what it can actually do, ping the services.

    This is the cheapest way to find out whether a real run is possible: it surfaces a
    missing token, an unaccepted gate, an absent decoder head and a missing confidence
    score before any of them can waste GPU time.
    """
    from . import indictrans2, tts

    ok = True

    def line(name, fn):
        nonlocal ok
        try:
            print(f"  [OK]   {name}: {fn()}")
        except Exception as exc:  # noqa: BLE001 — surface any failure
            ok = False
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")

    langs = _csv(args.languages, config.DEFAULT_LANGUAGES)
    models = _csv(args.models, config.DEFAULT_MODELS)
    lang = langs[0]

    print("Subjects:")
    for k in models:
        sm = config.SUBJECT_MODELS.get(k, {})
        gate = "gated" if sm.get("gated") else "public"
        serves = ", ".join(config.lang_name(x) for x in config.model_cfg(k)["languages"]
                           if x in config.LANGUAGES)
        print(f"  {config.model_cfg(k)['label']:30s} {gate:7s} serves {serves}")
    print()

    if not config.has_hf_token():
        print("  [WARN] HF_TOKEN is not set. SraVaani, Vaani-FastConformer-Odia, IndicF5 "
              "and the Vaani corpus are all gated and will return 401. Only "
              "whisper-large-v3-vaani-odia is public.")

    holder: dict = {}

    def _translate():
        text, secs = indictrans2.to_indic("Please transfer 5,000 rupees today.", lang)
        holder["text"] = text
        return f"en→{lang} in {secs:.2f}s = {text[:44]!r}"

    def _synth():
        wav, secs = tts.synthesize(holder["text"], lang)
        holder["wav"] = wav
        return f"{len(wav)} bytes of WAV in {secs:.2f}s"

    line("IndicTrans2 reference", _translate)
    if "text" in holder:
        line("IndicF5 synthesis", _synth)

    # Per-model load + probe + one real transcription.
    for key in models:
        if lang not in config.model_cfg(key)["languages"]:
            print(f"  [skip] {config.model_cfg(key)['label']}: not published for "
                  f"{config.lang_name(lang)}")
            continue
        label = config.model_cfg(key)["label"]

        def _probe(_key=key):
            caps = _capabilities(_key)
            holder.setdefault("caps", {})[_key] = caps
            bits = [f"loaded on {caps.get('device', '?')}"]
            if caps.get("decoders"):
                bits.append(f"decoders={','.join(caps['decoders'])}")
            if caps.get("decoder_selectable") is False:
                bits.append("decoder NOT selectable")
            return " · ".join(bits)

        line(f"{label} load + probe", _probe)

        if "wav" in holder:
            def _asr(_key=key):
                import tempfile
                from . import asr
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
                    fh.write(holder["wav"])
                    tmp = fh.name
                try:
                    text, conf, secs = asr.transcribe(tmp, lang, _key,
                                                      args.decoders.split(",")[0]
                                                      if args.decoders else
                                                      config.DEFAULT_DECODER)
                finally:
                    Path(tmp).unlink(missing_ok=True)
                c = ("NONE — confidence analysis unavailable for this model"
                     if conf is None else f"{conf}")
                return f"{secs:.2f}s · confidence={c} · {text[:40]!r}"
            line(f"{label} transcription", _asr)

    if args.track in ("b", "both"):
        from . import realdata

        def _real():
            recs = realdata.sample_real(lang, n=2, seed=args.seed)
            return f"{len(recs)} real utterance(s) from the official test split"
        line("Vaani real-audio corpus", _real)

    # Persist what the probe found. These are measurements of the *artifact* — which
    # decoders it exposes, whether hypotheses carry a score — not measurements of
    # accuracy, and they cost a multi-GB load to obtain. Without saving them, a later
    # --report-only render has no capability facts to cite and prints "not available"
    # for questions this run actually answered.
    if holder.get("caps"):
        _write_capabilities(holder["caps"])
        print(f"\n  Capability probe saved to {config.CAPABILITIES_FILE}")

    print()
    print("All good." if ok else "One or more checks failed.")
    return 0 if ok else 1


def _write_capabilities(caps_by_model: dict) -> None:
    """Save probe results for later report renders, merging over any earlier probe."""
    path = config.CAPABILITIES_FILE
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            existing = {}
    existing.update({k: v for k, v in caps_by_model.items() if v})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=2, default=str),
                    encoding="utf-8")


def load_capabilities() -> dict:
    """Probe results from the last --check-apis, or {} if it has never run.

    Returns the subject-model view the paper expects: the multilingual model's caps are
    the ones §16 reports, since it is the only subject with a decoder question.
    """
    path = config.CAPABILITIES_FILE
    if not path.exists():
        return {}
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return saved.get("sravaani") or {}


def _capabilities(model_key: str) -> dict:
    """Ask an engine what it can actually do. Engines that do not probe return a stub."""
    engine = config.model_cfg(model_key)["engine"]
    if engine == "sravaani":
        from . import sravaani
        return sravaani.capabilities()
    if engine == "whisper":
        from . import whisper
        caps = whisper.capabilities()
        caps["device"] = whisper.prewarm()
        return caps
    from . import asr, runtime
    asr.prewarm([model_key], list(config.LANGUAGES))
    return {"device": runtime.resolve_device(), "decoders": ["default"],
            "decoder_selectable": False,
            "decoder_note": "This engine exposes a single decode path."}


def _load_done_ids(results_file: Path) -> set[int]:
    """Ids already successfully scored. Error rows are deliberately NOT counted as
    done, so --resume retries failures instead of skipping them forever."""
    done: set[int] = set()
    if results_file.exists():
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                row = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if "error" not in row and "id" in row:
                done.add((row["id"], row.get("condition")))
    return done


def _read_rows(results_file: Path) -> list[dict]:
    if not results_file.exists():
        return []
    rows = []
    for ln in results_file.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            try:
                rows.append(json.loads(ln))
            except json.JSONDecodeError:
                pass
    return rows


def _dedupe_latest(rows: list[dict]) -> list[dict]:
    """Keep the last row per (id, condition), so a retry supersedes its error row."""
    by_key: dict = {}
    for r in rows:
        by_key[(r.get("id"), r.get("condition"))] = r
    return [by_key[k] for k in sorted(by_key, key=lambda t: (t[0] or 0, str(t[1])))]


def _meta(args: argparse.Namespace, run_id: str, **extra) -> dict:
    meta = {
        "run_id": run_id,
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "subjects": [config.subject_cfg(k)["repo"] for k in config.SUBJECT_KEYS],
        "reference_engine": f"IndicTrans2 ({config.IT2_EN_INDIC.split('/')[-1]})",
        "tts_engine": f"IndicF5 ({config.INDICF5_REPO.split('/')[-1]})",
        "real_corpus": config.REAL_DATA_REPO,
        "decoders": args.decoders,
        "track": args.track,
        "seed": args.seed,
    }
    meta.update(extra)
    return meta


def _interrupter_for(record: dict, records: list[dict], lang: str) -> str | None:
    """Target-language text for the overlapping-speaker condition, from ANOTHER sentence.

    The overlay condition simulates a second talker, so it needs different words: mixing a
    recording with itself measures nothing about competing speech. The neighbour in the
    corpus is chosen deterministically by position, so the pairing is reproducible across
    runs and a finding can be re-examined later.

    Returns None when the corpus holds a single sentence — the pipeline then raises for the
    overlay condition rather than pretending it applied.
    """
    if len(records) < 2:
        return None
    ids = [r["id"] for r in records]
    nxt = records[(ids.index(record["id"]) + 1) % len(records)]
    text, _secs = indictrans2.to_indic(nxt["english"], lang)
    return text


def _dataset_info(langs: list[str], real_records: dict) -> dict:
    """Corpus statistics for §4, computed rather than asserted."""
    import collections

    from . import realdata

    entries = dataset.load_entries()
    return {
        "corpus": {
            "sentences": len(entries),
            "domains": dict(collections.Counter(e["domain"] for e in entries)),
            "stressors": dict(collections.Counter(
                s for e in entries for s in e["stressors"])),
        },
        "conditions": [(c, config.CONDITIONS[c]["label"]) for c in config.CONDITIONS],
        "real": {lang: realdata.describe(recs)
                 for lang, recs in real_records.items() if recs},
    }


def _build_and_write(out_dir: Path, meta: dict, args: argparse.Namespace,
                     dataset_info: dict, caps: dict) -> dict:
    """Aggregate every row on disk, then write the dashboard, the paper and the PDF.

    Always writes the report, even with no rows at all: the framework is a deliverable in
    its own right, and `provenance.py` marks every unmeasured slot rather than letting the
    document imply results it does not have.
    """
    from . import paper, provenance, sysmetrics, topdf

    langs = _csv(args.languages, config.DEFAULT_LANGUAGES)
    model_keys = _csv(args.models, config.DEFAULT_MODELS)

    all_rows: list[dict] = []
    per_lang_rows: dict[str, list[dict]] = {}
    for track in ("A", "B"):
        for lang in config.LANGUAGES:
            f = out_dir / f"track{track}" / lang / "results.jsonl"
            rows = _dedupe_latest(_read_rows(f))
            if not rows:
                continue
            per_lang_rows.setdefault(lang, []).extend(rows)
            all_rows.extend(rows)

    prov = provenance.build(all_rows, model_keys=model_keys, langs=langs,
                            run_id=meta.get("run_id"))
    all_ev = report.build_all(all_rows, model_keys)

    # Triage dashboard, per language plus an index — only where there is data.
    aggs = {}
    for lang, rows in per_lang_rows.items():
        aggs[lang] = report.write_report(rows, out_dir / lang, meta, lang=lang)
    if aggs:
        report.write_index(aggs, out_dir, meta)

    env = sysmetrics.environment() if all_rows else {}
    html_path = paper.write(all_ev, prov, out_dir, meta, rows=all_rows,
                            dataset_info=dataset_info, env=env, caps=caps)
    print(f"\n  Report source: {html_path}")
    print(f"  Status: {prov['headline']}")

    if args.pdf:
        try:
            pdf = topdf.html_to_pdf(html_path, out_dir / "ARTPARK-ASR-Evaluation.pdf")
            pages = topdf.page_count(pdf)
            print(f"  PDF: {pdf}" + (f" ({pages} pages)" if pages else ""))
        except topdf.PdfError as exc:
            print(f"  [WARN] PDF conversion failed: {exc}", file=sys.stderr)

    _print_summary(all_ev, prov)
    return all_ev


def _print_summary(all_ev: dict, prov: dict) -> None:
    from . import provenance

    print("\n-- Summary ----------------------------------------------")
    print(f"  {prov['headline']}")
    valid = prov["counts"]["MEASURED"] + prov["counts"]["NOT_RUN"]
    print(f"  Measured {prov['counts']['MEASURED']} of {valid} valid combinations "
          f"({prov['utterances_measured']:,} utterances); "
          f"{prov['counts']['NOT_APPLICABLE']} not applicable")

    per = all_ev.get("per_model") or {}
    if not per:
        print("  No model produced scored rows, so no metrics are reported.")
        for reason in provenance.blocking_reasons(prov):
            print(f"    - {reason}")
        return

    for key, ev in per.items():
        o, score = ev["overall"], ev["score"]
        print(f"\n  {config.model_cfg(key)['label']}")
        print(f"    WER {o.get('mean_wer')}  CER {o.get('mean_cer')}  n={ev['scored']}")
        for lang, block in (ev.get("languages") or {}).items():
            print(f"      {config.lang_name(lang):<10} WER {block.get('mean_wer')}  "
                  f"n={block.get('n')}")
        print(f"    Readiness {score['total']:.0f}/100 - {score['recommendation']}")

    findings = all_ev.get("findings") or []
    if findings:
        print(f"\n  Findings ({len(findings)}):")
        for f in findings:
            if f["severity"] in ("High", "Medium"):
                shared = " [shared]" if f.get("shared") else ""
                print(f"    ! {f['id']} [{f['severity']}]{shared} {f['finding']}")


def rescore(out_dir: Path, args: argparse.Namespace) -> int:
    """Recompute per-utterance metrics for rows already on disk, then rebuild the report.

    Inference is by far the expensive part of a run — on CPU, hours of it — and the stored
    rows already hold the reference and every model's transcript. So when the *metric*
    changes, re-deriving beats re-transcribing: the audio and the transcripts are
    unchanged, only the arithmetic over them is.

    This exists because two normalisation defects were found after a completed run
    (annotation echoed by a model that was fine-tuned on it, and Odia nukta letters that
    NFC leaves distinct). Both changed every WER in the run and neither needed the GPU.

    The transcripts themselves are never touched — only the derived metrics — so this
    cannot launder a bad run into a good one.
    """
    from . import metrics

    out_dir = Path(out_dir)
    if not out_dir.exists():
        print(f"{out_dir} does not exist", file=sys.stderr)
        return 1

    total = changed = 0
    for track in ("A", "B"):
        for lang in config.LANGUAGES:
            path = out_dir / f"track{track}" / lang / "results.jsonl"
            if not path.exists():
                continue
            rows = _read_rows(path)
            for row in rows:
                if "error" in row:
                    continue
                reference = row.get("reference") or ""
                for entry in (row.get("models") or {}).values():
                    fields = ("wer", "cer", "word_accuracy", "exact_match",
                              "script_accuracy", "unk_rate")
                    before = {f: entry.get(f) for f in fields}
                    entry.update(metrics.score_pair(reference, entry.get("text") or "",
                                                    row.get("language")))
                    total += 1
                    # Compare every metric, not just WER: a script-accuracy-only change
                    # still moves the readiness score, and reporting "0 changed" while the
                    # verdict moved would be the tool lying about its own effect.
                    if any(before[f] != entry.get(f) for f in fields):
                        changed += 1
            with open(path, "w", encoding="utf-8") as fh:
                for row in rows:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"  rescored {len(rows):4d} rows in track{track}/{lang}")

    print(f"  {changed} of {total} model results changed")
    return report_only(out_dir, args)


def report_only(out_dir: Path, args: argparse.Namespace) -> int:
    out_dir = Path(out_dir)
    if not out_dir.exists():
        print(f"{out_dir} does not exist", file=sys.stderr)
        return 1
    langs = _csv(args.languages, config.DEFAULT_LANGUAGES)
    meta = _meta(args, out_dir.name, regenerated=True)
    dataset_info = _dataset_info(langs, {})
    # Reuse the last capability probe rather than reporting the questions as unanswered:
    # re-rendering must not lose facts that cost a multi-GB model load to establish.
    _build_and_write(out_dir, meta, args, dataset_info, caps=load_capabilities())
    return 0


def run(args: argparse.Namespace) -> int:
    langs = _csv(args.languages, config.DEFAULT_LANGUAGES)
    try:
        for lang in langs:
            config.lang_cfg(lang)
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2

    conditions = _csv(args.conditions, config.DEFAULT_CONDITIONS)
    unknown = [c for c in conditions if c not in config.CONDITIONS]
    if unknown:
        print(f"Unknown condition(s) {', '.join(unknown)}. Available: "
              f"{', '.join(config.CONDITIONS)}", file=sys.stderr)
        return 2

    decoders = _csv(args.decoders, config.DEFAULT_DECODERS)
    requested_models = _csv(args.models, config.DEFAULT_MODELS)
    out_dir = Path(args.out_dir) if args.out_dir else config.RUNS_DIR / _timestamp()
    if args.resume and not out_dir.exists():
        print(f"--resume given but {out_dir} does not exist.", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    do_a = args.track in ("a", "both")
    do_b = args.track in ("b", "both")

    print(f"Run dir: {out_dir}")
    print("Subjects: " + ", ".join(config.model_cfg(k)["label"]
                                   for k in requested_models))
    print(f"Track {args.track} | languages {', '.join(langs)} | "
          f"decoders {', '.join(decoders)}")
    if do_a:
        print(f"Conditions: {', '.join(conditions)}")

    print("Loading models (first run downloads several GB) ...")
    devices = pipeline.prewarm(requested_models, langs, need_synthesis=do_a)
    print("  " + " · ".join(f"{k} on {v.upper()}" for k, v in devices.items()))

    caps = {}
    for key in requested_models:
        try:
            caps[key] = _capabilities(key)
        except Exception as exc:  # noqa: BLE001 - a probe failure must not stop the run
            print(f"  [WARN] could not probe {config.model_cfg(key)['label']}: {exc}",
                  file=sys.stderr)
    for key, c in caps.items():
        if c.get("decoder_selectable") is False and c.get("decoder_note"):
            print(f"  [note] {config.model_cfg(key)['label']}: {c['decoder_note']}")

    try:
        from tqdm import tqdm
    except ImportError:
        tqdm = None

    real_records: dict[str, list[dict]] = {}

    for lang in langs:
        # ── Track A ──────────────────────────────────────────────────────────
        models = config.models_for(lang, requested_models)
        skipped = [k for k in requested_models if k not in models]
        if skipped:
            print(f"\n  [skip] {config.lang_name(lang)}: "
                  + ", ".join(config.model_cfg(k)["label"] for k in skipped)
                  + " not published for this language")
        if not models:
            print(f"  No requested model serves {config.lang_name(lang)}; skipping.")
            continue

        if do_a:
            lang_dir = out_dir / "trackA" / lang
            lang_dir.mkdir(parents=True, exist_ok=True)
            results_file = lang_dir / "results.jsonl"
            records = dataset.sample(args.n, seed=args.seed, language=lang,
                                     domains=_csv(args.domains, []) or None)
            jobs = [(rec, cond) for cond in conditions for rec in records]
            done = _load_done_ids(results_file) if args.resume else set()
            todo = [(r, c) for r, c in jobs if (r["id"], c) not in done]

            print(f"\n── {config.lang_name(lang)} · Track A "
                  f"{'─' * max(0, 30 - len(config.lang_name(lang)))}")
            print(f"  {len(records)} sentences x {len(conditions)} condition(s) = "
                  f"{len(jobs)} jobs; {len(todo)} to process")

            def _proc_a(job, _lang=lang, _dir=lang_dir, _models=models,
                        _records=records):
                rec, cond = job
                try:
                    return pipeline.run_one_controlled(
                        rec, _lang, _dir / "audio", _models,
                        decoders=decoders, condition=cond,
                        # Only the overlay condition needs a second utterance, and
                        # producing one costs a translation — so do not pay for it on
                        # every row.
                        interrupter_text=(
                            _interrupter_for(rec, _records, _lang)
                            if config.CONDITIONS[cond]["kind"] == "overlay" else None))
                except Exception as exc:  # noqa: BLE001
                    return {"id": rec["id"], "track": "A", "condition": cond,
                            "language": _lang, "english": rec["english"],
                            "categories": rec.get("categories", []),
                            "domain": rec.get("domain"),
                            "stressors": rec.get("stressors", []),
                            "error": f"{type(exc).__name__}: {exc}"}

            _fan_out(_proc_a, todo, results_file, args.workers,
                     tqdm, f"{lang}/A")

        # ── Track B ──────────────────────────────────────────────────────────
        if do_b:
            from . import realdata

            lang_dir = out_dir / "trackB" / lang
            lang_dir.mkdir(parents=True, exist_ok=True)
            results_file = lang_dir / "results.jsonl"
            try:
                recs = realdata.sample_real(lang, n=args.real_n, seed=args.seed)
            except realdata.RealDataError as exc:
                print(f"\n  [WARN] Track B unavailable for {lang}: {exc}",
                      file=sys.stderr)
                recs = []
            real_records[lang] = recs

            if recs:
                done = _load_done_ids(results_file) if args.resume else set()
                todo = [r for r in recs if (r["id"], "real") not in done]
                print(f"\n── {config.lang_name(lang)} · Track B "
                      f"{'─' * max(0, 30 - len(config.lang_name(lang)))}")
                print(f"  {len(recs)} real utterances; {len(todo)} to process")

                def _proc_b(rec, _lang=lang, _models=models):
                    try:
                        return pipeline.run_one_real(rec, _lang, _models,
                                                     decoders=decoders)
                    except Exception as exc:  # noqa: BLE001
                        return {"id": rec["id"], "track": "B", "condition": "real",
                                "language": _lang,
                                "error": f"{type(exc).__name__}: {exc}"}

                _fan_out(_proc_b, todo, results_file, args.workers, tqdm, f"{lang}/B")

    meta = _meta(args, out_dir.name, n_requested=args.n,
                 conditions=conditions, languages=langs, models=requested_models)
    dataset_info = _dataset_info(langs, real_records)
    _build_and_write(out_dir, meta, args, dataset_info,
                     caps.get(requested_models[0], {}) if requested_models else {})

    if args.open_report:
        import webbrowser
        target = out_dir / "ARTPARK-ASR-Evaluation.pdf"
        if not target.exists():
            target = out_dir / "paper.html"
        webbrowser.open(target.resolve().as_uri())
    return 0


def _fan_out(fn, todo, results_file: Path, workers: int, tqdm, desc: str) -> None:
    """Run ``fn`` over ``todo``, appending each result as it completes."""
    if not todo:
        return
    progress = tqdm(total=len(todo), desc=desc, unit="utt") if tqdm else None
    write_lock = threading.Lock()
    with results_file.open("a", encoding="utf-8") as fh:
        if workers <= 1:
            for item in todo:
                fh.write(json.dumps(fn(item), ensure_ascii=False) + "\n")
                fh.flush()
                if progress:
                    progress.update(1)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(fn, item) for item in todo]
                for fut in as_completed(futures):
                    with write_lock:
                        fh.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
                        fh.flush()
                    if progress:
                        progress.update(1)
    if progress:
        progress.close()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="benchmark.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--track", default="both", choices=["a", "b", "both"],
                   help="a = controlled synthetic, b = real Vaani audio (default both)")
    p.add_argument("--languages", default=None,
                   help=f"comma list (default {','.join(config.DEFAULT_LANGUAGES)})")
    p.add_argument("--models", default=None,
                   help="comma list of models (default the three ARTPARK subjects: "
                        + ",".join(config.DEFAULT_MODELS) + ")")
    p.add_argument("--decoders", default=None,
                   help=f"comma list (default {','.join(config.DEFAULT_DECODERS)}); "
                        "unavailable decoders are skipped with a note")
    p.add_argument("--conditions", default=None,
                   help=f"Track A acoustic conditions (default "
                        f"{','.join(config.DEFAULT_CONDITIONS)}; available "
                        f"{','.join(config.CONDITIONS)})")
    p.add_argument("--domains", default=None,
                   help=f"restrict Track A to these domains ({','.join(config.DOMAINS)})")
    p.add_argument("--n", type=int, default=config.DEFAULT_N,
                   help=f"Track A sentences per language (default {config.DEFAULT_N})")
    p.add_argument("--real-n", type=int, default=config.DEFAULT_REAL_N,
                   help=f"Track B utterances per language (default "
                        f"{config.DEFAULT_REAL_N})")
    p.add_argument("--out-dir", default=None, help="run directory (default runs/<ts>)")
    p.add_argument("--resume", action="store_true",
                   help="skip already-scored (id, condition) pairs; failures are retried")
    p.add_argument("--seed", type=int, default=config.SAMPLE_SEED)
    p.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS,
                   help=f"concurrent utterances (default {config.DEFAULT_WORKERS}); "
                        "local inference stays serialized on the device")
    p.add_argument("--pdf", action="store_true", help="render the PDF deliverable")
    p.add_argument("--open", dest="open_report", action="store_true",
                   help="open the report when done")
    p.add_argument("--check-apis", action="store_true",
                   help="load the model, probe capabilities, ping services, exit")
    p.add_argument("--rescore", action="store_true",
                   help="recompute metrics for rows already on disk, then rebuild the "
                        "report (no inference; use after a metric or normaliser fix)")
    p.add_argument("--report-only", action="store_true",
                   help="rebuild reports from an existing --out-dir (no inference)")
    return p


def _force_utf8_stdout() -> None:
    """Windows consoles default to cp1252 and crash on Indic scripts."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _force_utf8_stdout()
    args = build_parser().parse_args(argv)
    if args.check_apis:
        return check_apis(args)
    if args.rescore:
        if not args.out_dir:
            print("--rescore requires --out-dir", file=sys.stderr)
            return 1
        return rescore(Path(args.out_dir), args)
    if args.report_only:
        if not args.out_dir:
            print("--report-only requires --out-dir", file=sys.stderr)
            return 1
        return report_only(Path(args.out_dir), args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

"""
Benchmark CLI.

    python -m benchmark.run --check-apis          # liveness ping for all 4 services
    python -m benchmark.run --n 3                  # quick smoke run
    python -m benchmark.run --n 100                # standard run
    python -m benchmark.run --out-dir runs/foo --resume   # continue an interrupted run

Writes runs/<timestamp>/ → audio/*.wav (kept), results.jsonl, report.json, report.html.
Each sentence is scored independently; a failure on one is logged and the run continues.
"""

import argparse
import json
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from . import config, dataset, pipeline, report


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def check_apis() -> int:
    """Ping Sarvam translate/TTS/STT and OpenAI once. Return process exit code."""
    from . import judge, sarvam

    ok = True

    def line(name, fn):
        nonlocal ok
        try:
            detail = fn()
            print(f"  [OK]   {name}: {detail}")
        except Exception as exc:  # noqa: BLE001 — surface any failure to the user
            ok = False
            print(f"  [FAIL] {name}: {type(exc).__name__}: {exc}")

    print("Checking APIs...")
    if not config.has_sarvam_key():
        print("  [FAIL] SARVAM_API_KEY missing in backend/.env")
        ok = False
    if not config.has_openai_key():
        print("  [FAIL] OPENAI_API_KEY missing in backend/.env")
        ok = False
    if not ok:
        return 1

    te_holder = {}

    def _translate():
        te_holder["te"] = sarvam.translate("Hello, how are you?")
        return f"en→te = {te_holder['te'][:40]!r}"

    def _tts():
        wav = sarvam.tts(te_holder.get("te") or "నమస్కారం")
        te_holder["wav"] = wav
        return f"{len(wav)} bytes of WAV"

    def _stt():
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(te_holder["wav"])
            tmp = fh.name
        try:
            txt = sarvam.stt(tmp)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return f"transcript = {txt[:40]!r}"

    def _openai():
        v = judge.judge("Hello.", "నమస్కారం.", "Hello.", "Hi.")
        return f"nemo_score={v['nemo_score']}"

    line("Sarvam translate", _translate)
    line("Sarvam TTS", _tts)
    line("Sarvam STT", _stt)
    line("OpenAI judge", _openai)
    print("All good." if ok else "One or more checks failed.")
    return 0 if ok else 1


def _load_done_ids(results_file: Path) -> set[int]:
    done: set[int] = set()
    if results_file.exists():
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln:
                try:
                    done.add(json.loads(ln)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def report_only(out_dir: Path) -> int:
    """Rebuild report.json + report.html from an existing results.jsonl — no API spend."""
    results_file = out_dir / "results.jsonl"
    if not results_file.exists():
        print(f"No results.jsonl in {out_dir}", file=sys.stderr)
        return 1
    results = [json.loads(ln) for ln in results_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    meta = {"run_id": out_dir.name, "translate_engine": "Sarvam Translate (Mayura)",
            "judge": any(r.get("judge") for r in results if "error" not in r),
            "n_scored": len([r for r in results if "error" not in r]), "regenerated": True}
    report.write_report(results, out_dir, meta)
    print(f"Regenerated report: {out_dir / 'report.html'}")
    return 0


def run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir) if args.out_dir else config.RUNS_DIR / _timestamp()
    if args.resume and not out_dir.exists():
        print(f"--resume given but {out_dir} does not exist.", file=sys.stderr)
        return 1
    audio_dir = out_dir / "audio"
    results_file = out_dir / "results.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)

    categories = (
        [c.strip() for c in args.categories.split(",") if c.strip()]
        if args.categories else None
    )
    records = dataset.sample(args.n, source_url=args.source_url,
                             seed=args.seed, categories=categories)

    done = _load_done_ids(results_file) if args.resume else set()
    todo = [r for r in records if r["id"] not in done]
    print(f"Run dir: {out_dir}")
    print(f"Sampled {len(records)} sentences; {len(todo)} to process "
          f"({len(done)} already done).")

    # Load the model once so worker threads don't stampede the lazy loader.
    if todo:
        print("Pre-warming NeMo model ...")
        device = pipeline.prewarm_model()
        print(f"Model ready on {device.upper()}. Processing with {args.workers} worker(s).")

    use_judge = not args.no_judge

    def _process(rec: dict) -> dict:
        try:
            return pipeline.run_one(rec, audio_dir, use_llm_judge=use_judge)
        except Exception as exc:  # noqa: BLE001 — log and continue the run
            return {
                "id": rec["id"], "english": rec["english"],
                "categories": rec["categories"],
                "error": f"{type(exc).__name__}: {exc}",
            }

    try:
        from tqdm import tqdm
        progress = tqdm(total=len(todo), desc="benchmark", unit="sent")
    except ImportError:
        progress = None

    write_lock = threading.Lock()
    with results_file.open("a", encoding="utf-8") as fh:
        if args.workers <= 1:
            for rec in todo:
                result = _process(rec)
                fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                fh.flush()
                if progress:
                    progress.update(1)
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = {pool.submit(_process, rec): rec for rec in todo}
                for fut in as_completed(futures):
                    result = fut.result()
                    with write_lock:
                        fh.write(json.dumps(result, ensure_ascii=False) + "\n")
                        fh.flush()
                    if progress:
                        progress.update(1)
    if progress:
        progress.close()

    # Read the full ledger (including any prior resumed rows) and build the report.
    all_results = [
        json.loads(ln) for ln in results_file.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    meta = {
        "run_id": out_dir.name,
        "n_requested": args.n,
        "n_scored": len([r for r in all_results if "error" not in r]),
        "translate_engine": "Sarvam Translate (Mayura)",
        "judge": use_judge,
        "categories_filter": categories,
        "created": _timestamp(),
    }
    agg = report.write_report(all_results, out_dir, meta)

    print("\n── Summary ─────────────────────────────────────────────")
    print(f"  Scored: {agg['succeeded']}/{agg['total']}  (errored: {agg['errored']})")
    print(f"  NeMo   mean WER {agg['nemo']['mean_wer']}  CER {agg['nemo']['mean_cer']}"
          f"  judge {agg['nemo']['mean_score']}")
    print(f"  Sarvam mean WER {agg['sarvam']['mean_wer']}  CER {agg['sarvam']['mean_cer']}"
          f"  judge {agg['sarvam']['mean_score']}")
    print(f"  Head-to-head WER: NeMo {agg['head_to_head']['nemo_wins']} / "
          f"Sarvam {agg['head_to_head']['sarvam_wins']} / ties {agg['head_to_head']['ties']}")
    report_path = out_dir / "report.html"
    print(f"\n  Report: {report_path}")

    if args.open_report:
        import webbrowser
        webbrowser.open(report_path.resolve().as_uri())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="benchmark.run", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=config.DEFAULT_N,
                   help=f"number of sentences (default {config.DEFAULT_N})")
    p.add_argument("--categories", default=None,
                   help="comma list to restrict sampling (e.g. has_number,question)")
    p.add_argument("--source-url", default=None,
                   help="optional public raw-text URL to append sentences from")
    p.add_argument("--out-dir", default=None, help="run directory (default runs/<timestamp>)")
    p.add_argument("--resume", action="store_true", help="skip sentences already in results.jsonl")
    p.add_argument("--no-judge", action="store_true", help="skip the GPT-4o semantic judge")
    p.add_argument("--seed", type=int, default=config.SAMPLE_SEED, help="sampling seed")
    p.add_argument("--workers", type=int, default=config.DEFAULT_WORKERS,
                   help=f"concurrent sentences in flight (default {config.DEFAULT_WORKERS}); "
                        "the GPU transcribe stays serialized")
    p.add_argument("--open", dest="open_report", action="store_true",
                   help="open report.html in the browser when done")
    p.add_argument("--check-apis", action="store_true",
                   help="ping all services once and exit")
    p.add_argument("--report-only", action="store_true",
                   help="rebuild report from an existing --out-dir results.jsonl (no API spend)")
    return p


def _force_utf8_stdout() -> None:
    """Windows consoles default to cp1252 and crash on Telugu / arrows in output."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv=None) -> int:
    _force_utf8_stdout()
    args = build_parser().parse_args(argv)
    if args.check_apis:
        return check_apis()
    if args.report_only:
        if not args.out_dir:
            print("--report-only requires --out-dir", file=sys.stderr)
            return 1
        return report_only(Path(args.out_dir))
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

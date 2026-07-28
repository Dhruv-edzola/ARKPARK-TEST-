# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A local, two-phase Telugu Speech AI demo. **Phase 1 — the app:** record or upload Telugu audio → NeMo ASR (`ARTPARK-IISc/Vaani-FastConformer-Telugu`, referred to as "Neo" in the benchmark) produces a Telugu transcript → a single GPT-4o call translates it to English *and* answers any question in it. **Phase 2 — the benchmark (`backend/benchmark/`, built):** a CLI harness that scores Neo's ASR against **Sarvam** (Saaras STT) on synthetic Telugu speech, and emits an interactive HTML/JSON gap-analysis report. (Earlier docs said "Bhashini" — the implementation uses Sarvam.)

## Running the app

The backend and frontend run as **two separate long-lived processes**. Start each in its own terminal and leave it open — do **not** start them as Claude Code background tasks (they die at session boundaries and their sockets collide with the user's own instances, which surfaces as `Failed to fetch` or `WinError 10013`).

```powershell
# Terminal 1 — Backend (port 8001)
cd backend
python -m uvicorn main:app --reload --port 8001

# Terminal 2 — Frontend (port 3000)
cd frontend
npm run dev
```

Open http://localhost:3000. First model load takes ~12s (loads from local `.nemo`).

First-time environment setup is `.\setup_env.ps1` (pip installs + ffmpeg via winget + `npm install`). Secrets live in `backend/.env` (copy from `backend/.env.example`).

The **app** has no test suite — verify changes by hitting the running API:
```powershell
curl http://localhost:8001/health
curl -F "file=@some.wav" http://localhost:8001/transcribe   # returns 400 "empty transcript" on non-speech audio — that's expected
```
Frontend type-checking: `cd frontend; npx tsc --noEmit`.

The **benchmark** has offline unit tests (`backend/benchmark/tests/`, pytest — `testpaths` is set in `backend/pytest.ini`). Run from `backend/`:
```powershell
cd backend
python -m pytest                       # offline unit tests only (mocked APIs; no keys, no GPU)
python -m pytest -m "not live"         # same, explicit
python -m pytest -m live               # end-to-end; hits real Sarvam + OpenAI, needs keys in .env
python -m pytest benchmark/tests/test_metrics.py::test_wer_perfect   # a single test
```
The offline suite deliberately avoids importing torch/nemo/openai (config/dataset/metrics stay import-light), so it runs instantly. Only `-m live` spends money or touches the model.

## Running the benchmark (Phase 2)

A one-shot CLI, unlike the long-lived servers — safe to run and let finish (it terminates on its own). Run from `backend/`:
```powershell
cd backend
python -m benchmark.run --check-apis          # ping Sarvam translate/TTS/STT + OpenAI once
python -m benchmark.run --n 3                  # quick smoke run
python -m benchmark.run                        # standard run (DEFAULT_N in config.py)
python -m benchmark.run --n 50 --resume        # continue an interrupted run (skips done ids)
python -m benchmark.run --report-only --out-dir runs/<ts>   # rebuild report, no API spend
```
Each run writes `benchmark/runs/<timestamp>/` → `audio/*.wav`, `results.jsonl` (one JSON row per sentence, appended + flushed as it goes), `report.json`, `report.html`. A per-sentence failure is logged as an `error` row and the run continues. `--report-only` rebuilds the HTML/JSON from an existing `results.jsonl` with no GPU or API spend — the way to iterate on `report.py` (renders defensively over old runs that lack newer judge fields).

**Larger / GPU runs go on Colab, not this laptop** (see the `ASR_DEVICE=cpu` constraint below). `backend/benchmark/colab_run.ipynb` runs the full corpus on a Colab GPU: reads `OPENAI_API_KEY` / `SARVAM_API_KEY` / `HF_TOKEN` from Colab Secrets, writes a transient `backend/.env` with `ASR_DEVICE=cuda`, loads Neo from the gated HF repo, and zips the run folder for download. The seed corpus is **116 unique sentences**, so that is the effective max N without adding sentences or using `--source-url`.

## Architecture

Request flow — the frontend opens a WebSocket *before* POSTing so it doesn't miss early stage events:

```
Browser (frontend/src/app/page.tsx — client-side state machine: idle→processing→done)
  ├── WS   /ws/status/{job_id}   ← preprocessing → transcribing → translating → done
  └── POST /transcribe (multipart)
         ↓
FastAPI (backend/main.py)
  audio_utils.validate_audio_file  → temp file
  model.preprocess_audio           → 16 kHz mono WAV (torchaudio; pydub+ffmpeg for mp3/webm/etc.)
  model.transcribe                 → NeMo ASR (GPU) → Telugu text + confidence
  llm.translate_and_answer         → GPT-4o JSON mode → { english_translation, answer }
```

Heavy work (preprocess, ASR, GPT call) runs in a threadpool via `run_in_executor` so the event loop stays free. Stage updates flow through an in-process `asyncio.Queue` keyed by `job_id` (`_job_queues` in `main.py`); the POST handler pushes updates that the WS handler drains, ending on a `None` sentinel. This is single-process only — there is no shared broker.

`backend/schemas.py` is the contract: `TranscribeResponse` and `StatusUpdate` there must stay in sync with the mirrored TypeScript interfaces in `frontend/src/app/types.ts`.

### Benchmark architecture (`backend/benchmark/`)

Per sentence, `pipeline.run_one` does a full round-trip that isolates ASR quality: English → Sarvam Translate (this Telugu *is* the reference/ground truth) → Sarvam TTS (synth WAV, kept on disk) → transcribed by **both** Neo (our `model.transcribe`) and Sarvam STT → both Telugu transcripts run through the **same** `llm.translate_and_answer` so the English comparison differs only by ASR. Then `metrics.score_pair` (WER/CER via jiwer, Telugu-normalized) and an optional GPT-4o `judge` score each. The judge returns **per-model** data: `nemo_score`/`sarvam_score` (0–100 meaning preservation), `nemo_failure_category`/`sarvam_failure_category` (from `config.FAILURE_CATEGORIES`), `nemo_note`/`sarvam_note` (a concrete phrase naming each model's specific error), and an overall `explanation`. `judge.py` returns empty notes / `"none"` when a model is correct, so old runs without these fields still render.

- `config.py` — loads `backend/.env`, defines Sarvam/OpenAI endpoints, `DEFAULT_N`/`DEFAULT_WORKERS`, `MEANING_THRESHOLD` (judge score at/above which a transcript "preserved the meaning"), and the difficulty-category taxonomy. Deliberately import-light (no torch/nemo/openai).
- `dataset.py` — deterministic (seeded) stratified sampling from `data/seed_sentences.json`, tagged by heuristic difficulty categories.
- `run.py` — CLI + ThreadPoolExecutor fan-out over sentences; resume via `results.jsonl` ids.
- `report.py` — `aggregate()` computes the summary (WER/CER, meaning-preserving rate, number/entity accuracy, per-category robustness incl. within-category win counts) with **no extra API calls** — all derived from `results.jsonl`. `render_html()` renders a self-contained, light editorial dashboard (inline CSS/SVG/vanilla-JS, opens offline; theme-aware via `prefers-color-scheme` + `data-theme`). Its thesis: separate *genuine meaning loss* from *Telugu surface-form measurement noise* (spacing/ZWNJ, digit-vs-word). Four sections: **01 Verdict** (KPI tiles with Neo-vs-Sarvam deltas), **02 Meaning vs surface**, **03 Category robustness** (charts + table), **04** a side-by-side error table (reference vs each model's transcript, word-diffed, with back-translated English and the judge's reason). Palette is Neo=teal / Sarvam=warm-orange (validated colorblind-safe). The big f-string keeps the CSS (`_CSS`) and table JS (`_TABLE_JS`, a raw string) as separate module-level constants to avoid brace-escaping bugs; `write_report` reuses the app's `model`/`llm`/`audio_utils` lazily so offline tests stay fast.

## Critical, non-obvious constraints

- **The model is a lazy singleton** (`model.get_model()`, thread-locked). It resolves in this order: `MODEL_PATH` env var if the file exists → otherwise `ASRModel.from_pretrained` from HuggingFace. The repo is gated (`gated: auto`), so the HF path needs `HF_TOKEN`. Current setup uses the local `.nemo` at `models/` via `MODEL_PATH`, so no token is needed at runtime.

- **Two Windows-specific fixes in `model.py` — do not remove:**
  - `os.environ.setdefault("HF_HUB_DISABLE_XET", "1")` at the top (before any HF import) — `hf_xet`'s temp `manifest.json` triggers `WinError 32` on cleanup.
  - `_disable_cuda_graph_decoder()` after load — this TDT/RNNT model's CUDA-graph decoder fails with `CUDA error: invalid argument` during graph capture on Windows. Without it, `transcribe` crashes (the crash is masked as a `WinError 32` on temp cleanup — the CUDA error is the real cause).

- **`.env` is read once at uvicorn startup.** `--reload` only restarts on `.py` changes, and the OpenAI client is a cached module singleton (`llm._get_client()`). After editing `.env` (API key, `MODEL_PATH`, port) you must fully **stop and restart** the backend — a stale key shows as a `401` with the *old* key value.

- **Audio is hard-trimmed to 120s** before ASR (`_MAX_DURATION_SEC`). No chunking — FastConformer handles 2 min in one GPU pass on a 16 GB card.

- **Accepted upload formats** are defined in `audio_utils.ALLOWED_EXTENSIONS`; the same set must appear in `model.preprocess_audio`'s pydub-decode branch. Browser mic recordings arrive as `.webm`, so both lists include it.

- **Ports:** backend is on **8001** (not 8000 — an orphaned socket claimed 8000). The frontend's backend URL is hardcoded as `BACKEND` in `page.tsx` and must match `BACKEND_PORT` in `.env` plus the `--port` flag.

- **`ASR_DEVICE=cpu` in `.env` prevents a hard system crash.** Running the FastConformer model on CUDA can spike GPU power draw enough to hard-reboot/freeze this laptop (marginal PSU/cooling). `model.py` auto-detects CUDA when `ASR_DEVICE` is unset, so the `.env` **must** set `ASR_DEVICE=cpu` (with `ASR_CPU_THREADS` to cap cores). Only switch back to `cuda` if the machine's power/cooling is confirmed stable. CPU is slower but stable.

- **The benchmark reads `.env` fresh every invocation** (`config.py` calls `load_dotenv` at import), unlike the long-lived server which reads it once at startup. So `.env` edits take effect on the next `python -m benchmark.run` with no restart.

- **Benchmark concurrency:** `--workers N` overlaps the network/CPU stages, but Neo's GPU `transcribe` is serialized behind `pipeline._GPU_LOCK` (the shared NeMo model isn't concurrency-safe). On CPU inference, extra workers mostly just multiply peak RAM for little gain — the default is 1. `prewarm_model()` returns the model's *actual* device for an honest startup label.

- **The benchmark structurally favors Sarvam** — it produced both the reference translation and the synthesized voice, then transcribes its own voice (matching numeral format inflates its WER edge on number sentences). The report bakes in this caveat (`report.CAVEAT`); read the Neo-vs-Sarvam gap as indicative, not a verdict. Neo's ASR confidence score is always 0 (score-normalization bug); `aggregate()` still computes the (empty) `scatter`/`confidence_dead` fields for backward compat, but `render_html` no longer renders a confidence chart — the meaning-vs-surface and category views replaced it.

- **The seed corpus (`data/seed_sentences.json`) is 116 unique sentences.** `dataset.sample()` dedupes, so requesting `--n` above 116 without `--source-url` just returns 116. For a bigger GPU run than the laptop can do, use `backend/benchmark/colab_run.ipynb`.

## Frontend specifics

Next.js **16** with Tailwind **v4** — the API differs from older versions. See `frontend/AGENTS.md`: read the relevant guide under `frontend/node_modules/next/dist/docs/` before writing frontend code rather than relying on prior Next.js knowledge. Interactive components use `"use client"`; the dark UI is driven by CSS variables in `globals.css` with inline `style={{ color: "var(--...)" }}`, not utility color classes.

## Org policy

Every AI-assisted change to this repo requires human review before merge, and generated code must pass the same CI/CD as hand-written code. Tag AI-assisted commits in PR descriptions. Never put real secrets in code or commits — `backend/.env` is gitignored; use `backend/.env.example` as the template.

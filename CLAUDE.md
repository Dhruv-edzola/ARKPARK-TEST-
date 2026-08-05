# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A local Indic Speech AI demo plus a multi-subject ASR evaluation harness.

**Phase 1 — the app:** record or upload Telugu audio → NeMo ASR (`ARTPARK-IISc/Vaani-FastConformer-Telugu`) produces a Telugu transcript → a single GPT-4o call translates it to English *and* answers any question in it. Telugu only, unchanged. **The app's Telugu scope is independent of the evaluation's** — the evaluation dropped Telugu; the app did not.

**Phase 2/3 — the evaluation (`backend/benchmark/`, built):** a CLI harness whose deliverable is a **PDF engineering evaluation and feedback report on three of ARTPARK's own ASR models**, written to be handed to the ARTPARK / IISc team who built them. Languages are **Odia and Assamese**. It ends in evidence-backed developer feedback (§15, *Recommendations for ARTPARK*) rather than a leaderboard.

| Key | Repo | Architecture | Access | Languages |
|---|---|---|---|---|
| `sravaani` | `ARTPARK-IISc/SraVaani-1.0` | 430M FastConformer, hybrid TDT-CTC, TorchScript | gated | Odia, Assamese |
| `vaani_odia` | `ARTPARK-IISc/Vaani-FastConformer-Odia` | `EncDecRNNTBPEModel`, NeMo `.nemo` | gated | Odia |
| `whisper_odia` | `ARTPARK-IISc/whisper-large-v3-vaani-odia` | Whisper large-v3 fine-tune, 2B | **public** | Odia |

Odia is the only language all three share, so cross-model observations live there; Assamese exercises the multilingual model alone. `config.models_for()` filters a model out of a language it cannot serve, so the sparse matrix needs no special-casing.

**It is neither a vendor comparison nor a contest between the three.** `IndicConformer` and `Sarvam Saaras` remain in the registry but are off by default and unused by the report — adding a comparator is a deliberate `--models` act. And §11 frames differences as *which situation each model suits* (multilingual / Odia-only / edge / real-time / cloud), never as a ranking table. §13 scores each model separately and does not order them.

The evaluation deliberately does **not** share the app's model or LLM path: it has its own `sravaani.py`, `whisper.py`, `asr.py`, `tts.py` and `indictrans2.py`, and only borrows `model.preprocess_audio` and `audio_utils.make_temp_path`. Changing the evaluation cannot break the app.

Naming history, which is otherwise confusing:
- Earlier docs said "Bhashini"; that work used Sarvam.
- Earlier docs called the model under test "Neo" (`Vaani-FastConformer-Telugu`), then briefly `IndicConformer`, then `SraVaani-1.0` alone. All superseded by the three subjects above.
- **There is no `Vaani-FastConformer-Multilingual` repository** — see the constraint below. `SraVaani-1.0` *is* ARTPARK's multilingual FastConformer.
- The GPT-4o semantic judge is gone. The evaluation measures WER/CER/BLEU/chrF/script accuracy and confidence calibration, none of which need an LLM — which also removes a cost and a source of sampling variance from a measurement.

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
python -m pytest -m live               # end-to-end; loads the real model, needs HF_TOKEN
python -m pytest benchmark/tests/test_rubric.py -v                    # one file
python -m pytest benchmark/tests/test_metrics.py::test_wer_identical_is_zero   # one test
```
The offline suite (398 tests, ~8s including the import guard's subprocess) deliberately avoids importing torch/transformers/nemo — every analysis module stays import-light and `test_pipeline.py` stubs every model boundary. `test_no_heavy_imports.py` enforces this; keep it passing. `pytest.ini` sets `addopts = -m "not live"` so a bare `pytest` cannot start a multi-GB download now that `HF_TOKEN` is set. The live suite defaults to Odia; add Assamese with `BENCH_LIVE_LANGS=or,as`, narrow models with `BENCH_LIVE_MODELS`.

## Running the evaluation

A one-shot CLI, unlike the long-lived servers. Run from `backend/`:
```powershell
cd backend
python -m benchmark.run --check-apis --languages or     # load all three subjects, PROBE each, exit
python -m benchmark.run --track a --languages or --n 3 --models whisper_odia   # smallest real smoke run (the only ungated subject)
python -m benchmark.run --track both --languages or,as --pdf      # the full evaluation
python -m benchmark.run --resume --out-dir runs/<ts> --pdf         # continue a run
python -m benchmark.run --report-only --out-dir runs/<ts> --pdf    # rebuild, no spend
python -m benchmark.run --rescore --out-dir runs/<ts> --pdf        # re-derive metrics, no inference
```
Flags: `--track a|b|both` · `--languages` · `--models` (default: the three subjects) ·
`--decoders tdt,ctc` · `--conditions` · `--domains` · `--n` (Track A per language) ·
`--real-n` (Track B per language) · `--workers` · `--pdf` · `--open`.

`--check-apis` is the most useful command in the harness. It loads each subject and
**probes what it can actually do** — whether SraVaani's TDT/CTC heads are separately
selectable, whether hypotheses carry a usable confidence, whether `transcribe` takes a
language argument. None of that is documented on the model cards, and all of it changes
what the report is able to claim.

Each run writes:
```
benchmark/runs/<timestamp>/
  ARTPARK-ASR-Evaluation.pdf          the deliverable
  paper.html                          print source for the PDF
  evidence.json                       every number the report cites
  provenance.json                     which (model × language × track) cells were measured
  index.html + <lang>/report.html     interactive triage dashboard
  trackA/<lang>/  results.jsonl · audio/<condition>/*.wav
  trackB/<lang>/  results.jsonl
```
`results.jsonl` is appended and flushed per utterance, so a crash loses nothing.
`--resume` skips already-scored `(id, condition)` pairs and **retries** failures — error
rows carry an id, and the old code counted them as done, which meant a failed utterance
was skipped forever.

**Full runs go on Colab, not this laptop** (see the `ASR_DEVICE=cpu` constraint below; a
three-model run holds SraVaani, a NeMo RNNT checkpoint, a 2B Whisper, IndicTrans2 and
IndicF5 in play). `backend/benchmark/colab_run.ipynb` is the primary execution path:
secrets → `.env` with `ASR_DEVICE=cuda` → offline tests → capability probe → both tracks →
PDF → zip.

The Track A corpus is **65 sentences** (`data/seed_sentences_v3.json`), so that is the
effective maximum `--n`. Track B draws from ARTPARK's official `test` split, which holds
2,959 Odia / 2,461 Assamese utterances.

### Evaluation architecture (`backend/benchmark/`)

Two tracks. Track A **diagnoses** — we author the English source, so domain and content
stressor coverage is guaranteed and acoustic degradation is a controlled variable. Track B
**validates** — real spontaneous field speech with human transcripts, in the domain the
model was actually trained on, and the only source of accent/dialect signal.

```
TRACK A  english source -> indictrans2.to_indic (reference) -> tts.synthesize
         -> augment.apply_condition -> preprocess -> asr.transcribe (per model, per decoder)
         -> metrics + confidence + error taxonomy

TRACK B  Vaani test split -> preprocess -> asr.transcribe (per model, per decoder)
         -> same metrics, same taxonomy   (the human transcript IS the reference)
```

Every row carries its `model` key, so the same rows feed `report.build_all()` →
`rubric.score_all_models()` → one §10/§13 subsection per model, with no second pass over
the audio.

**The two tracks are not the same measurement.** Track A's reference is exact but its text
and voice are synthetic. Track B's is a single human transcript of real speech — authentic,
but subject to transcriber convention with no punctuation guarantee. Track B WER reads
higher even where the model behaves identically. The report says so in §2; do not compare
their absolute values.

- `config.py` — **the authority** on language codes, the model registry, `SUBJECT_KEYS` and
  the per-subject card facts in `SUBJECT_MODELS` (§3 renders these; two of the three cards
  are gated so they are literals, and anything a card does not state is `None` and prints as
  "not stated by ARTPARK"), the condition table, the error taxonomy, `READINESS_WEIGHTS`,
  and the 8 deployment targets. Must stay import-light.
- `sravaani.py` — the multilingual subject. **Probes rather than assumes**: the artifact is
  TorchScript behind `trust_remote_code`, so decoder selection and confidence availability
  are discovered at load time and reported honestly. A missing capability becomes a
  documented limitation, never a silent workaround.
- `whisper.py` — the Whisper subject. Uses `WhisperForConditionalGeneration` directly rather
  than the `pipeline` helper, because confidence only exists via
  `generate(output_scores=True, return_dict_in_generate=True)` → mean token log-probability
  → `exp()`. `_mean_logprob` is written in **numpy, not torch**, deliberately, so it is
  testable in the fast offline suite. Sets `forced_decoder_ids = None` as the card directs.
- `provenance.py` — the (model × language × track) coverage matrix: `MEASURED` / `NOT_RUN` /
  `NOT_APPLICABLE`, built from the rows actually on disk. This is the mechanism that keeps
  the report honest; see the constraint below.
- `augment.py` — noise at measured SNR, speed perturbation, telephone band + G.711 μ-law,
  echo, clipping, overlapping speaker, plus text-level disfluencies. Deterministic per
  `(id, condition)`, so a finding can be re-examined later.
- `realdata.py` — Track B sampling from the **official test split**, with a manifest
  recording the exact utterance ids drawn so the sample is auditable.
- `sysmetrics.py` — all 14 latency/resource measures plus **bottleneck attribution**
  (loading versus inference), which is what tells an engineer what to fix.
- `confidence.py` — distribution, separation, expected calibration error, and the two
  operationally important tails: high-confidence failures and low-confidence correct.
- `erroranalysis.py` — 23 error categories with worked examples, and surface artefacts
  separated out from genuine errors.
- `rubric.py` — the 8-dimension readiness score (`score_readiness` per model,
  `score_all_models` over all of them — deliberately returning no ranking) and the numbered
  findings §15 cites. `merge_findings()` deduplicates by `(area, finding)` so a weakness
  shared by all three subjects reads as one family-level observation rather than three notes.
- `figures.py` — print-only inline SVG. Waveform, latency, confidence, calibration,
  robustness, language, error-category and readiness figures.
- `paper.py` / `topdf.py` — the 16-section print document (preceded by the Evaluation Status
  block) and its PDF conversion.
- `report.py` — `build_evidence(rows, model_key)` is the **single source** the score, the
  findings and every table read from; `build_all(rows, model_keys)` runs it per model and
  includes only models with actual scored rows. `aggregate()` + `render_html()` are the
  triage dashboard only.

### Report structure (`paper.py`, one `_sN_*` function per section)

Evaluation Status (before any results) · 1 Executive Summary · 2 Evaluation Methodology ·
3 Model Overview *(per model)* · 4 Test Dataset · 5 Latency · 6 Accuracy · 7 Confidence ·
8 Language-wise Analysis · 9 Robustness · **10 Model-specific Findings** *(per model:
strengths · weaknesses · deployment suitability · typical failure cases · recommended use
cases, ending in what works well / what to improve / deployment risks / engineering
priorities)* · **11 Cross-model Engineering Observations** *(situational fit, never a
ranking)* · 12 Deployment Recommendations · **13 Production Readiness** *(a separate score
per model)* · 14 Limitations *(stated by ARTPARK / observed here / limitations of this
evaluation)* · **15 Recommendations for ARTPARK** *(the centre of gravity — merged,
deduplicated, evidence-citing findings)* · 16 Appendix.

If you renumber a section, update the `§N` cross-references in this file and in the
report's own prose — several sections point at each other by number.

**Scoring decisions that shape the verdict** (all in `config.py` so they are visible):
robustness scores the *degradation slope*, not the clean baseline; language coverage scores
the *spread*, not the mean, because an average conceals a broken language; and a dimension
that could not be measured is **excluded with the weights renormalised**, not scored zero —
a CPU-only run cannot measure GPU utilisation, and scoring that zero would report the model
as worse than it is.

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

- **Benchmark concurrency:** `--workers N` overlaps the network stages, but every *local* model's inference is serialized behind `asr.GPU_LOCK` — one lock for all of them, because they contend for the device rather than merely for their own weights. On CPU, extra workers mostly multiply peak RAM for little gain; the default is 1. `pipeline.prewarm()` loads everything up front and returns the device each stage actually landed on, so the startup banner is honest.

- **NEVER present an unmeasured number as a measurement.** This is a hard requirement from the user, and it is enforced structurally rather than by care. `provenance.build()` assigns each (model × language × track) cell `MEASURED` / `NOT_RUN` / `NOT_APPLICABLE`; every metric in `paper.py` goes through `_cell(prov, model_key, fmt, value, ...)`, which returns "Not run" unless the status is `MEASURED` — **there is no code path that formats a number for an unmeasured cell**. A section with no measured data renders a *Not yet measured* panel naming the framework component that would produce it, and a model with no data has its readiness score **withheld, not rendered as 0** (0 reads as "measured and terrible"). The document opens with an **Evaluation Status** block, before any results, and the title carries the status when the run is partial so a page photocopied out of context cannot be mistaken for final results. `test_provenance.py` asserts the negative directly: render from zero measured rows and no measurement-shaped number may appear anywhere in the output, checked against a whitelist of legitimately-constant numbers (card facts, configured thresholds). Keep that test passing; do not add a placeholder or a "typical value" anywhere.

- **Most of the evaluation needs `HF_TOKEN`** — `ARTPARK-IISc/SraVaani-1.0`, `ARTPARK-IISc/Vaani-FastConformer-Odia`, `ai4bharat/IndicF5`, `ARTPARK-IISc/Vaani-transcription-part`, plus `ai4bharat/indictrans2-*`. You must also have *accepted the terms* on huggingface.co as the token's owner, or the download 401s. The one exception is `ARTPARK-IISc/whisper-large-v3-vaani-odia`, which is public Apache-2.0 — so it is the only subject that can be smoke-tested without gate access. `--check-apis` is the cheap way to find out where you stand.

- **`ARTPARK-IISc/SraVaani` does not exist.** The model card's own inference example uses that id; only `ARTPARK-IISc/SraVaani-1.0` resolves. Code written straight from the card 404s.

- **`HfApi.model_info` succeeding does NOT mean the gate is open.** Metadata is readable on these repos without accepted terms; only a *file fetch* proves access. Test with `hf_hub_download(repo, "config.json")` on an **uncached** file — a cached hit also looks like success. Measured this way on 2026-07-30 with the token in `backend/.env`:

  | Repo | Download access |
  |---|---|
  | `ARTPARK-IISc/SraVaani-1.0` | **yes** |
  | `ARTPARK-IISc/whisper-large-v3-vaani-odia` | **yes** (public) |
  | `ARTPARK-IISc/Vaani-transcription-part` | **yes** |
  | `ARTPARK-IISc/Vaani-FastConformer-Odia` | **403 — "not in the authorized list"** |
  | `ai4bharat/IndicF5` | **403** |
  | `ai4bharat/indictrans2-en-indic-dist-200M` | **403** |

  Consequences, until someone accepts the terms on those three as the token's owner: **Track A cannot run at all** (no IndicTrans2 reference, no IndicF5 synthesis), and **`vaani_odia` cannot run at all**. Track B works for `sravaani` and `whisper_odia`. This is a gate-acceptance action a human must take on huggingface.co; no code change fixes it.

- **`Vaani-FastConformer-Multilingual` does not exist either** — do not search for it. Verified against the HuggingFace API: the `ARTPARK-IISc` org has 20 models and publishes `Vaani-FastConformer-*` only for Hindi, Kannada, Malayalam, Odia and Telugu, with **no Assamese checkpoint at all**. `SraVaani-1.0` *is* ARTPARK's multilingual FastConformer and is the only subject that can serve Assamese. This is recorded verbatim in `config.py` above `SUBJECT_MODELS` and stated in the report's §14 limitations, because it is the kind of fact that gets re-litigated.

- **`Vaani-Benchmark-V1.0` is Hindi only.** It looks like the obvious evaluation set — it is ARTPARK's own published ASR benchmark, with three independent human transcriptions per clip — but it does not cover Odia or Assamese. Track B uses `Vaani-transcription-part` instead, which has per-language configs and official train/validation/test splits. Do not "upgrade" to the benchmark repo.

- **The three subjects' confidence scores are not comparable, and the report says so.** SraVaani and Vaani-FastConformer-Odia expose transducer hypothesis scores; Whisper's is a mean token log-probability exponentiated into a geometric-mean token probability. §7 reports calibration per model and refuses to rank them on it. Do not average them, and do not put them on one axis.

- **Two verified facts about the SraVaani release — read from its own source on 2026-07-29 with an accepted-gate token, so do not re-derive them by guessing.** (a) `modeling_sravaani.py` ships a **TDT-only** wrapper: class `SraVaaniTDTModel`, `model_type: sravaani_tdt`, greedy TDT decode over the exported TorchScript graphs, and a `transcribe` signature with **no decoder argument**. The card advertises a hybrid TDT-CTC decoder; the release exposes no path to the CTC head, so `--decoders tdt,ctc` cannot be honoured and no TDT-vs-CTC comparison is possible. (b) Its `Hypothesis` dataclass declares `score: float = 0.0` and `transcribe` builds hypotheses as `Hypothesis(text=..., y_sequence=...)` **without ever assigning score** — so the field is present and always exactly zero. `sravaani._extract_confidence` therefore treats an **exact 0.0 as unset**: a length-normalised log-prob of 0.0 would mean every token was predicted with probability 1, which no ASR model does. Both facts are report findings D-03 and D-04, and both hold without any run. Do not "fix" the exact-zero rule — it is the guard that keeps a constant out of every calibration figure.

- **SraVaani's capabilities are probed, not assumed.** The artifact is TorchScript (`model-asr.fp16.ts`) behind custom `trust_remote_code` modeling code, and the card documents neither how to select the TDT versus CTC head nor whether hypotheses carry a confidence score. `sravaani.capabilities()` tries four decoder-selection mechanisms and several score field names, then records what worked. If a capability is missing the report says so — §14 gains a documented limitation, §7 is skipped for that model, and the confidence dimension is *excluded* from its readiness score. **Do not add a fallback that fakes either one.** The previous Vaani integration in this repo returned a constant `0.0` confidence, which would silently corrupt every calibration figure downstream; `confidence.availability()` exists specifically to catch that and refuse to plot it.

- **An unmeasurable readiness dimension is excluded and the weights renormalised**, never scored zero. A CPU-only run cannot measure GPU utilisation; scoring that zero would report the model as worse than it is. `score["excluded_dimensions"]` and `basis_note` tell the reader what the score rests on.

- **Robustness scores the degradation, and language coverage scores the spread.** Not the clean baseline and not the mean, respectively. A model that is excellent on studio audio and collapses at 10 dB SNR is not deployable, and an average conceals a broken language — which matters here because Assamese has 30 h of transcribed material against Odia's 53 h. The language-coverage dimension is **excluded and the weights renormalised** for the two Odia-only subjects: a single-language model cannot have a spread, and scoring it zero would punish it for a scope it never claimed.

- **Evaluation concurrency:** `--workers N` overlaps the non-inference stages, but all local inference serialises behind `asr.GPU_LOCK` — one lock for every local model, because they contend for the device rather than for their own weights. Lock-wait is timed into `latency.gpu_wait_sec` **separately** from inference; folding it in would corrupt the very latency figure §5 exists to report.

- **The v3 corpus (`data/seed_sentences_v3.json`) is 65 sentences with stored domain and stressor tags.** Domain is editorial and cannot be inferred, and §9 attributes failures to a *declared* stressor rather than a guess. Category thresholds in `config.py` are tuned to this corpus (`SHORT_MAX_WORDS=12`, `LONG_MIN_WORDS=25`, `MULTI_CLAUSE_MIN=4`); a `MULTI_CLAUSE_MIN` of 2 would tag 87% of sentences and be useless as a filter, where 4 tags 27%. Tests assert every domain and every category has at least one sentence.

- **IndicF5 synthesis is NOT deterministic, so Track A audio is cached.** Measured 2026-07-30: the same sentence twice gave equal-length audio whose samples differed by up to 1.1 (full scale); no seed argument is exposed. `tts.synthesize_cached` therefore keys audio by `(text, language)` under `data/cache/tts/`, and `pipeline.run_one_controlled` uses it. This is a **correctness** fix before it is a speed-up: §9 scores the degradation slope from the clean baseline, which is only a property of the condition if every condition degrades the *same* recording. It also cuts synthesis 3-10x (once per sentence instead of once per sentence-condition) — at ~53 s per synthesis on CPU that is most of a run's wall clock. Do not remove the cache to "get fresh audio".

- **The `interruption` condition needs a distinct second utterance and raises without one.** It overlays a second talker, so `pipeline` refuses when `interrupter_text` is absent or equal to the sentence's own reference — mixing a recording with itself is not competing speech, and with caching it would be a byte-identical copy. `run.py` supplies the corpus neighbour (deterministic by position, so the pairing is reproducible) and pays for that extra translation **only** on overlay conditions.

- **`augment.py` is deterministic per `(id, condition)`** via a blake2b seed, not Python's `hash()` — string hashing is salted per process, so "deterministic" audio would otherwise differ between runs. The `interruption` condition **raises** without a second speaker rather than silently returning clean audio, because a condition that quietly became a no-op would still be scored as if it had applied.

- **BLEU uses `use_effective_order=True`.** Standard BLEU-4 needs 4-grams, so a correctly transcribed three-word utterance scores a flat 0. The corpus deliberately includes short commands, so without this a perfect transcription would be reported as total failure. Verified: a perfect 3-word set scores 0.0 by default and 100.0 with it.

- **Four measurement defects found on 2026-07-30 by reading a completed run's output.** Each changed every number in the report, and none was visible from the code alone.
  1. **Transcriber annotation must be stripped from the HYPOTHESIS as well as the reference.** `whisper-large-v3-vaani-odia` was fine-tuned on the Vaani transcripts *including* their annotation, so it emits `{office}` and `[unintelligible]`. Cleaning only the reference charged it for reproducing its own training convention — WER 56% -> 44%, script accuracy 63% -> 97% once fixed. `metrics._ANNOTATION_RE` is the single definition and `realdata` imports it. It strips only **closed** braces under 40 characters, so a convention costs the model nothing while a runaway hallucination (`{stay_baby_baby...` x36, real output from this run) still counts against it. `test_annotation_stripping_does_not_swallow_a_hallucination` pins that boundary — do not loosen the pattern to an unbounded `{.*`.
  2. **Odia/Bengali nukta letters need folding, and NFC cannot do it.** IndicTrans2 writes the letter as base + nukta; every ASR model writes the precomposed codepoint. Same letter, but Unicode *excludes* these from composition, so NFC leaves them distinct and every such word is an error for every model — this was most of the apparent Odia-vs-Assamese gap. `metrics._NUKTA_FOLD` covers all six pairs and is written with **explicit unicode escapes**: this source file is saved in NFC, which rewrites a precomposed literal into the decomposed sequence and silently makes the mapping an identity. Five of six entries were dead that way on the first attempt.
  3. **`script_accuracy` must measure the normalized text**, not the raw string. On the raw string, Latin inside a reproduced gloss reads as wrong-script and raised a spurious High-severity finding.
  4. **Resident-set size is process-wide and must not be charged to one model.** A three-model run reported 14,176 / 14,179 / 14,507 MB for a 900 MB, a 1.7 GB and a 2B-parameter model — the same total three times. `sysmetrics.summarise` now sets `rss_attributable: False` when several models share the process, and `rubric._score_memory` **excludes** the dimension and renormalises rather than scoring a 900 MB model as a 14 GB one. Excluding it moved the three scores 66->73, 53->60, 19->21.

- **`--rescore` re-derives metrics from rows already on disk**, then rebuilds the report. Inference is hours on CPU and the stored rows already carry the reference and every transcript, so a *metric* fix must never cost a re-run. It rewrites only derived fields and never the transcripts, so it cannot launder a bad run into a good one.

- **The readiness band is computed from the ROUNDED score.** Banding 59.6 while printing `60/100` produced "60/100 - Research Only" directly above a legend saying 60-79 is Suitable with Improvements.

- **Latency and memory are the only readiness dimensions that describe the hardware as much as the model.** `paper._device_caveat` prints a banner in §5 and §13 on a CPU run: a 2B Whisper scoring 0/15 on latency is a fact about four CPU threads, not about the model — and this document goes to the team that built it.

- **`metrics.normalize` is the single normalizer** — NFC, strip zero-width joiners, fold native numerals (Odia ୦-୯ / Assamese ০-৯) to ASCII, strip punctuation, collapse, lower. Steps 2 and 3 matter: a ZWNJ difference or a numeral in Odia digits is a rendering difference, not a recognition error. There used to be three subtly different normalizers, which is why the reported WER and the "surface noise" classification disagreed. Do not add a fourth. `erroranalysis.is_digit_format` must test the **normalized** text, not the raw string, or a native-numeral output is misfiled as a digit→words error.

- **`topdf.py` must pass a unique `--user-data-dir`.** Without it a second invocation delegates to an already-running Chromium, exits 0, and writes nothing — a silent no-op that looks like success. It also waits for the file size to stabilise, because the launcher process exits before the PDF finishes being written.

- **The offline test suite must stay torch-free and fast.** `test_no_heavy_imports.py` enforces it by running the suite in a clean interpreter and asserting nothing heavy loaded. It was added after a resource helper imported torch on every call merely to ask about CUDA, which tripled the suite's runtime. If it fails, make the offending import lazy — do not delete the test.

- **The fairness caveat narrowed but did not vanish.** No model under test authors its own ground truth any more. What remains: Track A is synthetic speech from one synthesizer and one voice, cleaner and more uniform than real telephony, so its absolute error rates are optimistic; and a model whose numeral or spacing conventions match IndicTrans2's scores a lower WER for reasons unrelated to hearing the audio. §2 and §14 of the report state both.

## Frontend specifics

Next.js **16** with Tailwind **v4** — the API differs from older versions. See `frontend/AGENTS.md`: read the relevant guide under `frontend/node_modules/next/dist/docs/` before writing frontend code rather than relying on prior Next.js knowledge. Interactive components use `"use client"`; the dark UI is driven by CSS variables in `globals.css` with inline `style={{ color: "var(--...)" }}`, not utility color classes.

## Org policy

Every AI-assisted change to this repo requires human review before merge, and generated code must pass the same CI/CD as hand-written code. Tag AI-assisted commits in PR descriptions. Never put real secrets in code or commits — `backend/.env` is gitignored; use `backend/.env.example` as the template.

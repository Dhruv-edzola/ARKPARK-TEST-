# Skills & Technologies

## Project Overview
Telugu Speech AI demo: record/upload Telugu audio → NeMo ASR → GPT-4o translate + answer → display results.

## Tech Stack

| Layer | Technology |
|---|---|
| ASR Model | ARTPARK-IISc/Vaani-FastConformer-Telugu (NeMo RNN-T, ~1.75 GB .nemo) |
| Translation + QA | OpenAI GPT-4o (JSON mode, single call) |
| Backend | Python 3.13, FastAPI, Uvicorn, WebSockets |
| Audio preprocessing | torchaudio (resample), pydub + ffmpeg (MP3 decode) |
| Frontend | Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS 3 |
| Animations | Framer Motion |
| GPU | CUDA 11.8, PyTorch 2.7.1+cu118, RTX 4070 Ti SUPER (16 GB VRAM) |
| Model download | huggingface_hub[hf_xet] |

## Claude Code Skills

| Skill | When to invoke |
|---|---|
| `/code-review` | Before merging any backend or frontend changes |
| `/security-review` | After any change touching .env, API key handling, or file uploads |
| `/verify` | After wiring frontend ↔ backend — confirm the full pipeline works |
| `/run` | Start both servers and screenshot the app in the browser |

## Key Dev Commands

```powershell
# First-time setup
.\setup_env.ps1

# Backend (Terminal 1)
cd backend
uvicorn main:app --reload --port 8000

# Frontend (Terminal 2)
cd frontend
npm run dev

# Smoke test the pipeline
curl -F "file=@test.wav" http://localhost:8000/transcribe

# Verify model download
python -c "from model import _resolve_model_path; print(_resolve_model_path())"

# Check ffmpeg
ffmpeg -version
```

## Architecture Flow

```
Browser
  ├── WS  /ws/status/{job_id}   ← real-time stage events
  └── POST /transcribe           ← multipart audio upload
         ↓
FastAPI (port 8000)
  audio_utils.py  → validate + temp path
  model.py        → NeMo ASR (GPU, lazy singleton, ~30-60s first load)
  llm.py          → GPT-4o JSON mode → { english_translation, answer }
```

## Python 3.13 / NeMo Compatibility Fallback

If `pip install nemo_toolkit[asr]` fails on Python 3.13:
1. Try: `pip install <failing_pkg> --only-binary :all:`
2. Create a Python 3.12 venv: `py -3.12 -m venv .venv-backend`
3. Run backend from `.venv-backend\Scripts\uvicorn`

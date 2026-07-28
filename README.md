# Telugu Speech AI

Record or upload Telugu audio → ASR transcript → GPT-4o translation + answer.

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.10+ (3.13 installed — see NeMo note below) |
| Node.js | 20.9+ |
| NVIDIA GPU | CUDA 11.8+ recommended (RTX 4070 Ti SUPER tested) |
| ffmpeg | Installed via setup script |
| HuggingFace account | With access to ARTPARK-IISc/Vaani-FastConformer-Telugu |

## Setup

### 1. Run setup script

```powershell
.\setup_env.ps1
```

Installs: `nemo_toolkit[asr]`, FastAPI, OpenAI SDK, ffmpeg (via winget), and frontend npm packages.

### 2. Configure secrets

```powershell
Copy-Item backend\.env.example backend\.env
# Edit backend\.env — add:
#   OPENAI_API_KEY=sk-...
#   HF_TOKEN=hf_...
```

Get your HuggingFace token at https://huggingface.co/settings/tokens. You also need to **request access** to the model repo first.

### 3. Start the servers

```powershell
# Terminal 1 — Backend
cd backend
python -m uvicorn main:app --reload --port 8001

# Terminal 2 — Frontend
cd frontend
npm run dev
```

Open **http://localhost:3000**

> **First request note:** The NeMo model (~1.75 GB) downloads and loads into GPU memory on the first `/transcribe` call — expect 30–60 seconds. Subsequent calls are fast.

## Architecture

```
Browser
  ├── POST /transcribe  (multipart WAV or MP3)
  └── WS   /ws/status/{job_id}  (real-time stage events)

FastAPI (port 8001)
  backend/audio_utils.py  → validate + temp path
  backend/model.py        → NeMo ASR (GPU, lazy singleton)
  backend/llm.py          → GPT-4o JSON mode → translate + answer
```

## Python 3.13 / NeMo Compatibility

If `pip install nemo_toolkit[asr]` fails on Python 3.13, try in order:

```powershell
# Option A — pre-built wheel for failing package
pip install <failing_package> --only-binary :all:

# Option B — Python 3.12 venv
py -3.12 -m venv .venv-backend
.venv-backend\Scripts\Activate.ps1
.\setup_env.ps1

# Option C — install NeMo from source
pip install "git+https://github.com/NVIDIA/NeMo.git#egg=nemo_toolkit[asr]"
```

## Dev Commands

```powershell
curl http://localhost:8001/health
curl -F "file=@test.wav" http://localhost:8001/transcribe
python -c "from model import _resolve_model_path; print(_resolve_model_path())"
ffmpeg -version
```
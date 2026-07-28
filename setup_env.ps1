# setup_env.ps1 — One-time environment setup for Telugu Speech AI
# Run from repo root: .\setup_env.ps1

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host ""
Write-Host "=== Telugu Speech AI — Environment Setup ===" -ForegroundColor Cyan
Write-Host ""

# ── Python version check ──────────────────────────────────────────────────────
$pyver = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}')"
Write-Host "Python: $pyver"

$pyMinor = [int]($pyver.Split(".")[1])
$pyMajor = [int]($pyver.Split(".")[0])

if ($pyMajor -lt 3 -or ($pyMajor -eq 3 -and $pyMinor -lt 10)) {
    Write-Host "ERROR: Python 3.10+ required. Found $pyver" -ForegroundColor Red
    exit 1
}

if ($pyMajor -eq 3 -and $pyMinor -ge 13) {
    Write-Host ""
    Write-Host "WARNING: Python 3.13 detected." -ForegroundColor Yellow
    Write-Host "NeMo sub-dependencies may not have 3.13 wheels yet." -ForegroundColor Yellow
    Write-Host "If install fails, create a Python 3.12 venv:" -ForegroundColor Yellow
    Write-Host "  py -3.12 -m venv .venv-backend" -ForegroundColor Yellow
    Write-Host "  .venv-backend\Scripts\Activate.ps1" -ForegroundColor Yellow
    Write-Host "  .\setup_env.ps1" -ForegroundColor Yellow
    Write-Host ""
}

# ── ffmpeg via winget ─────────────────────────────────────────────────────────
Write-Host "Installing ffmpeg (required for MP3 decoding)..." -ForegroundColor Cyan
try {
    winget install --id=Gyan.FFmpeg -e --source winget --accept-source-agreements --accept-package-agreements
    Write-Host "ffmpeg installed." -ForegroundColor Green
} catch {
    Write-Host "winget install failed — trying chocolatey fallback..." -ForegroundColor Yellow
    try {
        choco install ffmpeg -y
    } catch {
        Write-Host "Could not auto-install ffmpeg. Install manually from https://ffmpeg.org and ensure it is on PATH." -ForegroundColor Red
    }
}

# ── Backend Python packages ───────────────────────────────────────────────────
Write-Host ""
Write-Host "Installing backend Python packages..." -ForegroundColor Cyan
pip install --upgrade pip

Write-Host "  [1/5] NeMo ASR toolkit (large, may take several minutes)..."
pip install "nemo_toolkit[asr]"

Write-Host "  [2/5] Audio I/O libraries..."
pip install soundfile librosa pydub

Write-Host "  [3/5] HuggingFace hub (with xet for fast large-file download)..."
pip install "huggingface_hub[hf_xet]"

Write-Host "  [4/5] FastAPI + Uvicorn + WebSockets..."
pip install fastapi "uvicorn[standard]" python-multipart websockets

Write-Host "  [5/5] OpenAI SDK + dotenv..."
pip install "openai>=1.50" python-dotenv

Write-Host ""
Write-Host "=== Backend packages installed ===" -ForegroundColor Green

# ── Frontend ──────────────────────────────────────────────────────────────────
if (Test-Path "frontend\package.json") {
    Write-Host ""
    Write-Host "Installing frontend npm packages..." -ForegroundColor Cyan
    Set-Location frontend
    npm install
    Set-Location ..
    Write-Host "=== Frontend packages installed ===" -ForegroundColor Green
} else {
    Write-Host ""
    Write-Host "frontend/ not yet scaffolded — skipping npm install." -ForegroundColor Yellow
    Write-Host "Run: npx create-next-app@latest frontend --typescript --tailwind --app --src-dir --no-eslint" -ForegroundColor Yellow
}

# ── models/ directory ─────────────────────────────────────────────────────────
if (-not (Test-Path "models")) {
    New-Item -ItemType Directory -Path "models" | Out-Null
}

# ── Final instructions ────────────────────────────────────────────────────────
Write-Host ""
Write-Host "=== Setup complete ===" -ForegroundColor Green
Write-Host ""
Write-Host "Next steps:" -ForegroundColor Cyan
Write-Host "  1. Copy secrets template:    Copy-Item backend\.env.example backend\.env"
Write-Host "  2. Edit backend\.env — add OPENAI_API_KEY and HF_TOKEN"
Write-Host "  3. Authenticate HuggingFace: huggingface-cli login"
Write-Host "     OR set HF_TOKEN in backend\.env"
Write-Host "  4. Start backend:            cd backend; uvicorn main:app --reload --port 8000"
Write-Host "  5. Start frontend:           cd frontend; npm run dev"
Write-Host "  6. Open:                     http://localhost:3000"
Write-Host ""

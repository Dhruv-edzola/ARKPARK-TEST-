"""
FastAPI application — Telugu Speech AI backend.

Endpoints:
  GET  /health                   liveness check
  POST /transcribe               multipart audio → TranscribeResponse JSON
  WS   /ws/status/{job_id}       real-time stage updates during processing

The WebSocket must be opened BEFORE (or simultaneously with) POST /transcribe,
using the same job_id in both. An in-process asyncio.Queue delivers stage
updates as soon as each pipeline step completes, then a None sentinel signals
the WS to close.
"""

import asyncio
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Dict

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from audio_utils import make_temp_path, validate_audio_file
from llm import translate_and_answer
from model import preprocess_audio, transcribe
from schemas import ErrorResponse, ProcessingStage, StatusUpdate, TranscribeResponse

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(name)s  %(message)s")
logger = logging.getLogger(__name__)

# job_id → asyncio.Queue[StatusUpdate | None]
_job_queues: Dict[str, asyncio.Queue] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Uncomment to pre-load model at startup (adds ~60s to boot time):
    # from model import get_model
    # await asyncio.get_event_loop().run_in_executor(None, get_model)
    yield


app = FastAPI(title="Telugu Speech AI", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:3000").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _push(job_id: str, update: StatusUpdate | None) -> None:
    q = _job_queues.get(job_id)
    if q:
        await q.put(update)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post(
    "/transcribe",
    response_model=TranscribeResponse,
    responses={400: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
async def transcribe_audio(
    file: UploadFile = File(...),
    job_id: str = Form(default=""),
):
    if not job_id:
        job_id = uuid.uuid4().hex

    content = await file.read()
    try:
        validate_audio_file(file.filename or "upload.wav", len(content))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    t_start = time.time()
    suffix = "." + (file.filename or "audio.wav").rsplit(".", 1)[-1].lower()
    raw_path = make_temp_path(suffix=suffix)
    processed_path = make_temp_path(suffix=".wav")

    try:
        with open(raw_path, "wb") as f:
            f.write(content)

        # ── Preprocess ───────────────────────────────────────────────────────
        await _push(
            job_id,
            StatusUpdate(
                stage=ProcessingStage.PREPROCESSING,
                message="Resampling audio to 16 kHz mono ...",
                progress_pct=10,
            ),
        )
        loop = asyncio.get_running_loop()
        duration_sec: float = await loop.run_in_executor(
            None, preprocess_audio, raw_path, processed_path
        )

        # ── ASR ──────────────────────────────────────────────────────────────
        await _push(
            job_id,
            StatusUpdate(
                stage=ProcessingStage.TRANSCRIBING,
                message="Running Telugu ASR model ...",
                progress_pct=30,
            ),
        )
        telugu_text, confidence = await loop.run_in_executor(
            None, transcribe, processed_path
        )

        if not telugu_text.strip():
            raise HTTPException(
                status_code=400,
                detail="ASR returned an empty transcript. Check audio quality or language.",
            )

        # ── Translate + answer ────────────────────────────────────────────────
        await _push(
            job_id,
            StatusUpdate(
                stage=ProcessingStage.TRANSLATING,
                message="Translating and answering with GPT-4o ...",
                progress_pct=75,
            ),
        )
        english_translation, ai_answer = await loop.run_in_executor(
            None, translate_and_answer, telugu_text
        )

        processing_time = round(time.time() - t_start, 2)

        await _push(
            job_id,
            StatusUpdate(stage=ProcessingStage.DONE, message="Complete", progress_pct=100),
        )
        await _push(job_id, None)  # sentinel — tells WS to close

        return TranscribeResponse(
            telugu_transcript=telugu_text,
            english_translation=english_translation,
            ai_answer=ai_answer,
            confidence=confidence,
            audio_duration_sec=round(duration_sec, 2),
            processing_time_sec=processing_time,
        )

    except HTTPException:
        await _push(
            job_id,
            StatusUpdate(stage=ProcessingStage.ERROR, message="Request error"),
        )
        await _push(job_id, None)
        raise
    except Exception as exc:
        logger.exception("Unhandled error during transcription")
        await _push(
            job_id,
            StatusUpdate(stage=ProcessingStage.ERROR, message=str(exc)),
        )
        await _push(job_id, None)
        raise HTTPException(status_code=500, detail=f"Internal error: {exc}")
    finally:
        for path in (raw_path, processed_path):
            try:
                if os.path.exists(path):
                    os.unlink(path)
            except OSError:
                pass


@app.websocket("/ws/status/{job_id}")
async def websocket_status(websocket: WebSocket, job_id: str):
    await websocket.accept()
    q: asyncio.Queue = asyncio.Queue()
    _job_queues[job_id] = q
    try:
        while True:
            update = await asyncio.wait_for(q.get(), timeout=180.0)
            if update is None:
                break
            await websocket.send_json(update.model_dump())
    except asyncio.TimeoutError:
        await websocket.send_json(
            {"stage": "error", "message": "Job timed out after 3 minutes"}
        )
    except WebSocketDisconnect:
        pass
    finally:
        _job_queues.pop(job_id, None)
        try:
            await websocket.close()
        except Exception:
            pass


if __name__ == "__main__":
    port = int(os.getenv("BACKEND_PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)

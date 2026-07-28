from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


class ProcessingStage(str, Enum):
    UPLOADING = "uploading"
    PREPROCESSING = "preprocessing"
    TRANSCRIBING = "transcribing"
    TRANSLATING = "translating"
    DONE = "done"
    ERROR = "error"


class StatusUpdate(BaseModel):
    stage: ProcessingStage
    message: str
    progress_pct: Optional[int] = None


class TranscribeResponse(BaseModel):
    telugu_transcript: str
    english_translation: str
    ai_answer: str
    confidence: Optional[float] = Field(
        None,
        description="Sigmoid-normalized ASR confidence (0-1), None if unavailable",
    )
    audio_duration_sec: float
    processing_time_sec: float
    model_name: str = "ARTPARK-IISc/Vaani-FastConformer-Telugu"
    llm_model: str = "gpt-4o"


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None

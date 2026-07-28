export type ProcessingStage =
  | "uploading"
  | "preprocessing"
  | "transcribing"
  | "translating"
  | "done"
  | "error";

export interface StatusUpdate {
  stage: ProcessingStage;
  message: string;
  progress_pct?: number;
}

export interface TranscribeResponse {
  telugu_transcript: string;
  english_translation: string;
  ai_answer: string;
  confidence: number | null;
  audio_duration_sec: number;
  processing_time_sec: number;
  model_name: string;
  llm_model: string;
}

export type AppState = "idle" | "ready" | "processing" | "done" | "error";

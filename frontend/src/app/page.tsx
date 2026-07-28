"use client";

import { useState, useCallback } from "react";
import { motion, AnimatePresence } from "framer-motion";
import AudioRecorder from "./components/AudioRecorder";
import FileDropZone from "./components/FileDropZone";
import StatusBar from "./components/StatusBar";
import ResultsPanel from "./components/ResultsPanel";
import MetadataCard from "./components/MetadataCard";
import type { AppState, StatusUpdate, TranscribeResponse } from "./types";

const BACKEND = "http://localhost:8001";

export default function Home() {
  const [appState, setAppState] = useState<AppState>("idle");
  const [statusUpdates, setStatusUpdates] = useState<StatusUpdate[]>([]);
  const [result, setResult] = useState<TranscribeResponse | null>(null);
  const [errorMsg, setErrorMsg] = useState<string>("");

  const submit = useCallback(async (audioBlob: Blob, filename: string) => {
    const jobId = crypto.randomUUID().replace(/-/g, "");

    setAppState("processing");
    setStatusUpdates([{ stage: "uploading", message: "Uploading audio ...", progress_pct: 5 }]);
    setResult(null);
    setErrorMsg("");

    // Open WS before POST and wait for it to connect so we don't miss early stage events
    let ws: WebSocket | null = null;
    await new Promise<void>((resolve) => {
      try {
        ws = new WebSocket(`${BACKEND.replace("http", "ws")}/ws/status/${jobId}`);
        ws.onmessage = (evt) => {
          const update: StatusUpdate = JSON.parse(evt.data);
          setStatusUpdates((prev) => [...prev, update]);
        };
        ws.onopen = () => resolve();
        ws.onerror = () => resolve(); // non-fatal — resolve anyway so POST still fires
      } catch {
        resolve();
      }
      // Safety timeout: proceed after 1s even if WS never opens
      setTimeout(resolve, 1000);
    });

    try {
      const form = new FormData();
      form.append("file", audioBlob, filename);
      form.append("job_id", jobId);

      const res = await fetch(`${BACKEND}/transcribe`, { method: "POST", body: form });

      if (!res.ok) {
        const body = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(body.detail ?? "Request failed");
      }

      const data: TranscribeResponse = await res.json();
      setResult(data);
      setAppState("done");
    } catch (e: unknown) {
      const msg = e instanceof Error ? e.message : String(e);
      setErrorMsg(msg);
      setStatusUpdates((prev) => [...prev, { stage: "error", message: msg }]);
      setAppState("error");
    } finally {
      ws?.close();
    }
  }, []);

  const handleRecording = (blob: Blob) => submit(blob, "recording.webm");
  const handleFile = (file: File) => submit(file, file.name);

  const handleReset = () => {
    setAppState("idle");
    setStatusUpdates([]);
    setResult(null);
    setErrorMsg("");
  };

  const isProcessing = appState === "processing";

  return (
    <main className="min-h-screen flex flex-col items-center px-4 py-12">
      {/* Header */}
      <div className="w-full max-w-2xl mb-8">
        <h1 className="text-2xl font-semibold tracking-tight" style={{ color: "var(--text-primary)" }}>
          Telugu Speech AI
        </h1>
        <p className="mt-1 text-sm" style={{ color: "var(--text-secondary)" }}>
          Speak or upload Telugu audio — get an instant English translation and AI answer.
        </p>
      </div>

      <div className="w-full max-w-2xl flex flex-col gap-4">
        {/* Input section */}
        {(appState === "idle" || appState === "ready") && (
          <motion.div
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            className="flex flex-col gap-4"
          >
            <AudioRecorder onAudioReady={handleRecording} disabled={isProcessing} />
            <div className="flex items-center gap-3">
              <div className="flex-1 h-px" style={{ background: "var(--border)" }} />
              <span className="text-xs" style={{ color: "var(--text-secondary)" }}>or</span>
              <div className="flex-1 h-px" style={{ background: "var(--border)" }} />
            </div>
            <FileDropZone onFileAccepted={handleFile} disabled={isProcessing} />
          </motion.div>
        )}

        {/* Status */}
        <AnimatePresence>
          {statusUpdates.length > 0 && (
            <motion.div
              key="status"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
            >
              <StatusBar updates={statusUpdates} />
            </motion.div>
          )}
        </AnimatePresence>

        {/* Results */}
        <AnimatePresence>
          {result && (
            <motion.div
              key="results"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex flex-col gap-3"
            >
              <ResultsPanel result={result} />
              <MetadataCard result={result} />
            </motion.div>
          )}
        </AnimatePresence>

        {/* Error state */}
        {appState === "error" && (
          <p className="text-sm px-1" style={{ color: "var(--error)" }}>
            {errorMsg}
          </p>
        )}

        {/* Try again */}
        {(appState === "done" || appState === "error") && (
          <button
            onClick={handleReset}
            className="self-start text-sm px-4 py-2 rounded-lg transition-colors"
            style={{ border: "1px solid var(--border)", color: "var(--text-secondary)" }}
          >
            Try another
          </button>
        )}
      </div>
    </main>
  );
}

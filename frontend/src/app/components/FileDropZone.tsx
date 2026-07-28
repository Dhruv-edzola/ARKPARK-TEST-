"use client";

import { useRef, useState, useCallback } from "react";
import { Upload, FileAudio, X } from "lucide-react";
import clsx from "clsx";

interface Props {
  onFileAccepted: (file: File) => void;
  disabled?: boolean;
}

const ALLOWED = [".wav", ".mp3", ".m4a", ".ogg", ".flac"];

function validateFile(file: File): string | null {
  const ext = "." + file.name.split(".").pop()?.toLowerCase();
  if (!ALLOWED.includes(ext)) {
    return `Unsupported format "${ext}". Allowed: ${ALLOWED.join(", ")}`;
  }
  if (file.size > 50 * 1024 * 1024) {
    return "File too large (max 50 MB)";
  }
  return null;
}

export default function FileDropZone({ onFileAccepted, disabled }: Props) {
  const [dragging, setDragging] = useState(false);
  const [accepted, setAccepted] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    (file: File) => {
      const err = validateFile(file);
      if (err) {
        setError(err);
        return;
      }
      setError(null);
      setAccepted(file);
      onFileAccepted(file);
    },
    [onFileAccepted]
  );

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setDragging(true);
  };
  const onDragLeave = () => setDragging(false);
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    if (disabled) return;
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };
  const onInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = "";
  };

  const fmt = (bytes: number) => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  };

  return (
    <div className="flex flex-col gap-2">
      <div
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
        onClick={() => !disabled && inputRef.current?.click()}
        className={clsx(
          "rounded-xl p-6 flex flex-col items-center gap-3 cursor-pointer transition-colors select-none",
          dragging && "opacity-80",
          disabled && "opacity-40 cursor-not-allowed"
        )}
        style={{
          background: dragging ? "#111827" : "var(--surface)",
          border: `1px dashed ${dragging ? "var(--accent)" : "var(--border)"}`,
        }}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ALLOWED.join(",")}
          className="hidden"
          onChange={onInputChange}
          disabled={disabled}
        />

        {accepted ? (
          <div className="flex items-center gap-3">
            <FileAudio size={20} style={{ color: "var(--accent)" }} />
            <div>
              <p className="text-sm font-medium" style={{ color: "var(--text-primary)" }}>
                {accepted.name}
              </p>
              <p className="text-xs" style={{ color: "var(--text-secondary)" }}>
                {fmt(accepted.size)}
              </p>
            </div>
            <button
              onClick={(e) => {
                e.stopPropagation();
                setAccepted(null);
              }}
              className="ml-2 p-1 rounded"
              style={{ color: "var(--text-secondary)" }}
            >
              <X size={14} />
            </button>
          </div>
        ) : (
          <>
            <Upload size={22} style={{ color: "var(--text-secondary)" }} />
            <div className="text-center">
              <p className="text-sm" style={{ color: "var(--text-primary)" }}>
                Drop an audio file here
              </p>
              <p className="text-xs mt-1" style={{ color: "var(--text-secondary)" }}>
                or click to browse — WAV, MP3, M4A, OGG, FLAC · max 50 MB
              </p>
            </div>
          </>
        )}
      </div>

      {error && (
        <p className="text-xs px-1" style={{ color: "var(--error)" }}>
          {error}
        </p>
      )}
    </div>
  );
}

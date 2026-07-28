"use client";

import { motion } from "framer-motion";
import type { TranscribeResponse } from "../types";

interface Props {
  result: TranscribeResponse;
}

function ConfidenceBadge({ value }: { value: number | null }) {
  if (value === null) {
    return (
      <span className="text-xs px-2 py-0.5 rounded-full" style={{ background: "var(--border)", color: "var(--text-secondary)" }}>
        N/A
      </span>
    );
  }

  const pct = Math.round(value * 100);
  const [bg, color] =
    value >= 0.85
      ? ["#14532d", "#4ade80"]
      : value >= 0.6
      ? ["#713f12", "#fde68a"]
      : ["#7f1d1d", "#fca5a5"];

  return (
    <span className="text-xs px-2 py-0.5 rounded-full font-mono" style={{ background: bg, color }}>
      {pct}%
    </span>
  );
}

function Stat({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1">
      <span className="text-xs" style={{ color: "var(--text-secondary)" }}>
        {label}
      </span>
      <span className="text-sm font-mono" style={{ color: "var(--text-primary)" }}>
        {value}
      </span>
    </div>
  );
}

export default function MetadataCard({ result }: Props) {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      transition={{ delay: 0.25 }}
      className="rounded-xl p-4"
      style={{ background: "var(--surface)", border: "1px solid var(--border)" }}
    >
      <div className="grid grid-cols-2 gap-x-6 gap-y-3 sm:grid-cols-4">
        <Stat label="Audio Duration" value={`${result.audio_duration_sec}s`} />
        <Stat label="Processing Time" value={`${result.processing_time_sec}s`} />
        <Stat label="ASR Confidence" value={<ConfidenceBadge value={result.confidence} />} />
        <Stat
          label="Models"
          value={
            <span className="text-xs" style={{ color: "var(--text-secondary)" }}>
              Vaani + {result.llm_model}
            </span>
          }
        />
      </div>
    </motion.div>
  );
}

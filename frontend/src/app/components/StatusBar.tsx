"use client";

import { motion } from "framer-motion";
import { Check, AlertCircle } from "lucide-react";
import clsx from "clsx";
import type { StatusUpdate } from "../types";

interface Props {
  updates: StatusUpdate[];
}

const STAGES = [
  { key: "preprocessing", label: "Preprocess" },
  { key: "transcribing", label: "ASR" },
  { key: "translating", label: "GPT-4o" },
  { key: "done", label: "Done" },
] as const;

type StageKey = (typeof STAGES)[number]["key"];

function stageIndex(stage: string): number {
  return STAGES.findIndex((s) => s.key === stage);
}

export default function StatusBar({ updates }: Props) {
  if (updates.length === 0) return null;

  const latest = updates[updates.length - 1];
  const isError = latest.stage === "error";
  const currentIdx = isError ? -1 : stageIndex(latest.stage);
  const progress = latest.progress_pct ?? 0;

  return (
    <div
      className="rounded-xl p-4 flex flex-col gap-3"
      style={{ background: "var(--surface)", border: "1px solid var(--border)" }}
    >
      {/* Progress bar */}
      <div className="h-0.5 rounded-full overflow-hidden" style={{ background: "var(--border)" }}>
        <motion.div
          className="h-full rounded-full"
          style={{ background: isError ? "var(--error)" : "var(--accent)" }}
          initial={{ width: "0%" }}
          animate={{ width: `${progress}%` }}
          transition={{ duration: 0.4, ease: "easeOut" }}
        />
      </div>

      {/* Stage steps */}
      <div className="flex items-center justify-between">
        {STAGES.map((stage, i) => {
          const done = currentIdx > i || latest.stage === "done";
          const active = currentIdx === i && !isError;

          return (
            <div key={stage.key} className="flex items-center gap-2">
              <div className="flex flex-col items-center gap-1">
                <div
                  className="w-5 h-5 rounded-full flex items-center justify-center text-xs"
                  style={{
                    background: done
                      ? "var(--accent)"
                      : active
                      ? "transparent"
                      : "var(--border)",
                    border: active ? `1px solid var(--accent)` : "none",
                    color: done ? "#fff" : active ? "var(--accent)" : "var(--text-secondary)",
                  }}
                >
                  {done ? (
                    <Check size={11} />
                  ) : active ? (
                    <motion.span
                      className="w-2 h-2 rounded-full block"
                      style={{ background: "var(--accent)" }}
                      animate={{ opacity: [1, 0.3, 1] }}
                      transition={{ repeat: Infinity, duration: 1 }}
                    />
                  ) : (
                    <span className="w-1.5 h-1.5 rounded-full block" style={{ background: "var(--text-secondary)" }} />
                  )}
                </div>
                <span
                  className="text-xs"
                  style={{
                    color: done || active ? "var(--text-primary)" : "var(--text-secondary)",
                    fontWeight: active ? 500 : 400,
                  }}
                >
                  {stage.label}
                </span>
              </div>

              {/* Connector line */}
              {i < STAGES.length - 1 && (
                <div
                  className="flex-1 h-px mx-2"
                  style={{
                    background: done ? "var(--accent)" : "var(--border)",
                    minWidth: 24,
                  }}
                />
              )}
            </div>
          );
        })}
      </div>

      {/* Status message */}
      <div className="flex items-center gap-2">
        {isError && <AlertCircle size={13} style={{ color: "var(--error)" }} />}
        <p className="text-xs" style={{ color: isError ? "var(--error)" : "var(--text-secondary)" }}>
          {latest.message}
        </p>
      </div>
    </div>
  );
}

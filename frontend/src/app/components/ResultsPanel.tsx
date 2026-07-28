"use client";

import { useState } from "react";
import { motion } from "framer-motion";
import { Copy, Check } from "lucide-react";
import type { TranscribeResponse } from "../types";

interface Props {
  result: TranscribeResponse;
}

function CopyButton({ text }: { text: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(text);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <button
      onClick={handleCopy}
      className="p-1.5 rounded transition-colors"
      style={{ color: "var(--text-secondary)" }}
      title="Copy to clipboard"
    >
      {copied ? <Check size={13} style={{ color: "var(--success)" }} /> : <Copy size={13} />}
    </button>
  );
}

function Card({
  label,
  content,
  mono,
  highlight,
  delay,
}: {
  label: string;
  content: string;
  mono?: boolean;
  highlight?: boolean;
  delay: number;
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.3, delay }}
      className="rounded-xl p-4 flex flex-col gap-2"
      style={{
        background: highlight ? "#0f172a" : "var(--surface)",
        border: `1px solid ${highlight ? "#1e3a5f" : "var(--border)"}`,
      }}
    >
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium tracking-wide uppercase" style={{ color: "var(--text-secondary)" }}>
          {label}
        </span>
        <CopyButton text={content} />
      </div>
      <p
        className={`text-sm leading-relaxed ${mono ? "font-mono" : ""}`}
        style={{ color: "var(--text-primary)" }}
        lang={mono ? "te" : "en"}
      >
        {content || <span style={{ color: "var(--text-secondary)", fontStyle: "italic" }}>—</span>}
      </p>
    </motion.div>
  );
}

export default function ResultsPanel({ result }: Props) {
  return (
    <div className="flex flex-col gap-3">
      <Card
        label="Telugu Transcript"
        content={result.telugu_transcript}
        mono
        delay={0}
      />
      <Card
        label="English Translation"
        content={result.english_translation}
        delay={0.08}
      />
      {result.ai_answer && (
        <Card
          label="AI Answer"
          content={result.ai_answer}
          highlight
          delay={0.16}
        />
      )}
    </div>
  );
}

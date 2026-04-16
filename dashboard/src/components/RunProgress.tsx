"use client";

import { useEffect, useState } from "react";
import { CheckCircle, AlertCircle, Loader } from "lucide-react";
import type { ProgressEvent } from "../lib/types";
import { subscribeToRun } from "../lib/api";

interface Props {
  runId: string;
  onComplete: () => void;
  onNewResult: (result: any) => void;
}

interface ConfigState {
  key: string;
  status: string;
  progress: number;
  done: boolean;
  error: boolean;
}

export default function RunProgress({ runId, onComplete, onNewResult }: Props) {
  const [configs, setConfigs] = useState<Map<string, ConfigState>>(new Map());
  const [messages, setMessages] = useState<string[]>([]);
  const [isComplete, setIsComplete] = useState(false);
  const [hasError, setHasError] = useState(false);

  useEffect(() => {
    const unsub = subscribeToRun(
      runId,
      (event: ProgressEvent) => {
        if (event.type === "ping") return;

        setMessages((prev) => [...prev.slice(-19), event.message].filter(Boolean));

        if (event.config_key) {
          setConfigs((prev) => {
            const next = new Map(prev);
            next.set(event.config_key, {
              key: event.config_key,
              status: event.status,
              progress: event.progress,
              done: event.status === "done",
              error: event.type === "error",
            });
            return next;
          });
        }

        if (event.type === "result" && event.result) {
          onNewResult(event.result);
        }

        if (event.type === "complete") {
          setIsComplete(true);
          onComplete();
        }

        if (event.type === "error") {
          setHasError(true);
        }
      },
      () => setIsComplete(true),
      () => setHasError(true)
    );

    return unsub;
  }, [runId, onComplete, onNewResult]);

  const configList = Array.from(configs.values());

  return (
    <div
      style={{
        background: "#111113",
        border: "1px solid rgba(255,255,255,0.07)",
        borderRadius: 12,
        padding: "1.25rem",
        marginBottom: "1.5rem",
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: "1rem" }}>
        {isComplete ? (
          <CheckCircle size={16} color="#4ade80" />
        ) : hasError ? (
          <AlertCircle size={16} color="#f87171" />
        ) : (
          <Loader size={16} color="#e8ff47" style={{ animation: "spin 1s linear infinite" }} />
        )}
        <span style={{ fontSize: 13, fontWeight: 600, color: "#f4f4f5" }}>
          {isComplete ? "Benchmark complete" : hasError ? "Benchmark failed" : `Running — ${runId}`}
        </span>
      </div>

      {/* Per-config progress bars */}
      {configList.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: "1rem" }}>
          {configList.map((c) => (
            <div key={c.key}>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                <span style={{ fontSize: 11, color: "#a1a1aa" }}>{c.key}</span>
                <span style={{ fontSize: 11, color: c.done ? "#4ade80" : c.error ? "#f87171" : "#e8ff47" }}>
                  {c.done ? "done" : c.error ? "error" : c.status}
                </span>
              </div>
              <div style={{ height: 3, background: "#222226", borderRadius: 2, overflow: "hidden" }}>
                <div
                  style={{
                    height: 3,
                    width: `${c.progress * 100}%`,
                    background: c.done ? "#4ade80" : c.error ? "#f87171" : "#e8ff47",
                    borderRadius: 2,
                    transition: "width 0.4s ease",
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Log */}
      <div
        style={{
          background: "#0a0a0b",
          borderRadius: 8,
          padding: "10px 12px",
          fontFamily: "monospace",
          fontSize: 11,
          color: "#71717a",
          maxHeight: 120,
          overflowY: "auto",
        }}
      >
        {messages.length === 0 && <span>Waiting for events...</span>}
        {messages.map((m, i) => (
          <div key={i} style={{ color: i === messages.length - 1 ? "#a1a1aa" : "#71717a" }}>
            {m}
          </div>
        ))}
      </div>

      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
    </div>
  );
}

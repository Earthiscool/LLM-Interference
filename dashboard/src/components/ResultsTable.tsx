"use client";

import { useState } from "react";
import { ArrowUpDown, ArrowUp, ArrowDown } from "lucide-react";
import type { BenchmarkResult } from "../lib/types";
import { BACKEND_COLORS } from "../lib/types";

interface Props {
  results: BenchmarkResult[];
}

type SortKey = keyof BenchmarkResult;
type SortDir = "asc" | "desc";

export default function ResultsTable({ results }: Props) {
  const [sortKey, setSortKey] = useState<SortKey>("tokens_per_sec");
  const [sortDir, setSortDir] = useState<SortDir>("desc");
  const [filter, setFilter] = useState<string>("medium");

  const filtered = results.filter((r) => filter === "all" || r.prompt_key === filter);

  const sorted = [...filtered].sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    if (av == null || bv == null) return 0;
    const cmp = av < bv ? -1 : av > bv ? 1 : 0;
    return sortDir === "asc" ? cmp : -cmp;
  });

  function toggleSort(key: SortKey) {
    if (key === sortKey) {
      setSortDir((d) => (d === "asc" ? "desc" : "asc"));
    } else {
      setSortKey(key);
      setSortDir("desc");
    }
  }

  const SortIcon = ({ k }: { k: SortKey }) => {
    if (k !== sortKey) return <ArrowUpDown size={11} style={{ opacity: 0.3 }} />;
    return sortDir === "asc" ? <ArrowUp size={11} /> : <ArrowDown size={11} />;
  };

  const col = (label: string, key: SortKey) => (
    <th
      onClick={() => toggleSort(key)}
      style={{
        padding: "10px 12px",
        textAlign: "right",
        fontSize: 11,
        fontWeight: 600,
        color: sortKey === key ? "#e8ff47" : "#71717a",
        letterSpacing: "0.06em",
        textTransform: "uppercase",
        cursor: "pointer",
        userSelect: "none",
        whiteSpace: "nowrap",
      }}
    >
      <span style={{ display: "flex", alignItems: "center", justifyContent: "flex-end", gap: 4 }}>
        {label} <SortIcon k={key} />
      </span>
    </th>
  );

  return (
    <div>
      {/* Prompt filter */}
      <div style={{ display: "flex", gap: 6, marginBottom: 12 }}>
        {["short", "medium", "long", "all"].map((k) => (
          <button
            key={k}
            onClick={() => setFilter(k)}
            style={{
              padding: "4px 12px",
              borderRadius: 6,
              border: `1px solid ${filter === k ? "#e8ff47" : "rgba(255,255,255,0.07)"}`,
              background: filter === k ? "rgba(232,255,71,0.08)" : "transparent",
              color: filter === k ? "#e8ff47" : "#a1a1aa",
              fontSize: 12,
              cursor: "pointer",
              fontFamily: "inherit",
            }}
          >
            {k}
          </button>
        ))}
      </div>

      <div style={{ overflowX: "auto" }}>
        <table style={{ width: "100%", borderCollapse: "collapse" }}>
          <thead>
            <tr style={{ borderBottom: "1px solid rgba(255,255,255,0.07)" }}>
              <th style={{ padding: "10px 12px", textAlign: "left", fontSize: 11, fontWeight: 600, color: "#71717a", letterSpacing: "0.06em", textTransform: "uppercase" }}>
                Backend
              </th>
              <th style={{ padding: "10px 12px", textAlign: "left", fontSize: 11, fontWeight: 600, color: "#71717a", letterSpacing: "0.06em", textTransform: "uppercase" }}>
                Quantization
              </th>
              {col("TTFT (ms)", "ttft_ms")}
              {col("Tok/s ↑", "tokens_per_sec")}
              {col("RAM (MB)", "peak_ram_mb")}
              {col("PPL ↓", "perplexity")}
              {col("Bits", "quant_bits")}
            </tr>
          </thead>
          <tbody>
            {sorted.map((r, i) => {
              const color = BACKEND_COLORS[r.backend] ?? "#888";
              return (
                <tr
                  key={`${r.backend}-${r.quantization}-${r.prompt_key}-${i}`}
                  style={{
                    borderBottom: "1px solid rgba(255,255,255,0.04)",
                    transition: "background 0.1s",
                  }}
                  onMouseEnter={(e) => (e.currentTarget.style.background = "#18181b")}
                  onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
                >
                  <td style={{ padding: "10px 12px" }}>
                    <span
                      style={{
                        display: "inline-block",
                        padding: "2px 8px",
                        borderRadius: 4,
                        fontSize: 11,
                        fontWeight: 600,
                        background: `${color}18`,
                        color,
                      }}
                    >
                      {r.backend === "llama_cpp" ? "llama.cpp" : "MLX"}
                    </span>
                  </td>
                  <td style={{ padding: "10px 12px", fontSize: 13, color: "#f4f4f5" }}>
                    {r.quant_label}
                  </td>
                  <td style={{ padding: "10px 12px", textAlign: "right", fontSize: 13, color: "#a1a1aa" }}>
                    {r.ttft_ms.toFixed(1)}
                    {r.ttft_std_ms > 0 && (
                      <span style={{ fontSize: 11, color: "#71717a" }}>
                        {" "}±{r.ttft_std_ms.toFixed(1)}
                      </span>
                    )}
                  </td>
                  <td style={{ padding: "10px 12px", textAlign: "right", fontSize: 13, fontWeight: 600, color: "#4ade80" }}>
                    {r.tokens_per_sec.toFixed(1)}
                    {r.tps_std > 0 && (
                      <span style={{ fontSize: 11, color: "#71717a", fontWeight: 400 }}>
                        {" "}±{r.tps_std.toFixed(1)}
                      </span>
                    )}
                  </td>
                  <td style={{ padding: "10px 12px", textAlign: "right", fontSize: 13, color: "#a1a1aa" }}>
                    {r.peak_ram_mb.toFixed(0)}
                  </td>
                  <td style={{ padding: "10px 12px", textAlign: "right", fontSize: 13, color: "#60a5fa" }}>
                    {r.perplexity != null ? r.perplexity.toFixed(2) : "—"}
                  </td>
                  <td style={{ padding: "10px 12px", textAlign: "right", fontSize: 13, color: "#71717a" }}>
                    {r.quant_bits}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {!sorted.length && (
          <p style={{ textAlign: "center", padding: "2rem", color: "#71717a", fontSize: 13 }}>
            No results yet — run a benchmark first.
          </p>
        )}
      </div>
    </div>
  );
}

"use client";

import { useCallback, useEffect, useState } from "react";
import { Play, RefreshCw, Trash2, BarChart3, Table, GitBranch, Settings } from "lucide-react";
import MetricChart from "../components/MetricChart";
import ParetoChart from "../components/ParetoChart";
import ResultsTable from "../components/ResultsTable";
import RunProgress from "../components/RunProgress";
import type { BenchmarkResult, MetricKey, RunListItem } from "../lib/types";
import { METRIC_LABELS } from "../lib/types";
import { deleteRun, getRun, listRuns, startRun } from "../lib/api";

type Tab = "charts" | "pareto" | "table";

const CARD_STYLE = {
  background: "#111113",
  border: "1px solid rgba(255,255,255,0.07)",
  borderRadius: 12,
  padding: "1.25rem",
};

const SECTION_LABEL_STYLE = {
  fontSize: 10,
  fontWeight: 600,
  color: "#71717a",
  letterSpacing: "0.1em",
  textTransform: "uppercase" as const,
  marginBottom: "0.75rem",
};

export default function Home() {
  const [tab, setTab] = useState<Tab>("charts");
  const [promptKey, setPromptKey] = useState("medium");
  const [results, setResults] = useState<BenchmarkResult[]>([]);
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  // Run config state
  const [cfgBackend, setCfgBackend] = useState("both");
  const [cfgPerplexity, setCfgPerplexity] = useState(true);
  const [cfgNRuns, setCfgNRuns] = useState(5);
  const [cfgTokens, setCfgTokens] = useState(150);

  const fetchRuns = useCallback(async () => {
    try {
      const r = await listRuns();
      setRuns(r);
    } catch {
      // API not running yet
    }
  }, []);

  useEffect(() => {
    fetchRuns();
  }, [fetchRuns]);

  async function loadRun(runId: string) {
    setLoading(true);
    try {
      const detail = await getRun(runId);
      setResults(detail.results);
    } catch (e) {
      console.error(e);
    } finally {
      setLoading(false);
    }
  }

  async function handleStartRun() {
    try {
      const { run_id } = await startRun({
        backend: cfgBackend,
        quant_ids: [],
        prompt_keys: ["short", "medium", "long"],
        compute_perplexity: cfgPerplexity,
        n_runs: cfgNRuns,
        n_warmup: 2,
        max_new_tokens: cfgTokens,
      });
      setActiveRunId(run_id);
      setResults([]);
    } catch (e) {
      alert("Failed to start run — is the API server running? (uvicorn api.main:app --port 8787)");
    }
  }

  function handleNewResult(result: BenchmarkResult) {
    setResults((prev) => {
      const exists = prev.findIndex(
        (r) => r.backend === result.backend && r.quantization === result.quantization && r.prompt_key === result.prompt_key
      );
      if (exists >= 0) {
        const next = [...prev];
        next[exists] = result;
        return next;
      }
      return [...prev, result];
    });
  }

  function handleRunComplete() {
    fetchRuns();
    setActiveRunId(null);
  }

  async function handleDeleteRun(runId: string) {
    await deleteRun(runId);
    fetchRuns();
    if (results.length > 0) setResults([]);
  }

  const metrics: MetricKey[] = ["tokens_per_sec", "ttft_ms", "peak_ram_mb", "perplexity"];

  return (
    <div style={{ minHeight: "100vh", background: "#0a0a0b" }}>
      {/* ── Nav ── */}
      <nav
        style={{
          position: "sticky",
          top: 0,
          zIndex: 100,
          background: "rgba(10,10,11,0.9)",
          backdropFilter: "blur(16px)",
          borderBottom: "1px solid rgba(255,255,255,0.07)",
          padding: "0 2rem",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          height: 56,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <div
            style={{
              width: 28,
              height: 28,
              background: "#e8ff47",
              borderRadius: 6,
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
            }}
          >
            <BarChart3 size={14} color="#0a0a0b" />
          </div>
          <div>
            <div style={{ fontFamily: "'DM Serif Display', serif", fontSize: 15, color: "#f4f4f5" }}>
              llm-bench
            </div>
            <div style={{ fontSize: 10, color: "#71717a", letterSpacing: "0.04em" }}>
              Apple Silicon · llama.cpp + MLX
            </div>
          </div>
        </div>

        <div style={{ display: "flex", gap: 4 }}>
          {([["charts", BarChart3], ["pareto", GitBranch], ["table", Table]] as const).map(
            ([t, Icon]) => (
              <button
                key={t}
                onClick={() => setTab(t as Tab)}
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  padding: "6px 14px",
                  borderRadius: 6,
                  border: "none",
                  background: tab === t ? "#e8ff47" : "transparent",
                  color: tab === t ? "#0a0a0b" : "#a1a1aa",
                  fontSize: 13,
                  fontWeight: tab === t ? 600 : 400,
                  cursor: "pointer",
                  fontFamily: "inherit",
                  transition: "all 0.15s",
                }}
              >
                <Icon size={13} />
                {t.charAt(0).toUpperCase() + t.slice(1)}
              </button>
            )
          )}
        </div>
      </nav>

      <div style={{ maxWidth: 1100, margin: "0 auto", padding: "2rem" }}>
        <div style={{ display: "grid", gridTemplateColumns: "280px 1fr", gap: "1.5rem", alignItems: "start" }}>

          {/* ── Sidebar ── */}
          <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>

            {/* Run config */}
            <div style={CARD_STYLE}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: "1rem" }}>
                <Settings size={13} color="#71717a" />
                <span style={{ fontSize: 12, fontWeight: 600, color: "#a1a1aa", letterSpacing: "0.04em" }}>
                  RUN CONFIGURATION
                </span>
              </div>

              <label style={{ fontSize: 11, color: "#71717a", display: "block", marginBottom: 4 }}>Backend</label>
              <select
                value={cfgBackend}
                onChange={(e) => setCfgBackend(e.target.value)}
                style={{
                  width: "100%",
                  height: 36,
                  background: "#18181b",
                  border: "1px solid rgba(255,255,255,0.07)",
                  borderRadius: 6,
                  color: "#f4f4f5",
                  fontSize: 13,
                  padding: "0 10px",
                  marginBottom: "0.75rem",
                  fontFamily: "inherit",
                }}
              >
                <option value="both">Both (llama.cpp + MLX)</option>
                <option value="llama_cpp">llama.cpp only</option>
                <option value="mlx">MLX only</option>
              </select>

              <label style={{ fontSize: 11, color: "#71717a", display: "block", marginBottom: 4 }}>
                Timed runs (per config)
              </label>
              <input
                type="number"
                min={1}
                max={20}
                value={cfgNRuns}
                onChange={(e) => setCfgNRuns(Number(e.target.value))}
                style={{
                  width: "100%",
                  height: 36,
                  background: "#18181b",
                  border: "1px solid rgba(255,255,255,0.07)",
                  borderRadius: 6,
                  color: "#f4f4f5",
                  fontSize: 13,
                  padding: "0 10px",
                  marginBottom: "0.75rem",
                  fontFamily: "inherit",
                }}
              />

              <label style={{ fontSize: 11, color: "#71717a", display: "block", marginBottom: 4 }}>
                Max new tokens
              </label>
              <input
                type="number"
                min={10}
                max={512}
                value={cfgTokens}
                onChange={(e) => setCfgTokens(Number(e.target.value))}
                style={{
                  width: "100%",
                  height: 36,
                  background: "#18181b",
                  border: "1px solid rgba(255,255,255,0.07)",
                  borderRadius: 6,
                  color: "#f4f4f5",
                  fontSize: 13,
                  padding: "0 10px",
                  marginBottom: "0.75rem",
                  fontFamily: "inherit",
                }}
              />

              <label
                style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, color: "#a1a1aa", cursor: "pointer", marginBottom: "1rem" }}
              >
                <input
                  type="checkbox"
                  checked={cfgPerplexity}
                  onChange={(e) => setCfgPerplexity(e.target.checked)}
                  style={{ accentColor: "#e8ff47" }}
                />
                Compute perplexity (PPL)
              </label>

              <button
                onClick={handleStartRun}
                disabled={!!activeRunId}
                style={{
                  width: "100%",
                  height: 40,
                  background: activeRunId ? "rgba(232,255,71,0.2)" : "#e8ff47",
                  color: "#0a0a0b",
                  border: "none",
                  borderRadius: 8,
                  fontSize: 14,
                  fontWeight: 600,
                  cursor: activeRunId ? "not-allowed" : "pointer",
                  fontFamily: "inherit",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  gap: 8,
                  transition: "all 0.15s",
                }}
              >
                <Play size={14} />
                {activeRunId ? "Running..." : "Start Benchmark"}
              </button>
            </div>

            {/* Past runs */}
            <div style={CARD_STYLE}>
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: "0.75rem" }}>
                <span style={SECTION_LABEL_STYLE}>Past runs</span>
                <button
                  onClick={fetchRuns}
                  style={{ background: "none", border: "none", cursor: "pointer", color: "#71717a", padding: 0 }}
                >
                  <RefreshCw size={12} />
                </button>
              </div>
              {!runs.length && (
                <p style={{ fontSize: 12, color: "#71717a", textAlign: "center", padding: "1rem 0" }}>
                  No completed runs yet
                </p>
              )}
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {runs.map((run) => (
                  <div
                    key={run.run_id}
                    style={{
                      background: "#18181b",
                      border: "1px solid rgba(255,255,255,0.05)",
                      borderRadius: 8,
                      padding: "10px 12px",
                      cursor: "pointer",
                    }}
                    onClick={() => loadRun(run.run_id)}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start" }}>
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ fontSize: 11, fontWeight: 600, color: "#f4f4f5", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                          {run.run_id}
                        </div>
                        <div style={{ fontSize: 10, color: "#71717a", marginTop: 2 }}>
                          {run.n_results} results · {run.backends.join(", ")}
                        </div>
                      </div>
                      <button
                        onClick={(e) => { e.stopPropagation(); handleDeleteRun(run.run_id); }}
                        style={{ background: "none", border: "none", cursor: "pointer", color: "#71717a", padding: "0 0 0 8px", flexShrink: 0 }}
                      >
                        <Trash2 size={11} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* ── Main content ── */}
          <div>
            {/* Live run progress */}
            {activeRunId && (
              <RunProgress
                runId={activeRunId}
                onComplete={handleRunComplete}
                onNewResult={handleNewResult}
              />
            )}

            {/* Empty state */}
            {!results.length && !activeRunId && (
              <div
                style={{
                  ...CARD_STYLE,
                  textAlign: "center",
                  padding: "4rem 2rem",
                }}
              >
                <BarChart3 size={40} color="#222226" style={{ margin: "0 auto 1rem" }} />
                <div style={{ fontSize: 16, fontFamily: "'DM Serif Display', serif", color: "#f4f4f5", marginBottom: 8 }}>
                  No results loaded
                </div>
                <div style={{ fontSize: 13, color: "#71717a" }}>
                  Start a benchmark run or load a past run from the sidebar.
                </div>
              </div>
            )}

            {/* Charts */}
            {results.length > 0 && tab === "charts" && (
              <div>
                {/* Prompt selector */}
                <div style={{ display: "flex", gap: 6, marginBottom: "1.25rem" }}>
                  {["short", "medium", "long"].map((k) => (
                    <button
                      key={k}
                      onClick={() => setPromptKey(k)}
                      style={{
                        padding: "5px 14px",
                        borderRadius: 6,
                        border: `1px solid ${promptKey === k ? "#e8ff47" : "rgba(255,255,255,0.07)"}`,
                        background: promptKey === k ? "rgba(232,255,71,0.08)" : "transparent",
                        color: promptKey === k ? "#e8ff47" : "#a1a1aa",
                        fontSize: 12,
                        cursor: "pointer",
                        fontFamily: "inherit",
                      }}
                    >
                      {k} prompt
                    </button>
                  ))}
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "1rem" }}>
                  {metrics.map((m) => (
                    <div key={m} style={CARD_STYLE}>
                      <div style={SECTION_LABEL_STYLE}>{METRIC_LABELS[m]}</div>
                      <MetricChart results={results} metric={m} promptKey={promptKey} />
                    </div>
                  ))}
                </div>
              </div>
            )}

            {/* Pareto */}
            {results.length > 0 && tab === "pareto" && (
              <div style={CARD_STYLE}>
                <div style={SECTION_LABEL_STYLE}>Pareto Frontier — Speed vs Quality</div>
                <p style={{ fontSize: 12, color: "#71717a", marginBottom: "1rem" }}>
                  Each point is a (backend, quantization) config. Points on the Pareto frontier
                  are not dominated — no other config achieves both higher throughput AND lower perplexity.
                </p>
                <div style={{ display: "flex", gap: 6, marginBottom: "1rem" }}>
                  {["short", "medium", "long"].map((k) => (
                    <button
                      key={k}
                      onClick={() => setPromptKey(k)}
                      style={{
                        padding: "4px 12px",
                        borderRadius: 6,
                        border: `1px solid ${promptKey === k ? "#e8ff47" : "rgba(255,255,255,0.07)"}`,
                        background: promptKey === k ? "rgba(232,255,71,0.08)" : "transparent",
                        color: promptKey === k ? "#e8ff47" : "#a1a1aa",
                        fontSize: 12,
                        cursor: "pointer",
                        fontFamily: "inherit",
                      }}
                    >
                      {k}
                    </button>
                  ))}
                </div>
                <ParetoChart results={results} promptKey={promptKey} />
              </div>
            )}

            {/* Table */}
            {results.length > 0 && tab === "table" && (
              <div style={CARD_STYLE}>
                <div style={SECTION_LABEL_STYLE}>Full Results — click column headers to sort</div>
                <ResultsTable results={results} />
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

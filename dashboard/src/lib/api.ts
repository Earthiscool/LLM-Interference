import type { BenchmarkResult, ProgressEvent, RunDetail, RunListItem } from "./types";

const BASE = "/api";

export async function listRuns(): Promise<RunListItem[]> {
  const res = await fetch(`${BASE}/results`);
  if (!res.ok) throw new Error(`Failed to list runs: ${res.status}`);
  return res.json();
}

export async function getRun(runId: string): Promise<RunDetail> {
  const res = await fetch(`${BASE}/results/${runId}`);
  if (!res.ok) throw new Error(`Failed to get run: ${res.status}`);
  return res.json();
}

export async function deleteRun(runId: string): Promise<void> {
  await fetch(`${BASE}/results/${runId}`, { method: "DELETE" });
}

export async function startRun(opts: {
  backend: string;
  quant_ids: string[];
  prompt_keys: string[];
  compute_perplexity: boolean;
  n_runs: number;
  n_warmup: number;
  max_new_tokens: number;
}): Promise<{ run_id: string }> {
  const res = await fetch(`${BASE}/run`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(opts),
  });
  if (!res.ok) throw new Error(`Failed to start run: ${res.status}`);
  return res.json();
}

export function subscribeToRun(
  runId: string,
  onEvent: (event: ProgressEvent) => void,
  onDone: () => void,
  onError: (err: string) => void
): () => void {
  const es = new EventSource(`${BASE}/stream/${runId}`);

  es.onmessage = (e) => {
    try {
      const event: ProgressEvent = JSON.parse(e.data);
      onEvent(event);
      if (event.type === "complete" || event.type === "error") {
        es.close();
        if (event.type === "complete") onDone();
        else onError(event.message);
      }
    } catch {
      // ignore malformed events
    }
  };

  es.onerror = () => {
    es.close();
    onError("SSE connection dropped");
  };

  return () => es.close();
}

export async function getConfig(): Promise<Record<string, unknown>> {
  const res = await fetch(`${BASE}/config`);
  if (!res.ok) throw new Error("Failed to load config");
  return res.json();
}

// ── Data helpers ─────────────────────────────────────────────────────────────

export function filterByPrompt(
  results: BenchmarkResult[],
  promptKey: string
): BenchmarkResult[] {
  return results.filter((r) => r.prompt_key === promptKey);
}

export function groupByBackendQuant(
  results: BenchmarkResult[]
): Map<string, BenchmarkResult> {
  const map = new Map<string, BenchmarkResult>();
  for (const r of results) {
    map.set(`${r.backend}/${r.quantization}`, r);
  }
  return map;
}

export function buildChartData(
  results: BenchmarkResult[],
  metricKey: keyof BenchmarkResult
): { name: string; llama_cpp?: number; mlx?: number }[] {
  // Group by quant_bits, separate by backend
  const byBits = new Map<number, { llama_cpp?: number; mlx?: number; label: string }>();

  for (const r of results) {
    const existing = byBits.get(r.quant_bits) ?? { label: `${r.quant_bits}-bit` };
    const val = r[metricKey];
    if (typeof val === "number" && !isNaN(val)) {
      existing[r.backend as "llama_cpp" | "mlx"] = val;
    }
    byBits.set(r.quant_bits, existing);
  }

  return Array.from(byBits.entries())
    .sort(([a], [b]) => a - b)
    .map(([, v]) => ({ name: v.label, llama_cpp: v.llama_cpp, mlx: v.mlx }));
}

export function buildParetoData(
  results: BenchmarkResult[]
): { x: number; y: number; label: string; backend: string; bits: number }[] {
  return results
    .filter((r) => r.perplexity != null && !isNaN(r.perplexity!))
    .map((r) => ({
      x: r.tokens_per_sec,
      y: r.perplexity!,
      label: `${r.backend}/${r.quant_label}`,
      backend: r.backend,
      bits: r.quant_bits,
    }));
}

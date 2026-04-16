export interface BenchmarkResult {
  backend: "llama_cpp" | "mlx";
  model_name: string;
  quantization: string;
  quant_label: string;
  quant_bits: number;
  prompt_key: "short" | "medium" | "long";
  ttft_ms: number;
  ttft_std_ms: number;
  tokens_per_sec: number;
  tps_std: number;
  total_tokens_generated: number;
  generation_time_ms: number;
  peak_ram_mb: number;
  model_size_mb: number;
  perplexity: number | null;
  n_warmup: number;
  n_runs: number;
  prompt_tokens: number;
  timestamp: string;
  efficiency_score: number;
}

export interface RunDetail {
  run_id: string;
  timestamp: string;
  config_path: string;
  results: BenchmarkResult[];
}

export interface RunListItem {
  run_id: string;
  timestamp: string;
  n_results: number;
  backends: string[];
  quantizations: string[];
}

export interface ProgressEvent {
  type: "progress" | "result" | "complete" | "error" | "ping";
  run_id: string;
  config_key: string;
  status: string;
  progress: number;
  message: string;
  result?: BenchmarkResult;
}

export type MetricKey = "ttft_ms" | "tokens_per_sec" | "peak_ram_mb" | "perplexity";

export const METRIC_LABELS: Record<MetricKey, string> = {
  ttft_ms: "Time to First Token (ms)",
  tokens_per_sec: "Throughput (tokens/sec)",
  peak_ram_mb: "Peak RAM (MB)",
  perplexity: "Perplexity (WikiText-2)",
};

export const METRIC_LOWER_IS_BETTER: Record<MetricKey, boolean> = {
  ttft_ms: true,
  tokens_per_sec: false,
  peak_ram_mb: true,
  perplexity: true,
};

export const BACKEND_COLORS: Record<string, string> = {
  llama_cpp: "#e8ff47",
  mlx: "#60a5fa",
};

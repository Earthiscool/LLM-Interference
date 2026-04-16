"""
metrics.py — Core data structures and measurement utilities for llm-bench.

Design principles:
- BenchmarkResult is the single source of truth for all run data
- RAMMonitor samples peak RSS at 50ms intervals in a background thread
- Statistical helpers enforce proper warmup + multi-run methodology
"""
from __future__ import annotations

import json
import os
import statistics
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    # Identity
    backend: str            # "llama_cpp" | "mlx"
    model_name: str         # human-readable, e.g. "Llama-3.2-3B-Instruct"
    quantization: str       # "Q4_K_M" | "mlx_4bit" | etc.
    quant_label: str        # human-readable label for charts
    quant_bits: int         # effective bit depth (2, 3, 4, 5, 6, 8, 16)
    prompt_key: str         # "short" | "medium" | "long"

    # ── Latency ──────────────────────────────────────────────────────────────
    ttft_ms: float          # time to first token (ms), mean over n_runs
    ttft_std_ms: float = 0.0

    # ── Throughput ───────────────────────────────────────────────────────────
    tokens_per_sec: float = 0.0
    tps_std: float = 0.0
    total_tokens_generated: int = 0
    generation_time_ms: float = 0.0  # wall time from first to last token

    # ── Memory ───────────────────────────────────────────────────────────────
    peak_ram_mb: float = 0.0         # peak RSS delta during inference
    model_size_mb: float = 0.0       # size of model file on disk

    # ── Quality ──────────────────────────────────────────────────────────────
    perplexity: Optional[float] = None   # WikiText-2 PPL, lower = better

    # ── Run metadata ─────────────────────────────────────────────────────────
    n_warmup: int = 2
    n_runs: int = 5
    prompt_tokens: int = 0
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @property
    def efficiency_score(self) -> float:
        """Composite score: high throughput + low perplexity + low RAM.
        Used for Pareto frontier analysis. Higher = better."""
        if self.perplexity is None or self.perplexity <= 0:
            return 0.0
        # Normalise: tps reward, ppl penalty, ram penalty (rough scale)
        return self.tokens_per_sec / (self.perplexity * (self.peak_ram_mb / 1000 + 1))


@dataclass
class RunSummary:
    """Aggregated summary across all BenchmarkResults in a run."""
    run_id: str
    timestamp: str
    results: list[BenchmarkResult]
    config_path: str = ""

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "timestamp": self.timestamp,
            "config_path": self.config_path,
            "results": [r.to_dict() for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ─────────────────────────────────────────────────────────────────────────────
# RAM monitoring
# ─────────────────────────────────────────────────────────────────────────────

class RAMMonitor:
    """
    Background thread that samples peak RSS memory every POLL_INTERVAL_S seconds.

    Usage (context manager — recommended):
        with RAMMonitor() as mon:
            run_inference(...)
        peak_delta = mon.delta_mb

    Usage (manual):
        mon = RAMMonitor()
        mon.start()
        run_inference(...)
        peak_mb = mon.stop()
    """

    POLL_INTERVAL_S: float = 0.05  # 50 ms

    def __init__(self, pid: Optional[int] = None):
        import psutil
        self._proc = psutil.Process(pid or os.getpid())
        self._baseline_mb: float = 0.0
        self.peak_mb: float = 0.0
        self._running: bool = False
        self._thread: Optional[threading.Thread] = None

    # ── Context manager ───────────────────────────────────────────────────────

    def __enter__(self) -> "RAMMonitor":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ── Manual API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        import psutil
        try:
            self._baseline_mb = self._proc.memory_info().rss / 1024 ** 2
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            self._baseline_mb = 0.0
        self.peak_mb = self._baseline_mb
        self._running = True
        self._thread = threading.Thread(target=self._poll, daemon=True, name="ram-monitor")
        self._thread.start()

    def stop(self) -> float:
        """Stop monitoring and return peak RSS in MB (absolute, not delta)."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)
        return self.peak_mb

    # ── Internal ──────────────────────────────────────────────────────────────

    def _poll(self) -> None:
        import psutil
        while self._running:
            try:
                mb = self._proc.memory_info().rss / 1024 ** 2
                if mb > self.peak_mb:
                    self.peak_mb = mb
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                break
            time.sleep(self.POLL_INTERVAL_S)

    @property
    def delta_mb(self) -> float:
        """Peak memory increase over baseline (model load + inference overhead)."""
        return max(0.0, self.peak_mb - self._baseline_mb)


# ─────────────────────────────────────────────────────────────────────────────
# Statistical helpers
# ─────────────────────────────────────────────────────────────────────────────

def run_timed(
    fn: Callable[[], tuple[float, float, int]],
    n_warmup: int = 2,
    n_runs: int = 5,
) -> tuple[float, float, float, float, int]:
    """
    Run `fn` with warmup, collect timing stats.

    fn must return: (ttft_ms, total_time_ms, n_tokens_generated)

    Returns: (mean_ttft_ms, std_ttft_ms, mean_tps, std_tps, last_n_tokens)
    """
    # Warmup — discard these runs entirely
    for _ in range(n_warmup):
        fn()

    ttft_samples: list[float] = []
    tps_samples: list[float] = []
    last_n = 0

    for _ in range(n_runs):
        ttft_ms, total_ms, n_tokens = fn()
        ttft_samples.append(ttft_ms)
        tps = (n_tokens / (total_ms / 1000.0)) if total_ms > 0 else 0.0
        tps_samples.append(tps)
        last_n = n_tokens

    mean_ttft = statistics.mean(ttft_samples)
    std_ttft = statistics.stdev(ttft_samples) if len(ttft_samples) > 1 else 0.0
    mean_tps = statistics.mean(tps_samples)
    std_tps = statistics.stdev(tps_samples) if len(tps_samples) > 1 else 0.0

    return mean_ttft, std_ttft, mean_tps, std_tps, last_n


def file_size_mb(path: str) -> float:
    """Return file size in MB, 0.0 if file not found."""
    try:
        return os.path.getsize(path) / 1024 ** 2
    except OSError:
        return 0.0

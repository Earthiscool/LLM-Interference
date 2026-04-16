"""
models.py — Pydantic request/response schemas for the llm-bench API.
"""
from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class BenchmarkRequest(BaseModel):
    backend: str = Field(default="both", description="llama_cpp | mlx | both")
    quant_ids: list[str] = Field(default=[], description="Empty = run all quantizations")
    prompt_keys: list[str] = Field(default=["short", "medium", "long"])
    compute_perplexity: bool = True
    n_runs: int = Field(default=5, ge=1, le=20)
    n_warmup: int = Field(default=2, ge=0, le=5)
    max_new_tokens: int = Field(default=150, ge=10, le=512)


class ProgressEvent(BaseModel):
    type: str               # "progress" | "result" | "complete" | "error"
    run_id: str
    config_key: str = ""    # e.g. "llama_cpp/Q4_K_M"
    status: str = ""        # "loading" | "perplexity" | "bench_medium" | "done"
    progress: float = 0.0   # 0.0 – 1.0
    message: str = ""
    result: Optional[dict] = None


class RunListItem(BaseModel):
    run_id: str
    timestamp: str
    n_results: int
    backends: list[str]
    quantizations: list[str]


class RunDetail(BaseModel):
    run_id: str
    timestamp: str
    config_path: str
    results: list[dict]

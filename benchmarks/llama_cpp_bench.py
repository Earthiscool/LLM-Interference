"""
llama_cpp_bench.py — llama-cpp-python benchmarker with Metal backend.

Downloads GGUF model files from HuggingFace Hub on first run,
then runs timed generation with full Apple Silicon Metal offload.

Key design decisions:
- n_gpu_layers=-1: offload all layers to Metal GPU
- stream=True: required to measure time-to-first-token accurately
- Model is loaded once per quantization config and reused across prompt keys
- Each timed fn() returns (ttft_ms, total_time_ms, n_tokens) for run_timed()
"""
from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Callable, Iterator

from .metrics import BenchmarkResult, RAMMonitor, file_size_mb, run_timed
from .perplexity import compute_perplexity_llama_cpp, load_wikitext2_corpus


# ─────────────────────────────────────────────────────────────────────────────
# Model download
# ─────────────────────────────────────────────────────────────────────────────

MODELS_DIR = Path(__file__).parent.parent / "models" / "gguf"


def download_gguf(repo_id: str, filename: str) -> Path:
    """
    Download a GGUF file from HuggingFace Hub if not already cached.
    Returns the local path to the file.
    """
    from huggingface_hub import hf_hub_download

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    local_path = MODELS_DIR / filename

    if local_path.exists():
        return local_path

    print(f"  → Downloading {filename} from {repo_id}...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(MODELS_DIR),
        local_dir_use_symlinks=False,
    )
    return Path(downloaded)


# ─────────────────────────────────────────────────────────────────────────────
# Timed generation
# ─────────────────────────────────────────────────────────────────────────────

def _make_generate_fn(
    llm,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> Callable[[], tuple[float, float, int]]:
    """
    Returns a zero-argument callable that runs one generation pass.
    The callable returns (ttft_ms, total_time_ms, n_tokens_generated).

    Uses streaming so we can precisely timestamp the first token.
    """

    def _generate() -> tuple[float, float, int]:
        ttft_ms: float | None = None
        n_tokens: int = 0
        output_text: str = ""

        t_start = time.perf_counter()

        for chunk in llm(
            prompt,
            max_tokens=max_new_tokens,
            temperature=temperature,
            stream=True,
            echo=False,
        ):
            t_now = time.perf_counter()
            if ttft_ms is None:
                ttft_ms = (t_now - t_start) * 1000.0
            text_piece = chunk["choices"][0]["text"]
            output_text += text_piece
            n_tokens += 1  # each stream chunk ≈ 1 token

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0

        # Recount using the tokenizer for accuracy
        try:
            n_tokens = len(llm.tokenize(output_text.encode("utf-8", errors="replace")))
        except Exception:
            pass  # fall back to chunk count

        return ttft_ms or total_ms, total_ms, n_tokens

    return _generate


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmarker
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_llama_cpp(
    quant_cfg: dict,
    prompts: dict[str, str],
    model_name: str,
    hf_repo: str,
    n_gpu_layers: int,
    n_ctx: int,
    n_warmup: int,
    n_runs: int,
    max_new_tokens: int,
    temperature: float,
    compute_perplexity: bool,
    perplexity_n_tokens: int,
    progress_callback=None,
) -> list[BenchmarkResult]:
    """
    Run the full benchmark suite for one llama.cpp quantization config.

    Returns one BenchmarkResult per prompt key.
    """
    from llama_cpp import Llama

    quant_id = quant_cfg["id"]
    quant_label = quant_cfg["label"]
    quant_bits = quant_cfg["bits"]
    filename = quant_cfg["file"]

    # ── Download ──────────────────────────────────────────────────────────────
    model_path = download_gguf(hf_repo, filename)
    model_mb = file_size_mb(str(model_path))

    if progress_callback:
        progress_callback(f"llama_cpp/{quant_id}", "loading", 0.0)

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\n  Loading {quant_label} ({model_mb:.0f} MB)...")
    with RAMMonitor() as load_monitor:
        llm = Llama(
            model_path=str(model_path),
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            verbose=False,
        )
    load_ram_delta = load_monitor.delta_mb

    # ── Perplexity (once per quant config) ───────────────────────────────────
    # Requires a separate Llama instance with logits_all=True — the benchmark
    # model is loaded with logits_all=False (default) for speed.
    ppl: float | None = None
    if compute_perplexity:
        if progress_callback:
            progress_callback(f"llama_cpp/{quant_id}", "perplexity", 0.1)
        corpus = load_wikitext2_corpus(perplexity_n_tokens)
        print("  Computing PPL (logits_all model)...")
        llm_ppl = Llama(
            model_path=str(model_path),
            n_gpu_layers=n_gpu_layers,
            n_ctx=n_ctx,
            logits_all=True,
            verbose=False,
        )
        ppl = compute_perplexity_llama_cpp(llm_ppl, corpus)
        del llm_ppl
        print(f"  PPL={ppl:.2f}" if ppl == ppl else "  PPL=NaN")  # NaN check

    results: list[BenchmarkResult] = []

    # ── Benchmark each prompt ─────────────────────────────────────────────────
    for i, (prompt_key, prompt_text) in enumerate(prompts.items()):
        if progress_callback:
            progress = 0.2 + (i / len(prompts)) * 0.8
            progress_callback(f"llama_cpp/{quant_id}", f"bench_{prompt_key}", progress)

        print(f"  [{prompt_key}] warming up + benchmarking...")

        # Count prompt tokens
        try:
            prompt_tokens = len(llm.tokenize(prompt_text.encode()))
        except Exception:
            prompt_tokens = 0

        generate_fn = _make_generate_fn(llm, prompt_text, max_new_tokens, temperature)

        # Measure RAM during actual timed inference
        with RAMMonitor() as infer_monitor:
            mean_ttft, std_ttft, mean_tps, std_tps, n_tokens = run_timed(
                generate_fn, n_warmup=n_warmup, n_runs=n_runs
            )
        infer_ram = infer_monitor.delta_mb

        # Total generation time from tps (approximate)
        gen_time_ms = (n_tokens / mean_tps * 1000.0) if mean_tps > 0 else 0.0

        results.append(BenchmarkResult(
            backend="llama_cpp",
            model_name=model_name,
            quantization=quant_id,
            quant_label=quant_label,
            quant_bits=quant_bits,
            prompt_key=prompt_key,
            ttft_ms=mean_ttft,
            ttft_std_ms=std_ttft,
            tokens_per_sec=mean_tps,
            tps_std=std_tps,
            total_tokens_generated=n_tokens,
            generation_time_ms=gen_time_ms,
            peak_ram_mb=load_ram_delta + infer_ram,
            model_size_mb=model_mb,
            perplexity=ppl,
            n_warmup=n_warmup,
            n_runs=n_runs,
            prompt_tokens=prompt_tokens,
        ))

        print(
            f"  ✓ TTFT={mean_ttft:.1f}±{std_ttft:.1f}ms  "
            f"TPS={mean_tps:.1f}±{std_tps:.1f}  "
            f"RAM={load_ram_delta + infer_ram:.0f}MB"
        )

    # Clean up model from memory
    del llm

    if progress_callback:
        progress_callback(f"llama_cpp/{quant_id}", "done", 1.0)

    return results

"""
mlx_bench.py — MLX (Apple's ML framework) benchmarker.

MLX runs natively on Apple Silicon unified memory — no CUDA, no Metal
translation layer needed. mlx-lm handles model loading and generation.

Quantization options:
- 4-bit:  mlx-community/Llama-3.2-3B-Instruct-4bit
- 8-bit:  mlx-community/Llama-3.2-3B-Instruct-8bit
- BF16:   mlx-community/Llama-3.2-3B-Instruct  (base, float16)

Key design decisions:
- stream_generate used for TTFT measurement (yields tokens as they arrive)
- Model is loaded once per quant config, reused across all prompt keys
- mx.eval() called before timing to ensure lazy evaluation is resolved
"""
from __future__ import annotations

import time
from typing import Callable

from .metrics import BenchmarkResult, RAMMonitor, run_timed
from .perplexity import compute_perplexity_mlx, load_wikitext2_corpus


# ─────────────────────────────────────────────────────────────────────────────
# Timed generation
# ─────────────────────────────────────────────────────────────────────────────

def _make_generate_fn(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
) -> Callable[[], tuple[float, float, int]]:
    """
    Returns a zero-argument callable for one MLX generation pass.
    Returns (ttft_ms, total_time_ms, n_tokens_generated).
    """

    def _generate() -> tuple[float, float, int]:
        import mlx.core as mx
        from mlx_lm import stream_generate

        ttft_ms: float | None = None
        n_tokens: int = 0

        t_start = time.perf_counter()

        for response in stream_generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=max_new_tokens,
            sampler=None,  # greedy decoding (equivalent to temperature=0)
        ):
            t_now = time.perf_counter()
            if ttft_ms is None:
                ttft_ms = (t_now - t_start) * 1000.0
            n_tokens += 1

        # Force evaluation of any pending MLX lazy ops
        mx.eval()

        t_end = time.perf_counter()
        total_ms = (t_end - t_start) * 1000.0

        return ttft_ms or total_ms, total_ms, n_tokens

    return _generate


# ─────────────────────────────────────────────────────────────────────────────
# Warm-up helper — resolves MLX graph compilation on first run
# ─────────────────────────────────────────────────────────────────────────────

def _mlx_warmup(model, tokenizer, n_warmup: int = 2) -> None:
    """
    MLX JIT-compiles computation graphs on the first forward pass.
    Run a short generation to pay that cost before any timed runs.
    """
    from mlx_lm import stream_generate
    for _ in range(n_warmup):
        for _ in stream_generate(model, tokenizer, prompt="Hello", max_tokens=10, sampler=None):
            pass


# ─────────────────────────────────────────────────────────────────────────────
# Main benchmarker
# ─────────────────────────────────────────────────────────────────────────────

def benchmark_mlx(
    quant_cfg: dict,
    prompts: dict[str, str],
    model_name: str,
    n_warmup: int,
    n_runs: int,
    max_new_tokens: int,
    temperature: float,
    compute_perplexity: bool,
    perplexity_n_tokens: int,
    progress_callback=None,
) -> list[BenchmarkResult]:
    """
    Run the full benchmark suite for one MLX quantization config.
    Returns one BenchmarkResult per prompt key.
    """
    import mlx.core as mx
    from mlx_lm import load

    quant_id = quant_cfg["id"]
    quant_label = quant_cfg["label"]
    quant_bits = quant_cfg["bits"]
    repo = quant_cfg["repo"]

    if progress_callback:
        progress_callback(f"mlx/{quant_id}", "loading", 0.0)

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\n  Loading MLX {quant_label} from {repo}...")
    with RAMMonitor() as load_monitor:
        model, tokenizer = load(repo)
        # Force eager evaluation of model weights
        mx.eval(model.parameters())
    load_ram_delta = load_monitor.delta_mb

    # ── Warm up MLX graph compilation ─────────────────────────────────────────
    print("  Warming up MLX computation graph...")
    _mlx_warmup(model, tokenizer, n_warmup=2)

    # ── Perplexity ────────────────────────────────────────────────────────────
    ppl: float | None = None
    if compute_perplexity:
        if progress_callback:
            progress_callback(f"mlx/{quant_id}", "perplexity", 0.1)
        corpus = load_wikitext2_corpus(perplexity_n_tokens)
        ppl = compute_perplexity_mlx(model, tokenizer, corpus)
        print(f"  PPL={ppl:.2f}" if ppl == ppl else "  PPL=NaN")

    results: list[BenchmarkResult] = []

    # ── Benchmark each prompt ─────────────────────────────────────────────────
    for i, (prompt_key, prompt_text) in enumerate(prompts.items()):
        if progress_callback:
            progress = 0.2 + (i / len(prompts)) * 0.8
            progress_callback(f"mlx/{quant_id}", f"bench_{prompt_key}", progress)

        print(f"  [{prompt_key}] benchmarking...")

        # Prompt token count
        try:
            prompt_tokens = len(tokenizer.encode(prompt_text))
        except Exception:
            prompt_tokens = 0

        generate_fn = _make_generate_fn(model, tokenizer, prompt_text, max_new_tokens, temperature)

        with RAMMonitor() as infer_monitor:
            mean_ttft, std_ttft, mean_tps, std_tps, n_tokens = run_timed(
                generate_fn, n_warmup=0, n_runs=n_runs  # warmup already done above
            )
        infer_ram = infer_monitor.delta_mb

        gen_time_ms = (n_tokens / mean_tps * 1000.0) if mean_tps > 0 else 0.0

        results.append(BenchmarkResult(
            backend="mlx",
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
            model_size_mb=0.0,  # MLX downloads to HF cache, size varies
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

    # Free model from unified memory
    del model

    if progress_callback:
        progress_callback(f"mlx/{quant_id}", "done", 1.0)

    return results

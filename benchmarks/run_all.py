"""
run_all.py — CLI orchestrator for llm-bench.

Usage:
    python -m benchmarks.run_all                        # full run, all backends
    python -m benchmarks.run_all --backend llama_cpp    # llama.cpp only
    python -m benchmarks.run_all --backend mlx          # MLX only
    python -m benchmarks.run_all --quant Q4_K_M         # specific quant
    python -m benchmarks.run_all --no-perplexity        # skip PPL (faster)
    python -m benchmarks.run_all --config custom.yaml   # custom config

Results are saved to results/<run_id>.json and results/<run_id>.csv
"""
from __future__ import annotations

import csv
import json
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich import box
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table
from rich.text import Text

from .metrics import BenchmarkResult, RunSummary

app = typer.Typer(add_completion=False, pretty_exceptions_enable=False)
console = Console()

CONFIG_PATH = Path(__file__).parent.parent / "config" / "benchmarks.yaml"
RESULTS_DIR = Path(__file__).parent.parent / "results"


# ─────────────────────────────────────────────────────────────────────────────
# Config loading
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Results persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_results(summary: RunSummary, results_dir: Path) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)

    json_path = results_dir / f"{summary.run_id}.json"
    csv_path = results_dir / f"{summary.run_id}.csv"

    # JSON
    json_path.write_text(summary.to_json())

    # CSV — flatten each result to a row
    if summary.results:
        fieldnames = list(summary.results[0].to_dict().keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in summary.results:
                writer.writerow(r.to_dict())

    return json_path, csv_path


# ─────────────────────────────────────────────────────────────────────────────
# Rich results table
# ─────────────────────────────────────────────────────────────────────────────

def build_summary_table(results: list[BenchmarkResult]) -> Table:
    table = Table(
        title="Benchmark Results",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )

    table.add_column("Backend", style="bold")
    table.add_column("Quant", style="yellow")
    table.add_column("Prompt")
    table.add_column("TTFT (ms)", justify="right")
    table.add_column("TPS", justify="right", style="green")
    table.add_column("RAM (MB)", justify="right", style="magenta")
    table.add_column("PPL", justify="right", style="cyan")

    for r in results:
        ppl_str = f"{r.perplexity:.2f}" if r.perplexity and r.perplexity == r.perplexity else "—"
        ttft_str = f"{r.ttft_ms:.1f} ±{r.ttft_std_ms:.1f}"
        tps_str = f"{r.tokens_per_sec:.1f} ±{r.tps_std:.1f}"

        table.add_row(
            r.backend,
            r.quant_label,
            r.prompt_key,
            ttft_str,
            tps_str,
            f"{r.peak_ram_mb:.0f}",
            ppl_str,
        )

    return table


def build_pareto_summary(results: list[BenchmarkResult]) -> Table:
    """Show the Pareto-efficient configs (best TPS for each PPL tier)."""
    # Group by (backend, quant) — use medium prompt as representative
    medium_results = [r for r in results if r.prompt_key == "medium"]
    if not medium_results:
        medium_results = results

    table = Table(
        title="Pareto Summary — Speed vs Quality (medium prompt)",
        box=box.SIMPLE_HEAVY,
        header_style="bold magenta",
    )
    table.add_column("Rank", justify="center")
    table.add_column("Config", style="bold")
    table.add_column("Bits", justify="center")
    table.add_column("TPS ↑", justify="right", style="green")
    table.add_column("PPL ↓", justify="right", style="cyan")
    table.add_column("RAM (MB)", justify="right", style="magenta")
    table.add_column("Efficiency", justify="right")

    sorted_results = sorted(medium_results, key=lambda r: r.tokens_per_sec, reverse=True)

    for i, r in enumerate(sorted_results, 1):
        ppl_str = f"{r.perplexity:.2f}" if r.perplexity and r.perplexity == r.perplexity else "—"
        eff = f"{r.efficiency_score:.3f}" if r.efficiency_score else "—"
        label = f"{r.backend}/{r.quant_label}"
        table.add_row(str(i), label, str(r.quant_bits), f"{r.tokens_per_sec:.1f}", ppl_str, f"{r.peak_ram_mb:.0f}", eff)

    return table


# ─────────────────────────────────────────────────────────────────────────────
# CLI entrypoint
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def main(
    config: Path = typer.Option(CONFIG_PATH, "--config", "-c", help="Path to benchmarks.yaml"),
    backend: Optional[str] = typer.Option(None, "--backend", "-b", help="llama_cpp | mlx | both"),
    quant: Optional[str] = typer.Option(None, "--quant", "-q", help="Run only this quantization ID"),
    no_perplexity: bool = typer.Option(False, "--no-perplexity", help="Skip perplexity computation"),
    prompt_key: Optional[str] = typer.Option(None, "--prompt", "-p", help="short | medium | long | all"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print plan without running"),
) -> None:
    cfg = load_config(config)

    model_name: str = cfg["model"]["name"]
    hf_gguf_repo: str = cfg["model"]["hf_gguf_repo"]
    bench_cfg: dict = cfg["benchmark"]
    n_warmup: int = bench_cfg["n_warmup"]
    n_runs: int = bench_cfg["n_runs"]
    max_new_tokens: int = bench_cfg["max_new_tokens"]
    temperature: float = bench_cfg["temperature"]
    compute_ppl: bool = bench_cfg["compute_perplexity"] and not no_perplexity
    ppl_tokens: int = bench_cfg["perplexity_n_tokens"]

    # Filter prompts
    all_prompts = {k: v["text"] for k, v in bench_cfg["prompts"].items()}
    if prompt_key and prompt_key != "all":
        if prompt_key not in all_prompts:
            console.print(f"[red]Unknown prompt key: {prompt_key}. Choose from: {list(all_prompts.keys())}[/red]")
            raise typer.Exit(1)
        prompts = {prompt_key: all_prompts[prompt_key]}
    else:
        prompts = all_prompts

    # Filter backends
    run_llama = cfg["backends"]["llama_cpp"]["enabled"] and backend in (None, "both", "llama_cpp")
    run_mlx = cfg["backends"]["mlx"]["enabled"] and backend in (None, "both", "mlx")

    # Filter quants
    llama_quants = cfg["backends"]["llama_cpp"]["quantizations"]
    mlx_quants = cfg["backends"]["mlx"]["quantizations"]
    if quant:
        llama_quants = [q for q in llama_quants if q["id"] == quant]
        mlx_quants = [q for q in mlx_quants if q["id"] == quant]

    total_configs = (len(llama_quants) if run_llama else 0) + (len(mlx_quants) if run_mlx else 0)

    # ── Print plan ────────────────────────────────────────────────────────────
    console.print(Panel.fit(
        f"[bold cyan]llm-bench[/bold cyan] — LLM Inference Benchmarking Suite\n"
        f"[dim]Model:[/dim] {model_name}  "
        f"[dim]Configs:[/dim] {total_configs}  "
        f"[dim]Prompts:[/dim] {list(prompts.keys())}  "
        f"[dim]Runs:[/dim] {n_warmup}w + {n_runs}r  "
        f"[dim]PPL:[/dim] {'yes' if compute_ppl else 'no'}",
        border_style="cyan",
    ))

    if dry_run:
        console.print("\n[yellow]Dry run — exiting.[/yellow]")
        raise typer.Exit(0)

    all_results: list[BenchmarkResult] = []
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    )

    with progress:
        overall_task = progress.add_task("[cyan]Overall progress", total=total_configs)

        # ── llama.cpp ──────────────────────────────────────────────────────────
        if run_llama:
            from .llama_cpp_bench import benchmark_llama_cpp

            llama_cfg = cfg["backends"]["llama_cpp"]
            for quant_config in llama_quants:
                desc = f"[yellow]llama.cpp[/yellow] {quant_config['label']}"
                task = progress.add_task(desc, total=1)

                def _cb(key, status, pct, _task=task):
                    progress.update(_task, completed=pct)

                try:
                    results = benchmark_llama_cpp(
                        quant_cfg=quant_config,
                        prompts=prompts,
                        model_name=model_name,
                        hf_repo=hf_gguf_repo,
                        n_gpu_layers=llama_cfg["n_gpu_layers"],
                        n_ctx=llama_cfg["n_ctx"],
                        n_warmup=n_warmup,
                        n_runs=n_runs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        compute_perplexity=compute_ppl,
                        perplexity_n_tokens=ppl_tokens,
                        progress_callback=_cb,
                    )
                    all_results.extend(results)
                except Exception as exc:
                    console.print(f"[red]llama.cpp/{quant_config['id']} failed: {exc}[/red]")

                progress.update(task, completed=1)
                progress.update(overall_task, advance=1)

        # ── MLX ───────────────────────────────────────────────────────────────
        if run_mlx:
            from .mlx_bench import benchmark_mlx

            for quant_config in mlx_quants:
                desc = f"[green]mlx[/green] {quant_config['label']}"
                task = progress.add_task(desc, total=1)

                def _cb(key, status, pct, _task=task):
                    progress.update(_task, completed=pct)

                try:
                    results = benchmark_mlx(
                        quant_cfg=quant_config,
                        prompts=prompts,
                        model_name=model_name,
                        n_warmup=n_warmup,
                        n_runs=n_runs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        compute_perplexity=compute_ppl,
                        perplexity_n_tokens=ppl_tokens,
                        progress_callback=_cb,
                    )
                    all_results.extend(results)
                except Exception as exc:
                    console.print(f"[red]mlx/{quant_config['id']} failed: {exc}[/red]")

                progress.update(task, completed=1)
                progress.update(overall_task, advance=1)

    # ── Save results ──────────────────────────────────────────────────────────
    summary = RunSummary(
        run_id=run_id,
        timestamp=datetime.now().isoformat(),
        results=all_results,
        config_path=str(config),
    )

    json_path, csv_path = save_results(summary, RESULTS_DIR)

    # ── Print summary ─────────────────────────────────────────────────────────
    console.print()
    console.print(build_summary_table(all_results))
    console.print()
    console.print(build_pareto_summary(all_results))
    console.print()
    console.print(f"[dim]Results saved:[/dim]")
    console.print(f"  JSON → {json_path}")
    console.print(f"  CSV  → {csv_path}")
    console.print(f"\n[bold green]Run ID:[/bold green] {run_id}")
    console.print("[dim]Start the dashboard to visualise: cd dashboard && npm run dev[/dim]")


if __name__ == "__main__":
    app()

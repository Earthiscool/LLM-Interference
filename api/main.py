"""
main.py — FastAPI server for llm-bench.

Endpoints:
  POST /api/run              Start a benchmark run (background task)
  GET  /api/stream/{run_id}  SSE stream: live progress events
  GET  /api/results          List all completed runs
  GET  /api/results/{run_id} Full results for one run
  GET  /api/config           Return parsed benchmarks.yaml
  DELETE /api/results/{run_id} Delete a run

SSE event format:
  data: {"type": "progress", "run_id": "...", "config_key": "...", ...}

Start with:
  uvicorn api.main:app --reload --port 8787
"""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import AsyncIterator, Optional

import yaml
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse

from .models import BenchmarkRequest, ProgressEvent, RunDetail, RunListItem

app = FastAPI(title="llm-bench API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:3001"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CONFIG_PATH = Path(__file__).parent.parent / "config" / "benchmarks.yaml"
RESULTS_DIR = Path(__file__).parent.parent / "results"

# In-memory run state — maps run_id → queue of ProgressEvent dicts
_run_queues: dict[str, asyncio.Queue] = {}
_run_status: dict[str, str] = {}  # run_id → "running" | "complete" | "error"


# ─────────────────────────────────────────────────────────────────────────────
# Background worker
# ─────────────────────────────────────────────────────────────────────────────

def _run_benchmarks_sync(run_id: str, request: BenchmarkRequest, loop: asyncio.AbstractEventLoop) -> None:
    """
    Synchronous benchmark runner executed in a thread pool.
    Pushes ProgressEvent dicts into the run's asyncio.Queue via thread-safe calls.
    loop must be the running event loop from the async caller.
    """
    queue = _run_queues[run_id]

    def push(event: dict) -> None:
        """Thread-safe push into the asyncio queue owned by the main event loop."""
        asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    def progress_cb(config_key: str, status: str, pct: float) -> None:
        push({
            "type": "progress",
            "run_id": run_id,
            "config_key": config_key,
            "status": status,
            "progress": round(pct, 3),
            "message": f"{config_key}: {status}",
        })

    try:
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        bench_cfg = cfg["benchmark"]
        model_name = cfg["model"]["name"]

        # Filter prompts
        all_prompts = {k: v["text"] for k, v in bench_cfg["prompts"].items()}
        prompts = {k: v for k, v in all_prompts.items() if k in request.prompt_keys} or all_prompts

        all_results = []

        # ── llama.cpp ──────────────────────────────────────────────────────────
        if request.backend in ("both", "llama_cpp") and cfg["backends"]["llama_cpp"]["enabled"]:
            from benchmarks.llama_cpp_bench import benchmark_llama_cpp

            llama_cfg = cfg["backends"]["llama_cpp"]
            quants = llama_cfg["quantizations"]
            if request.quant_ids:
                quants = [q for q in quants if q["id"] in request.quant_ids]

            for quant_cfg in quants:
                push({
                    "type": "progress",
                    "run_id": run_id,
                    "config_key": f"llama_cpp/{quant_cfg['id']}",
                    "status": "starting",
                    "progress": 0.0,
                    "message": f"Starting llama.cpp {quant_cfg['label']}",
                })

                results = benchmark_llama_cpp(
                    quant_cfg=quant_cfg,
                    prompts=prompts,
                    model_name=model_name,
                    hf_repo=cfg["model"]["hf_gguf_repo"],
                    n_gpu_layers=llama_cfg["n_gpu_layers"],
                    n_ctx=llama_cfg["n_ctx"],
                    n_warmup=request.n_warmup,
                    n_runs=request.n_runs,
                    max_new_tokens=request.max_new_tokens,
                    temperature=bench_cfg["temperature"],
                    compute_perplexity=request.compute_perplexity,
                    perplexity_n_tokens=bench_cfg["perplexity_n_tokens"],
                    progress_callback=progress_cb,
                )

                all_results.extend(results)
                for r in results:
                    push({
                        "type": "result",
                        "run_id": run_id,
                        "config_key": f"llama_cpp/{quant_cfg['id']}",
                        "status": "done",
                        "progress": 1.0,
                        "message": f"Completed {quant_cfg['label']}",
                        "result": r.to_dict(),
                    })

        # ── MLX ───────────────────────────────────────────────────────────────
        if request.backend in ("both", "mlx") and cfg["backends"]["mlx"]["enabled"]:
            from benchmarks.mlx_bench import benchmark_mlx

            mlx_quants = cfg["backends"]["mlx"]["quantizations"]
            if request.quant_ids:
                mlx_quants = [q for q in mlx_quants if q["id"] in request.quant_ids]

            for quant_cfg in mlx_quants:
                push({
                    "type": "progress",
                    "run_id": run_id,
                    "config_key": f"mlx/{quant_cfg['id']}",
                    "status": "starting",
                    "progress": 0.0,
                    "message": f"Starting MLX {quant_cfg['label']}",
                })

                results = benchmark_mlx(
                    quant_cfg=quant_cfg,
                    prompts=prompts,
                    model_name=model_name,
                    n_warmup=request.n_warmup,
                    n_runs=request.n_runs,
                    max_new_tokens=request.max_new_tokens,
                    temperature=bench_cfg["temperature"],
                    compute_perplexity=request.compute_perplexity,
                    perplexity_n_tokens=bench_cfg["perplexity_n_tokens"],
                    progress_callback=progress_cb,
                )

                all_results.extend(results)
                for r in results:
                    push({
                        "type": "result",
                        "run_id": run_id,
                        "config_key": f"mlx/{quant_cfg['id']}",
                        "status": "done",
                        "progress": 1.0,
                        "message": f"Completed {quant_cfg['label']}",
                        "result": r.to_dict(),
                    })

        # ── Save results ──────────────────────────────────────────────────────
        from benchmarks.metrics import RunSummary
        from benchmarks.run_all import save_results

        summary = RunSummary(
            run_id=run_id,
            timestamp=datetime.now().isoformat(),
            results=all_results,
            config_path=str(CONFIG_PATH),
        )
        save_results(summary, RESULTS_DIR)

        _run_status[run_id] = "complete"
        push({"type": "complete", "run_id": run_id, "status": "complete", "progress": 1.0, "message": "All benchmarks complete"})

    except Exception as exc:
        _run_status[run_id] = "error"
        push({"type": "error", "run_id": run_id, "status": "error", "progress": 0.0, "message": str(exc)})


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.post("/api/run")
async def start_run(request: BenchmarkRequest, background_tasks: BackgroundTasks) -> dict:
    """Start a benchmark run. Returns run_id immediately."""
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    _run_queues[run_id] = asyncio.Queue()
    _run_status[run_id] = "running"

    # Capture the running loop here (async context) and pass it to the
    # sync worker so it can push into the queue thread-safely
    loop = asyncio.get_running_loop()

    async def _run_in_background():
        await loop.run_in_executor(None, _run_benchmarks_sync, run_id, request, loop)

    background_tasks.add_task(_run_in_background)

    return {"run_id": run_id, "status": "started"}


@app.get("/api/stream/{run_id}")
async def stream_run(run_id: str) -> EventSourceResponse:
    """SSE endpoint — streams ProgressEvent JSON objects until run completes."""

    if run_id not in _run_queues:
        raise HTTPException(status_code=404, detail="Run not found")

    async def _event_generator() -> AsyncIterator[dict]:
        queue = _run_queues[run_id]
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
                yield {"data": json.dumps(event)}
                if event.get("type") in ("complete", "error"):
                    break
            except asyncio.TimeoutError:
                # Keepalive ping
                yield {"data": json.dumps({"type": "ping", "run_id": run_id})}
                if _run_status.get(run_id) in ("complete", "error"):
                    break

    return EventSourceResponse(_event_generator())


@app.get("/api/results", response_model=list[RunListItem])
async def list_results() -> list[RunListItem]:
    """List all completed benchmark runs."""
    RESULTS_DIR.mkdir(exist_ok=True)
    items = []
    for path in sorted(RESULTS_DIR.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text())
            results = data.get("results", [])
            items.append(RunListItem(
                run_id=data["run_id"],
                timestamp=data["timestamp"],
                n_results=len(results),
                backends=list({r["backend"] for r in results}),
                quantizations=list({r["quantization"] for r in results}),
            ))
        except Exception:
            continue
    return items


@app.get("/api/results/{run_id}", response_model=RunDetail)
async def get_result(run_id: str) -> RunDetail:
    """Get full results for a specific run."""
    path = RESULTS_DIR / f"{run_id}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Run not found")
    data = json.loads(path.read_text())
    return RunDetail(**data)


@app.delete("/api/results/{run_id}")
async def delete_result(run_id: str) -> dict:
    for ext in (".json", ".csv"):
        p = RESULTS_DIR / f"{run_id}{ext}"
        if p.exists():
            p.unlink()
    return {"deleted": run_id}


@app.get("/api/config")
async def get_config() -> dict:
    """Return the current benchmarks.yaml as JSON."""
    return yaml.safe_load(CONFIG_PATH.read_text())


@app.get("/api/health")
async def health() -> dict:
    return {"status": "ok", "timestamp": datetime.now().isoformat()}

"""Separate, streaming inference performance suite for concurrency 1/2/4/8."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
import statistics
import time
from typing import Any

from backend.providers.openai import MockProvider, ProviderError, make_provider


def sample_hardware() -> dict[str, Any]:
    """Measures the benchmark host only. It cannot attribute remote inference memory."""
    result: dict[str, Any] = {"scope": "benchmark_client_host", "ram_process_bytes": None,
                              "ram_system_used_bytes": None, "gpus": []}
    try:
        import psutil
        result["ram_process_bytes"] = psutil.Process(os.getpid()).memory_info().rss
        result["ram_system_used_bytes"] = psutil.virtual_memory().used
    except (ImportError, OSError):
        pass
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            for i in range(pynvml.nvmlDeviceGetCount()):
                device = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(device)
                name = pynvml.nvmlDeviceGetName(device)
                if isinstance(name, bytes):
                    name = name.decode(errors="replace")
                result["gpus"].append({"index": i, "name": str(name), "total_bytes": int(mem.total),
                                       "used_bytes": int(mem.used), "free_bytes": int(mem.free),
                                       "scope": "whole_gpu_including_other_processes"})
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    return result


async def measure(model: dict, *, concurrencies: list[int] | None = None, output_tokens: int = 128,
                  prompt_size: int = 512, temperature: float = 0, timeout: float = 120,
                  capture_hardware: bool = True) -> dict:
    levels = [1, 2, 4, 8] if concurrencies is None else concurrencies
    if not 1 <= len(levels) <= 8:
        raise ValueError("Specify between 1 and 8 concurrency levels")
    if any(type(n) is not int or n < 1 or n > 32 for n in levels):
        raise ValueError("Concurrency must be 1..32")
    if len(set(levels)) != len(levels):
        raise ValueError("Concurrency levels must be distinct")
    provider = make_provider(model)
    # Identical workload per request; English tokens estimated from this synthetic text.
    prompt = ("Parse a hypothetical system log, extract the invariant, and explain the sequence. " * (prompt_size // 18 + 1))[:prompt_size * 4]
    checkpoints: list[dict] = []
    async def sample_until(stop: asyncio.Event):
        while not stop.is_set():
            checkpoints.append(sample_hardware())
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.2)
            except asyncio.TimeoutError:
                pass
    out = {"model": {k: model.get(k) for k in ("id", "name", "provider_model", "engine", "quantization", "hardware")},
           "model_config_hash": sha256(json.dumps(model, sort_keys=True, default=str).encode()).hexdigest(),
           "started_at": datetime.now(timezone.utc).isoformat(), "levels": [],
           "prefill_duration": None, "prefill_tps": None, "prefill_note": "Server-side prefill timing unavailable via standard Chat Completions SSE."}
    for n in levels:
        stop = asyncio.Event()
        sampler = asyncio.create_task(sample_until(stop)) if capture_hardware else None
        started = time.perf_counter()
        async def single(index: int):
            try:
                comp = await provider.complete(prompt=prompt, temperature=temperature, max_tokens=output_tokens,
                                               timeout=timeout, stream=True)
                return {"index": index, "status": "ok", **comp.metrics(prompt)}
            except ProviderError as exc:
                return {"index": index, "status": "timeout" if "timeout" in str(exc).lower() else "error", "error": str(exc)}
        try:
            responses = await asyncio.gather(*(single(i) for i in range(n)))
        finally:
            elapsed = time.perf_counter() - started
            stop.set()
            if sampler:
                await sampler
        successful = [x for x in responses if x["status"] == "ok"]
        ttfts = [float(x["ttft"]) for x in successful if x.get("ttft") is not None]
        generated = sum(int(x.get("completion_tokens", 0)) for x in successful)
        measured = bool(successful) and all(x.get("token_source") == "provider" for x in successful)
        out["levels"].append({
            "concurrency": n, "requests_completed": len(successful), "requests_requested": n,
            "wall_seconds": round(elapsed, 6), "aggregate_output_tps": round(generated / elapsed, 5) if elapsed else None,
            "requests_per_second": round(len(successful) / elapsed, 5) if elapsed else None,
            "mean_single_request_tps": round(statistics.mean([x["output_tps"] for x in successful if x.get("output_tps") is not None]), 5)
                                       if any(x.get("output_tps") is not None for x in successful) else None,
            "mean_ttft": round(statistics.mean(ttfts), 6) if ttfts else None,
            "median_ttft": round(statistics.median(ttfts), 6) if ttfts else None,
            "generated_tokens": generated, "token_source": "provider" if measured else "estimated_or_mixed",
            "requests": responses,
        })
    if checkpoints:
        valid_ram = [x["ram_process_bytes"] for x in checkpoints if x.get("ram_process_bytes") is not None]
        gpu_peak: dict[int, int] = {}
        for snap in checkpoints:
            for gpu in snap.get("gpus", []):
                gpu_peak[gpu["index"]] = max(gpu_peak.get(gpu["index"], 0), gpu["used_bytes"])
        out["hardware"] = {"scope": "benchmark_client_host", "ram_process_peak_bytes": max(valid_ram) if valid_ram else None,
                           "gpu_peak_used_bytes": gpu_peak, "gpu_usage_scope": "whole local GPU, including unrelated processes; not attributable to inference server"}
    else:
        out["hardware"] = None
    return out

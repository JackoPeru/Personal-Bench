"""Documented REST and SSE API. Binds to loopback in the CLI by default."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from hashlib import sha256
import ipaddress
from pathlib import Path
import json
from typing import Any, Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.core.catalog import DATASET_VERSION, catalog_hash, generate_catalog, public_case, source_hashes, test_by_id
from backend.core.runner_runtime import BenchmarkRunner
from backend.core.resource_lock import resource_lease
from backend.core.scoring_runtime import compare_manifests, runtime_provenance_attested
from backend.metrics.performance import measure, sample_hardware
from backend.providers.openai import discover_models
from backend.reporting import export_report, summarize_run
from backend.storage.db import PROJECT_ROOT, Store, validate_base_url


class ModelInput(BaseModel):
    id: str | None = None
    name: str = Field(min_length=1)
    family: str = ""
    parameters: str = ""
    quantization: str = ""
    engine: str = "OpenAI-compatible"
    base_url: str = "http://127.0.0.1:5000/v1"
    provider_model: str = ""
    context_window: int = Field(default=32768, ge=128, le=10000000)
    hardware: str = ""
    tool_protocol: Literal["native", "json"] = "native"
    api_key: str | None = None
    send_seed: bool = False
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0, le=100000)
    min_p: float | None = Field(default=None, ge=0, le=1)
    reasoning_effort: Literal["none", "low", "medium", "high", "max"] | None = None
    enable_thinking: bool | None = None


class RunInput(BaseModel):
    model_id: str | None = None
    model_ids: list[str] | None = None
    suite: str = "full"
    test_ids: list[str] | None = None
    seed: int = 100
    repeats: int = Field(default=1, ge=1, le=50)
    temperature: float | None = Field(default=None, ge=0, le=2)
    max_tokens: int | None = Field(default=None, ge=1, le=65536)
    timeout: float | None = Field(default=None, ge=1, le=3600)
    timeout_multiplier: float = Field(default=1.0, ge=1, le=20)
    auto_compact: bool = Field(default=True, strict=True)
    reasoning_effort: Literal["none", "low", "medium", "high", "max"] | None = None
    enable_thinking: bool | None = None
    top_p: float | None = Field(default=None, gt=0, le=1)
    top_k: int | None = Field(default=None, ge=0, le=100000)
    min_p: float | None = Field(default=None, ge=0, le=1)
    name: str | None = None
    concurrency: int = 1  # always serial for shared hardware; reserved for performance suite


class PerformanceInput(BaseModel):
    model_id: str
    concurrencies: list[int] = Field(default_factory=lambda: [1, 2, 4, 8], min_length=1, max_length=8)
    output_tokens: int = Field(default=128, ge=1, le=8192)
    prompt_size: int = Field(default=512, ge=32, le=32768)
    temperature: float = Field(default=0, ge=0, le=2)
    timeout: float = Field(default=120, ge=1, le=3600)
    capture_hardware: bool = True

    @field_validator("concurrencies")
    @classmethod
    def validate_concurrencies(cls, levels: list[int]) -> list[int]:
        if any(not 1 <= n <= 32 for n in levels):
            raise ValueError("Concurrency must be 1..32")
        if len(set(levels)) != len(levels):
            raise ValueError("Concurrency levels must be distinct")
        return levels


class DiscoverInput(BaseModel):
    base_url: str
    api_key: str | None = None


def _present_model(model: dict) -> dict:
    return {**{k: v for k, v in model.items() if k != "api_key"}, "has_api_key": bool(model.get("api_key"))}


def _current_runtime_source_sha256() -> dict[str, str]:
    """Match the source fingerprints written into new run manifests."""
    core = PROJECT_ROOT / "backend" / "core"
    return {
        "scoring_runtime": sha256((core / "scoring_runtime.py").read_bytes()).hexdigest(),
        "runner_runtime": sha256((core / "runner_runtime.py").read_bytes()).hexdigest(),
        "provider_openai": sha256((PROJECT_ROOT / "backend" / "providers" / "openai.py").read_bytes()).hexdigest(),
        "sandbox_runtime": sha256((PROJECT_ROOT / "sandbox" / "runner_runtime.py").read_bytes()).hexdigest(),
    }


def _ranking_cohorts(summaries: list[tuple[dict, dict]]) -> tuple[list[dict], list[dict], dict]:
    """Rank only homogeneous, attested cohorts; retain older runs unranked."""
    current_runtime = _current_runtime_source_sha256()
    current_dataset_hash = catalog_hash(100)
    cohorts: list[dict] = []
    for run, summary in summaries:
        manifest = run["manifest"]
        if (run["status"] != "completed" or not summary.get("capability_official")
                or manifest.get("synthetic") or summary.get("capability_score") is None):
            continue
        verified = runtime_provenance_attested(manifest)
        version = manifest.get("dataset_version")
        dataset_hash = manifest.get("dataset_hash")
        runtime = manifest.get("runtime_source_sha256") if verified else None
        entry = {"run_id": run["id"], "model": manifest.get("model", {}),
                 "capability": summary["capability_score"], "coverage": summary["coverage"]}
        group = next((cohort for cohort in cohorts
                      if cohort["dataset_version"] == version
                      and cohort["dataset_hash"] == dataset_hash
                      and cohort["runtime_source_sha256"] == runtime
                      and ((verified and cohort["comparable"]
                            and compare_manifests(cohort["_reference"], manifest)["comparable"])
                           or (not verified and not cohort["comparable"]))), None)
        if group is None:
            group = {"dataset_version": version, "dataset_hash": dataset_hash,
                     "runtime_source_sha256": runtime, "comparable": verified,
                     "reason_codes": [] if verified else ["unknown_runtime"],
                     "runs": [], "_reference": manifest}
            cohorts.append(group)
        group["runs"].append(entry)

    # Group order reflects most recent activity; only verified, compatible
    # groups are sorted by score. Legacy runs retain their stored values.
    for cohort in cohorts:
        if cohort["comparable"]:
            cohort["runs"].sort(key=lambda item: item["capability"], reverse=True)
        del cohort["_reference"]
    selected = next((cohort for cohort in cohorts
                     if cohort["comparable"] and cohort["dataset_version"] == DATASET_VERSION
                     and cohort["dataset_hash"] == current_dataset_hash
                     and cohort["runtime_source_sha256"] == current_runtime), None)
    scope = {"dataset_version": DATASET_VERSION, "dataset_hash": current_dataset_hash,
             "runtime_source_sha256": current_runtime,
             "comparable": selected is not None,
             "reason": None if selected is not None else "no_current_verified_comparable_cohort"}
    return list(selected["runs"]) if selected else [], cohorts, scope


def _discovery_url(base_url: str, *, get_request: bool = False) -> str:
    try:
        validate_base_url(base_url)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if base_url == "mock://local":
        raise HTTPException(422, "Model discovery requires an HTTP(S) provider")
    if get_request:
        hostname = urlsplit(base_url).hostname
        try:
            local = ipaddress.ip_address(hostname).is_loopback
        except ValueError:
            local = hostname.lower().rstrip(".") == "localhost"
        if not local:
            # Cross-origin pages can trigger a GET without an XMLHttpRequest
            # preflight. Remote/LAN/cloud discovery needs an explicit JSON POST.
            raise HTTPException(403, "GET discovery is loopback-only; use POST for a remote provider")
    return base_url


def create_app(db_path: str | Path | None = None) -> FastAPI:
    # Constructing an ASGI application, including the module-level app,
    # must not open the user's default SQLite database. In particular,
    # importing create_app for isolated tests must not create WAL/SHM files
    # or retain a connection to production data.
    store: Store | None = None
    runner: BenchmarkRunner | None = None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        nonlocal store, runner
        store = Store(db_path)
        runner = BenchmarkRunner(store)
        application.state.store = store
        application.state.runner = runner
        try:
            await runner.start()
            yield
        finally:
            try:
                await runner.stop()
            finally:
                store.close()
                store = None
                runner = None

    app = FastAPI(title="NOEMA-100 API", version="0.1.0", description="Private, offline-first evaluation of local LLMs", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])
    app.state.store = store
    app.state.runner = runner

    @app.get("/api/health")
    def health():
        return {"ok": True, "software": "NOEMA-100", "software_version": "0.1.0", "dataset_version": DATASET_VERSION, "tests": 100}

    @app.get("/api/models")
    def models():
        return [_present_model(m) for m in store.models()]

    @app.post("/api/models")
    def register_model(payload: ModelInput):
        config = payload.model_dump(exclude_none=True)
        if payload.id and store.model(payload.id) and payload.api_key is None:
            old = store.model(payload.id)
            # An edited endpoint must never inherit credentials for a different host.
            if old and old.get("api_key") and old.get("base_url") == config.get("base_url"):
                config["api_key"] = old["api_key"]
        try:
            return _present_model(store.put_model(config))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/models/discover")
    async def detect_models(base_url: str):
        base_url = _discovery_url(base_url, get_request=True)
        try:
            return {"models": await discover_models(base_url)}
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.post("/api/models/discover")
    async def detect_models_with_credentials(payload: DiscoverInput):
        base_url = _discovery_url(payload.base_url)
        try:
            return {"models": await discover_models(base_url, payload.api_key)}
        except Exception as exc:
            raise HTTPException(502, str(exc)) from exc

    @app.get("/api/tests")
    def all_tests(seed: int = 100, category: str | None = None, include_prompt: bool = False):
        return [public_case(c, include_prompt=include_prompt) for c in generate_catalog(seed) if category is None or c["category"] == category]

    @app.get("/api/tests/{test_id}")
    def one_test(test_id: str, seed: int = 100):
        try:
            return public_case(test_by_id(test_id, seed))
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/api/dataset")
    def dataset(seed: int = 100):
        return {"dataset": "NOEMA-100", "version": DATASET_VERSION, "seed": seed, "sha256": catalog_hash(seed),
                "grader_source_sha256": source_hashes(), "tests": 100}

    @app.post("/api/runs", status_code=202)
    async def create_run(payload: RunInput):
        ids = [payload.model_id] if payload.model_id else (payload.model_ids or [])
        if len(ids) != 1 or not ids[0]:
            raise HTTPException(422, "Specify exactly one model_id per serialized run")
        if payload.concurrency != 1:
            raise HTTPException(422, "Capability runs are serialized. Use /api/performance for concurrent requests.")
        try:
            run = await runner.submit(ids[0], suite=payload.suite, test_ids=payload.test_ids, seed=payload.seed,
                                      repeats=payload.repeats, temperature=payload.temperature,
                                      max_tokens=payload.max_tokens, timeout=payload.timeout,
                                      timeout_multiplier=payload.timeout_multiplier,
                                      auto_compact=payload.auto_compact,
                                      reasoning_effort=payload.reasoning_effort,
                                      enable_thinking=payload.enable_thinking,
                                      top_p=payload.top_p, top_k=payload.top_k, min_p=payload.min_p)
            return run
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/api/runs")
    def get_runs(limit: int = Query(default=100, ge=1, le=1000)):
        return [{**run, "summary": summarize_run(run, store.results(run["id"]))} for run in store.runs(limit)]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        run = store.run(run_id)
        if not run:
            raise HTTPException(404, "Run not found")
        results = store.results(run_id)
        return {"run": run, "results": results, "summary": summarize_run(run, results)}

    @app.post("/api/runs/{run_id}/cancel")
    def cancel(run_id: str):
        try:
            return runner.cancel(run_id)
        except KeyError as exc:
            raise HTTPException(404, "Run not found") from exc

    @app.post("/api/runs/{run_id}/pause")
    def pause(run_id: str):
        try:
            return runner.pause(run_id)
        except KeyError as exc:
            raise HTTPException(404, "Run not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/runs/{run_id}/resume")
    async def resume(run_id: str):
        try:
            return await runner.resume(run_id)
        except KeyError as exc:
            raise HTTPException(404, "Run not found") from exc
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.get("/api/runs/{run_id}/events")
    async def stream_events(request: Request, run_id: str, after: int = 0):
        if not store.run(run_id):
            raise HTTPException(404, "Run not found")
        last = request.headers.get("Last-Event-ID")
        if last and last.isdigit():
            after = max(after, int(last))
        async def events():
            cursor = after
            while True:
                batch = store.events(run_id, cursor)
                for event in batch:
                    cursor = event["sequence"]
                    data = {"event": event["kind"], **event["payload"], "sequence": cursor, "at": event["at"]}
                    yield f"id: {cursor}\nevent: progress\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
                if await request.is_disconnected():
                    return
                status = store.run(run_id)["status"]
                if status in {"completed", "failed", "cancelled", "interrupted", "paused"} and not store.events(run_id, cursor):
                    return
                yield ": keepalive\n\n"
                await asyncio.sleep(0.75)
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/compare")
    def compare(run_a: str, run_b: str):
        a, b = store.run(run_a), store.run(run_b)
        if not a or not b:
            raise HTTPException(404, "Run not found")
        return {"a": {"run": a, "summary": summarize_run(a, store.results(run_a))},
                "b": {"run": b, "summary": summarize_run(b, store.results(run_b))},
                "compatibility": compare_manifests(a["manifest"], b["manifest"])}

    @app.get("/api/overview")
    def overview():
        history = store.runs(250)
        summaries = [(r, summarize_run(r, store.results(r["id"]))) for r in history]
        ranking, ranking_cohorts, ranking_scope = _ranking_cohorts(summaries)
        return {"models": len(store.models()), "runs": len(history), "completed": sum(r["status"] == "completed" for r in history),
                "latest": [{"id": r["id"], "model": r["manifest"]["model"].get("name"), "status": r["status"], "created_at": r["created_at"], "summary": s} for r, s in summaries[:8]],
                "ranking": ranking, "ranking_cohorts": ranking_cohorts, "ranking_scope": ranking_scope,
                "performance": store.performance()[:5]}

    @app.get("/api/reports/{run_id}")
    def report(run_id: str, format: Literal["json", "csv", "html", "pdf"] = "json"):
        try:
            body, content_type = export_report(store, run_id, format)
        except KeyError as exc:
            raise HTTPException(404, "Run not found") from exc
        except RuntimeError as exc:
            raise HTTPException(503, str(exc)) from exc
        return Response(body, media_type=content_type, headers={"Content-Disposition": f'attachment; filename="NOEMA-{run_id}.{format}"'})

    @app.post("/api/performance")
    async def performance(payload: PerformanceInput):
        model = store.model(payload.model_id)
        if not model:
            raise HTTPException(404, "Model not found")
        if runner.resource_lock.locked() or store.has_pending_runs():
            raise HTTPException(409, "Another benchmark is active or queued on the shared inference resources")
        try:
            async with runner.resource_lock:
                async with resource_lease():
                    result = await measure(model, concurrencies=payload.concurrencies, output_tokens=payload.output_tokens,
                                           prompt_size=payload.prompt_size, temperature=payload.temperature,
                                           timeout=payload.timeout, capture_hardware=payload.capture_hardware)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return store.save_performance(payload.model_id, payload.model_dump(), result)

    @app.get("/api/performance")
    def get_performance(model_id: str | None = None):
        return store.performance(model_id)

    @app.get("/api/hardware")
    def hardware():
        return sample_hardware()

    dist = PROJECT_ROOT / "frontend" / "dist"
    if dist.exists() and (dist / "index.html").exists():
        assets = dist / "assets"
        if assets.exists():
            app.mount("/assets", StaticFiles(directory=assets), name="assets")
        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str):
            candidate = (dist / full_path).resolve()
            if candidate.is_relative_to(dist.resolve()) and candidate.is_file():
                return FileResponse(candidate)
            return FileResponse(dist / "index.html")
    else:
        @app.get("/", include_in_schema=False)
        def frontend_not_built():
            return HTMLResponse("<h1>NOEMA-100 API ready</h1><p>Build the frontend with npm run build in frontend/. API documentation: <a href='/docs'>/docs</a>.</p>")
    return app


app = create_app()

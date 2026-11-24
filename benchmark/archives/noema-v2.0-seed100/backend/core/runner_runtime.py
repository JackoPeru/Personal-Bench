"""Serial, resumable benchmark runner shared by the CLI and HTTP API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import importlib
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Any
from unittest.mock import patch

from backend.core.catalog import DATASET_VERSION, MODULES, catalog_hash, category_from_suite, estimate_tokens, generate_catalog, grade_case
from backend.core.resource_lock import resource_lease
from backend.core.scoring_runtime import summarize
from backend.providers.openai import Completion, MockProvider, ProviderError, make_provider, _bounded_utf8
from backend.storage.db import ResultWriteCancelled, Store, encode, utcnow

logger = logging.getLogger("noema.runner")
_SAFE_GRADING_PATCH_LOCK = threading.Lock()

_CONTEXT_LIMIT_ERROR = re.compile(
    r"(?:maximum context|context length|context window|context size|too many tokens|"
    r"prompt (?:is )?too long|exceeds? (?:the )?(?:model )?(?:context|token)|"
    r"token(?:s)? (?:exceed|limit)|input length exceeds)",
    re.IGNORECASE,
)


def _is_context_limit_error(exc: ProviderError) -> bool:
    """Only a provider's explicit 400/422 context rejection marks unsupported."""
    return exc.status_code in {400, 422} and bool(_CONTEXT_LIMIT_ERROR.search(str(exc)))


def _model_identity(config: dict) -> dict:
    identity = {k: config.get(k) for k in ("id", "name", "family", "parameters", "quantization", "engine", "base_url", "provider_model", "context_window", "hardware", "tool_protocol", "temperature", "top_p", "top_k", "min_p", "reasoning_effort", "enable_thinking")}
    identity["send_seed"] = bool(config.get("send_seed", False))
    return identity


def _model_digest(config: dict) -> str:
    return sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def _runtime_source_sha256() -> dict[str, str]:
    """Fingerprint the exact runner, scorer and provider source being executed."""
    core = Path(__file__).resolve().parent
    return {
        "scoring_runtime": sha256((core / "scoring_runtime.py").read_bytes()).hexdigest(),
        "runner_runtime": sha256((core / "runner_runtime.py").read_bytes()).hexdigest(),
        "provider_openai": sha256((core.parent / "providers" / "openai.py").read_bytes()).hexdigest(),
        "sandbox_runtime": sha256((core.parent.parent / "sandbox" / "runner_runtime.py").read_bytes()).hexdigest(),
    }


def sandbox_image_id() -> str | None:
    """Record the precise Docker image if present; no pull, daemon alteration or network."""
    docker = shutil.which("docker")
    if not docker:
        return None
    try:
        result = subprocess.run([docker, "image", "inspect", "python:3.12-alpine", "--format", "{{.Id}}"],
                                timeout=5, stdin=subprocess.DEVNULL, capture_output=True, check=False)
        return result.stdout.decode("utf-8", errors="replace").strip() if result.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


_TOOL_WRAPPER = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_FUNCTION_WRAPPER = re.compile(r"<function=([A-Za-z_][A-Za-z0-9_]*)>\s*(.*?)\s*</function>", re.DOTALL | re.IGNORECASE)


def _decode_tool_text(content: str, tool_definitions: list[dict]) -> list[dict]:
    """Accept text-encoded tool calls without allowing undeclared operations.

    The same parser supports native protocol fallback and the JSON protocol.
    Unknown tools, malformed JSON and non-dict arguments never execute.
    """
    if not isinstance(content, str) or not content.strip():
        return []
    allowed = {
        tool.get("function", {}).get("name") if tool.get("type") == "function" else tool.get("name")
        for tool in tool_definitions if isinstance(tool, dict)
    }
    allowed.discard(None)
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.IGNORECASE).strip()
    parsed: list[dict] = []

    def accept(step: object, fallback_name: str | None = None) -> None:
        if not isinstance(step, dict):
            return
        name = step.get("name") or step.get("tool") or fallback_name
        args = step.get("arguments", step if fallback_name else {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (ValueError, TypeError):
                return
        if isinstance(name, str) and name in allowed and isinstance(args, dict):
            parsed.append({"name": name, "arguments": args})

    fragments = _TOOL_WRAPPER.findall(text)
    if fragments and not _TOOL_WRAPPER.sub("", text).strip():
        for fragment in fragments[:32]:
            parsed.extend(_decode_tool_text(fragment, tool_definitions))
        return parsed[:32]
    functions = _FUNCTION_WRAPPER.findall(text)
    if functions and not _FUNCTION_WRAPPER.sub("", text).strip():
        for name, payload in functions[:32]:
            try:
                data = json.loads(payload)
            except (ValueError, TypeError):
                continue
            accept(data, name)
        return parsed[:32]
    try:
        value = json.loads(text)
    except (ValueError, TypeError):
        return []
    if isinstance(value, dict) and isinstance(value.get("calls"), list):
        value = value["calls"]
    for step in (value if isinstance(value, list) else [value])[:32]:
        accept(step)
    return parsed


def _provider_diagnostic(exc: ProviderError) -> dict:
    """Diagnostics from the provider are already secret-redacted, and bounded."""
    return {"details": str(exc), "raw_content": _bounded_utf8(getattr(exc, "raw_content", "")),
            "last_sse_event": _bounded_utf8(getattr(exc, "last_sse_event", ""))}


def _completion_truncated(comp: Completion, content: str) -> dict:
    return {"score": None, "status": "truncated",
            "details": "finish_reason=length; no complete valid answer",
            "raw_content": _bounded_utf8(content), "raw_length": len(content),
            "raw_bytes_length": len(content.encode("utf-8", errors="replace")),
            "last_sse_event": _bounded_utf8(comp.last_sse_event)}


def _sampling(manifest: dict) -> dict:
    """Freeze per-run overrides while keeping old manifest defaults readable."""
    return {k: manifest[k] for k in ("top_p", "top_k", "min_p", "reasoning_effort", "enable_thinking")
            if manifest.get(k) is not None}


def build_manifest(model: dict, *, seed: int = 100, repeats: int = 1, suite: str = "full", test_ids: list[str] | None = None,
                   temperature: float | None = None, max_tokens: int | None = None, timeout: float | None = None,
                   timeout_multiplier: float = 1.0, reasoning_effort: str | None = None,
                   enable_thinking: bool | None = None, top_p: float | None = None,
                   top_k: int | None = None, min_p: float | None = None) -> dict:
    if repeats < 1 or repeats > 50:
        raise ValueError("repeats must be between 1 and 50")
    temperature = model.get("temperature") if temperature is None else temperature
    temperature = 0.0 if temperature is None else float(temperature)
    if not math.isfinite(temperature) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be within [0,2]")
    selected = list(generate_catalog(seed))
    chosen = category_from_suite(suite)
    if chosen == "coding":
        selected = [x for x in selected if x["category"] in {"programming", "debugging"}]
    elif chosen:
        selected = [x for x in selected if x["category"] == chosen]
    if test_ids is not None:
        asked = set(test_ids)
        valid = {x["id"] for x in selected}
        if not asked or asked - valid:
            raise ValueError(f"Unknown or out-of-suite test IDs: {sorted(asked - valid)}")
        selected = [x for x in selected if x["id"] in asked]
    if not selected:
        raise ValueError("Empty benchmark selection")
    if max_tokens is not None and not 1 <= max_tokens <= 65536:
        raise ValueError("max_tokens must be 1..65536")
    if timeout is not None and not 1 <= timeout <= 3600:
        raise ValueError("timeout must be 1..3600 seconds")
    if not math.isfinite(timeout_multiplier) or not 1 <= timeout_multiplier <= 20:
        raise ValueError("timeout_multiplier must be between 1 and 20")
    if reasoning_effort not in (None, "none", "low", "medium", "high"):
        raise ValueError("reasoning_effort must be none/low/medium/high")
    if enable_thinking is not None and type(enable_thinking) is not bool:
        raise ValueError("enable_thinking must be a boolean")
    if top_p is not None and (not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise ValueError("top_p must be within (0,1]")
    if min_p is not None and (not math.isfinite(min_p) or not 0 <= min_p <= 1):
        raise ValueError("min_p must be within [0,1]")
    if top_k is not None and (type(top_k) is not int or not 0 <= top_k <= 100000):
        raise ValueError("top_k must be 0..100000")
    return {
        "dataset_version": DATASET_VERSION, "dataset_hash": catalog_hash(seed), "seed": seed,
        "test_ids": [x["id"] for x in selected], "suite": suite, "repeats": repeats,
        "temperature": temperature, "max_tokens": max_tokens, "timeout": timeout,
        "timeout_multiplier": timeout_multiplier,
        "reasoning_effort": reasoning_effort if reasoning_effort is not None else model.get("reasoning_effort", "none"),
        "enable_thinking": enable_thinking if enable_thinking is not None else model.get("enable_thinking"),
        "top_p": top_p if top_p is not None else model.get("top_p"),
        "top_k": top_k if top_k is not None else model.get("top_k"),
        "min_p": min_p if min_p is not None else model.get("min_p"),
        "tool_protocol": model.get("tool_protocol", "native"), "model": _model_identity(model),
        "sandbox_image_id": sandbox_image_id(),
        "model_config_hash": _model_digest(model), "synthetic": model.get("base_url") == "mock://local",
        "runtime_source_sha256": _runtime_source_sha256(),
    }


@dataclass
class Sample:
    content: str
    grade: dict
    metrics: dict


class BenchmarkRunner:
    def __init__(self, store: Store):
        self.store = store
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.resource_lock = asyncio.Lock()  # capability and performance share one resource gate
        self._worker: asyncio.Task | None = None
        self._recovery: asyncio.Task | None = None
        self._cancel: dict[str, asyncio.Event] = {}
        self._pause: set[str] = set()
        self._active: set[str] = set()

    async def start(self) -> None:
        if self._worker and not self._worker.done():
            return
        # Do not mark live runs interrupted here: another runner process may
        # own the inference lease. Reconcile in a separate task under that
        # lease, without blocking the queue worker or the start() caller.
        self._recovery = asyncio.create_task(self._reconcile_orphans(), name="noema-startup-recovery")
        self._worker = asyncio.create_task(self._work_loop(), name="noema-worker")
        for run_id in self.store.queued_run_ids():
            await self.queue.put(run_id)

    async def stop(self) -> None:
        tasks = [task for task in (self._worker, self._recovery) if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._worker = None
        self._recovery = None

    async def submit(self, model_id: str, **settings: Any) -> dict:
        model = self.store.model(model_id)
        if not model:
            raise ValueError(f"Unknown model: {model_id}")
        manifest = build_manifest(model, **settings)
        run = self.store.create_run(model_id, manifest)
        self.store.event(run["id"], "queued", {"run_id": run["id"], "planned": len(manifest["test_ids"]) * manifest["repeats"]})
        await self.queue.put(run["id"])
        return run

    async def execute_direct(self, model_id: str, **settings: Any) -> dict:
        model = self.store.model(model_id)
        if not model:
            raise ValueError(f"Unknown model: {model_id}")
        run = self.store.create_run(model_id, build_manifest(model, **settings))
        self.store.event(run["id"], "queued", {"run_id": run["id"]})
        await self._execute(run["id"])
        return self.store.run(run["id"])

    def cancel(self, run_id: str) -> dict:
        run = self.store.run(run_id)
        if not run:
            raise KeyError(run_id)
        # Read + control intent + status/event must be one SQLite transaction.
        # A stale read is not permission to cancel a now-completed run.
        outcome = self.store.apply_control(run_id, "cancel")
        # A running run records an intent without changing its status. Wake
        # the local owner immediately; remote owners use the persisted poll.
        if outcome["status"] == "running" or outcome["changed"]:
            self._cancel.setdefault(run_id, asyncio.Event()).set()
        return self.store.run(run_id)

    def pause(self, run_id: str) -> dict:
        run = self.store.run(run_id)
        if not run:
            raise KeyError(run_id)
        self.store.apply_control(run_id, "pause")
        # The owning executor reads the persisted pause at its case boundary.
        # Do not insert a process-local pause after a concurrent resume.
        return self.store.run(run_id)

    async def resume(self, run_id: str) -> dict:
        run = self.store.run(run_id)
        if not run:
            raise KeyError(run_id)
        if run_id in self._active:
            raise ValueError("Run is still cancelling; resume after its executor exits")
        # A concurrent owner may complete the run after our initial read.
        # Verify and change the authoritative status atomically with clearing
        # the persisted control and publishing the resumed event.
        resumed, _ = self.store.resume_if_stopped(run_id)
        if not resumed:
            raise ValueError("Run cannot resume from its current state")
        self._cancel[run_id] = asyncio.Event()
        self._pause.discard(run_id)
        await self.queue.put(run_id)
        return self.store.run(run_id)

    async def _reconcile_orphans(self) -> None:
        # The shared OS lease distinguishes orphaned "running" rows from
        # genuinely active work. Never hold the queue worker behind recovery.
        async with resource_lease():
            self.store.mark_interrupted()

    async def _work_loop(self) -> None:
        while True:
            try:
                run_id = await asyncio.wait_for(self.queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                # Another process can durably enqueue work after startup but
                # crash before informing this process's in-memory queue.
                # Only poll when locally idle; the lease/CAS still arbitrates
                # ownership and prevents duplicate execution across workers.
                for pending_id in self.store.queued_run_ids():
                    await self.queue.put(pending_id)
                continue
            try:
                if self.store.run(run_id) and self.store.run(run_id)["status"] == "queued":
                    await self._execute(run_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.exception("Unexpected benchmark failure for %s", run_id)
                # A non-owner contender may fail before obtaining the OS
                # lease, while another process completes this same run.
                # Never write a terminal status on its stale observation.
                # An executor that already owned "running" publishes its
                # own failed terminal state from _execute.finally instead.
                try:
                    async with resource_lease():
                        current = self.store.run(run_id)
                        if current and current["status"] == "queued":
                            self.store.finish_run(
                                run_id, "failed", {
                                    "run_id": run_id,
                                    "error": f"{type(exc).__name__}: {exc}",
                                },
                            )
                except Exception:
                    logger.exception("Could not publish a safe queued failure for %s", run_id)
            finally:
                self.queue.task_done()

    def _read_shared_control(self, run_id: str, cancel_event: asyncio.Event) -> None:
        """Transfer persisted cross-process instructions to the owning worker."""
        control = self.store.control_request(run_id)
        if control == "cancel":
            cancel_event.set()
        elif control == "pause":
            self._pause.add(run_id)

    def _claim_queued_run(self, run_id: str, existing: int) -> bool:
        """Claim queued->running and its started event in one SQLite commit.

        The OS lease serializes inference owners, but cancel/pause/resume are
        allowed from other processes without that lease. An unconditional
        set_run_status('running') could revive an already-cancelled run.
        """
        now = utcnow()
        with self.store.lock, self.store.connection:
            updated = self.store.connection.execute(
                "UPDATE runs SET status='running',updated_at=?,error=NULL "
                "WHERE id=? AND status='queued'",
                (now, run_id),
            )
            if updated.rowcount != 1:
                return False
            self.store.connection.execute(
                "INSERT INTO events (run_id,kind,payload,at) VALUES (?,?,?,?)",
                (run_id, "started", encode({"run_id": run_id, "existing": existing}), now),
            )
            return True

    async def _watch_shared_control(self, run_id: str, cancel_event: asyncio.Event) -> None:
        """Poll while a provider call is in flight, not just at case boundaries."""
        while not cancel_event.is_set():
            self._read_shared_control(run_id, cancel_event)
            if cancel_event.is_set():
                return
            await asyncio.sleep(0.05)

    async def _execute(self, run_id: str) -> None:
        run = self.store.run(run_id)
        if run is None:
            raise ValueError("Run not found")
        cancel_event = self._cancel.setdefault(run_id, asyncio.Event())
        done: set[tuple[str, int]] = set()
        control_watcher: asyncio.Task | None = None
        local_lock_active = False
        lease_active = False
        owns_running_run = False
        terminal_status: str | None = None
        terminal_payload: dict | None = None
        if run_id in self._active:
            raise ValueError(f"Run {run_id} already has an active executor")
        self._active.add(run_id)
        try:
            await self._acquire_local_gate(cancel_event)
            local_lock_active = True
            lease = resource_lease(cancel_event=cancel_event)
            await lease.__aenter__()
            lease_active = True
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            # Another process may have executed the same queued run while we
            # waited for the lease. Refresh both status and saved repetitions
            # before making even one new provider request.
            current = self.store.run(run_id)
            if current is None:
                raise ValueError("Run disappeared while awaiting inference lease")
            if current["status"] != "queued":
                return
            manifest = current["manifest"]
            model = self.store.model(current["model_id"])
            # Status/error writes belong to the lease owner, not to a contender
            # that may have read "queued" before another runner completed.
            if not model or _model_digest(model) != manifest["model_config_hash"]:
                self.store.finish_run(run_id, "failed", {
                    "run_id": run_id, "error": "Model configuration changed since manifest was frozen"
                })
                return
            if manifest["dataset_hash"] != catalog_hash(manifest["seed"]):
                self.store.finish_run(run_id, "failed", {
                    "run_id": run_id, "error": "Dataset hash mismatch"
                })
                return
            if manifest.get("sandbox_image_id") != sandbox_image_id():
                self.store.finish_run(run_id, "failed", {
                    "run_id": run_id, "error": "Sandbox image identity mismatch"
                })
                return
            # Runtime identity is frozen with the run: a resumed queue item
            # cannot silently mix results from different runner/scorer/provider
            # versions. Pre-fingerprint legacy manifests remain executable,
            # with runtime provenance explicitly unknown in comparisons.
            if "runtime_source_sha256" in manifest:
                sources = manifest["runtime_source_sha256"]
                current_sources = _runtime_source_sha256()
                mandatory = {"runner_runtime", "scoring_runtime"}
                if (not isinstance(sources, dict) or not mandatory.issubset(sources)
                        or any(name not in current_sources or digest != current_sources[name]
                               for name, digest in sources.items())):
                    self.store.finish_run(run_id, "failed", {
                        "run_id": run_id, "error": "Runtime source fingerprint mismatch"
                    })
                    return
            provider = make_provider(model)
            cases = {c["id"]: c for c in generate_catalog(manifest["seed"])}
            done = self.store.completed_keys(run_id)
            if not self._claim_queued_run(run_id, len(done)):
                return
            owns_running_run = True
            self._read_shared_control(run_id, cancel_event)
            control_watcher = asyncio.create_task(
                self._watch_shared_control(run_id, cancel_event),
                name=f"noema-control-{run_id}",
            )
            for test_id in manifest["test_ids"]:
                for repetition in range(manifest["repeats"]):
                    if (test_id, repetition) in done:
                        continue
                    self._read_shared_control(run_id, cancel_event)
                    if cancel_event.is_set():
                        raise asyncio.CancelledError()
                    if run_id in self._pause:
                        self._pause.discard(run_id)
                        # Publish "paused" only after the executor has fully
                        # released its OS lease and local async gate. Resume()
                        # can otherwise observe "paused" while _active is
                        # still set and incorrectly reject immediate resume.
                        terminal_status = "paused"
                        terminal_payload = {"completed": len(done)}
                        return
                    case = cases[test_id]
                    sample = await self._evaluate(case, model, provider, manifest, cancel_event, repetition)
                    self._read_shared_control(run_id, cancel_event)
                    if cancel_event.is_set():
                        raise asyncio.CancelledError()
                    m = sample.metrics
                    item = {
                        "run_id": run_id, "test_id": test_id, "repetition": repetition,
                        "score": sample.grade.get("score"), "status": sample.grade.get("status", "benchmark_error"),
                        "response": sample.content, "details": sample.grade, "duration": m.get("duration"),
                        "ttft": m.get("ttft"), "prompt_tokens": m.get("prompt_tokens"),
                        "completion_tokens": m.get("completion_tokens"), "token_source": m.get("token_source"), "metrics": m,
                    }
                    progress = {"run_id": run_id, "test_id": test_id, "repetition": repetition + 1,
                                "completed": len(done) + 1, "total": len(manifest["test_ids"]) * manifest["repeats"],
                                "status": sample.grade.get("status"), "score": sample.grade.get("score")}
                    # One durable transaction: never publish a progress event
                    # unless the corresponding result is committed. A repeated
                    # key cannot create a duplicate result OR a duplicate SSE.
                    try:
                        inserted = self.store.record_result_and_event(item, progress)
                    except ResultWriteCancelled:
                        # A remote cancel can commit after our last in-memory
                        # control checkpoint but before the SQLite result
                        # write. The Store checks the durable intent in the
                        # SAME transaction as result + event persistence.
                        # Do not record this cancelled attempt or treat the
                        # rejected write as an ordinary runner failure.
                        cancel_event.set()
                        raise asyncio.CancelledError() from None
                    done.add((test_id, repetition))
                    if not inserted:
                        logger.warning("Skipped already-persisted run=%s test=%s rep=%d",
                                       run_id, test_id, repetition)
                    logger.info("run=%s test=%s rep=%d result=%s", run_id, test_id, repetition, sample.grade.get("status"))
            self._read_shared_control(run_id, cancel_event)
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            # Commit the terminal status after resource cleanup. finish_run()
            # arbitrates a concurrent cancellation atomically with the
            # terminal status and its event. Pauses do not turn an already
            # fully-evaluated run into a partial run.
            summary = summarize(manifest, self.store.results(run_id))
            terminal_status = "completed"
            terminal_payload = {"run_id": run_id, "summary": {
                k: summary[k] for k in ("capability_score", "coverage", "capability_official")
            }}
        except asyncio.CancelledError:
            status = "interrupted" if not cancel_event.is_set() else "cancelled"
            if owns_running_run:
                terminal_status = status
                terminal_payload = {"run_id": run_id, "completed": len(done)}
            # A contender cancelled while waiting for a lease does not own
            # the run: never overwrite a live or completed owner's status.
            if status == "interrupted":
                raise
        except Exception as exc:
            if owns_running_run:
                terminal_status = "failed"
                terminal_payload = {
                    "run_id": run_id, "error": f"{type(exc).__name__}: {exc}",
                }
            raise
        finally:
            published: dict | None = None
            try:
                if control_watcher is not None:
                    control_watcher.cancel()
                    await asyncio.gather(control_watcher, return_exceptions=True)
            finally:
                try:
                    if local_lock_active:
                        self.resource_lock.release()
                finally:
                    self._active.discard(run_id)
                    try:
                        if terminal_status is not None:
                            # A second process may start recovery immediately
                            # after the OS lease becomes free. Commit the
                            # terminal transition while STILL owning it;
                            # otherwise mark_interrupted() can strand a fully
                            # scored run between release and finish_run().
                            #
                            # Release the *local* gate and _active slot first,
                            # preserving the terminal-status => local-cleanup
                            # contract required by immediate resume.
                            published = self.store.finish_run(
                                run_id, terminal_status, terminal_payload or {},
                            )
                    finally:
                        if lease_active:
                            await lease.__aexit__(None, None, None)
            # Filesystem report generation must not hold the inference lease.
            # It runs only after an atomically committed "completed" result.
            if (terminal_status == "completed" and published is not None
                    and published["changed"] and published["status"] == "completed"):
                try:
                    from backend.reporting import save_report
                    for fmt in ("json", "html", "csv"):
                        save_report(self.store, run_id, fmt, folder=self.store.path.parent.parent / "reports")
                except (OSError, RuntimeError, ValueError) as exc:
                    self.store.event(run_id, "report_error", {"error": str(exc)})

    async def _acquire_local_gate(self, cancel_event: asyncio.Event) -> None:
        """Acquire the in-process gate without losing it on a cancellation race."""
        request = asyncio.create_task(self.resource_lock.acquire())
        cancellation = asyncio.create_task(cancel_event.wait())
        try:
            finished, _ = await asyncio.wait(
                (request, cancellation), return_when=asyncio.FIRST_COMPLETED)
            if cancellation in finished and cancel_event.is_set():
                raise asyncio.CancelledError()
            await request
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            cancellation.cancel()
            await asyncio.gather(cancellation, return_exceptions=True)
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            # No await between transferring ownership and returning it.
            return
        except BaseException:
            if not request.done():
                request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            if not request.cancelled() and request.exception() is None and request.result():
                self.resource_lock.release()
            raise
        finally:
            cancellation.cancel()

    async def _call_with_cancel(self, awaitable, cancel_event: asyncio.Event):
        request = asyncio.create_task(awaitable)
        cancellation = asyncio.create_task(cancel_event.wait())
        try:
            finished, _ = await asyncio.wait((request, cancellation), return_when=asyncio.FIRST_COMPLETED)
            if cancellation in finished and cancel_event.is_set():
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
                raise asyncio.CancelledError()
            value = await request
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            return value
        finally:
            # Also clean up when the parent worker is cancelled (shutdown),
            # not only when an explicit run cancellation event fires.
            if not request.done():
                request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            cancellation.cancel()
            await asyncio.gather(cancellation, return_exceptions=True)

    async def _grade_isolated(self, case: dict, content: str, cancel_event: asyncio.Event) -> dict:
        """Wait for Docker cleanup before releasing the run's hardware lease.

        Cancelling asyncio.to_thread only cancels its asyncio proxy; the thread
        keeps running. The sandbox accepts a thread-local threading.Event that
        actively stops the underlying docker process.
        """
        from benchmark import programming
        from sandbox import runner as catalog_sandbox
        from sandbox import runner_runtime as safe_sandbox

        stop_signal = threading.Event()

        def work() -> dict:
            # Programming captures the original run_python at import time;
            # debugging imports it inside each grading call. Inject the safe
            # sandbox for both while owning a process-wide lock and restore
            # both references even if grading is cancelled or raises.
            with _SAFE_GRADING_PATCH_LOCK:
                with (patch.object(programming, "run_python", safe_sandbox.run_python),
                      patch.object(catalog_sandbox, "run_python", safe_sandbox.run_python),
                      safe_sandbox.cancellation_scope(stop_signal)):
                    return grade_case(case, content)

        grader = asyncio.create_task(asyncio.to_thread(work))
        watcher = asyncio.create_task(cancel_event.wait())
        try:
            finished, _ = await asyncio.wait((grader, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in finished and cancel_event.is_set():
                stop_signal.set()
                # The thread's cooperative cancellation removes its container.
                await asyncio.shield(grader)
                raise asyncio.CancelledError()
            verdict = await grader
            if cancel_event.is_set():
                raise asyncio.CancelledError()
            return verdict
        except asyncio.CancelledError:
            stop_signal.set()
            # The Python task can be cancelled while grading is in a real
            # Docker process. Wait until the sandbox has actually stopped.
            await asyncio.shield(grader)
            raise
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)

    async def _evaluate(self, case: dict, model: dict, provider, manifest: dict, cancel_event: asyncio.Event, repetition: int) -> Sample:
        max_tokens = max(int(case["max_tokens"]), int(manifest.get("max_tokens") or 0))
        timeout = float(manifest.get("timeout") or case["timeout"]) * float(manifest.get("timeout_multiplier", 1.0))
        estimated_prompt = estimate_tokens(case["prompt"])
        # The generator's target is nominal, NOT a tokenizer measurement.
        # Keep the conservative byte proxy whenever it is larger so that a
        # nominal 8k archive cannot falsely pass a 9k context preflight.
        target_tokens = case.get("metadata", {}).get("target_tokens")
        estimate_basis = "bytes_proxy"
        if case["category"] == "long_context" and type(target_tokens) is int and target_tokens > 0:
            # The calibrated long-context generator is within +/-10% of its
            # nominal tier with the independently verified public Qwen3.8
            # tokenizer. Use the upper edge as a *conservative estimate* for
            # providers whose exact tokenizer has not been attested. This is
            # NOT an exact token count or protection against silent truncation.
            estimated_prompt = max(estimated_prompt, math.ceil(target_tokens * 1.10))
            estimate_basis = "conservative_max_bytes_proxy_target_plus_10pct"
        context_window = model.get("context_window")
        if context_window and estimated_prompt + max_tokens > int(context_window):
            return Sample("", {"score": None, "status": "unsupported", "details": f"Estimated input {estimated_prompt} ({estimate_basis}) + output budget {max_tokens} exceeds configured context {context_window}"},
                          {"prompt_tokens_estimated": estimated_prompt, "token_source": "estimated", "context_preflight": "blocked", "estimate_basis": estimate_basis})
        if case["category"] in {"programming", "debugging"}:
            # A generated answer cannot be graded without a real Docker daemon
            # and our pinned, locally cached sandbox image. Check BEFORE
            # calling a potentially paid or GPU-backed model. This does not
            # install/start a daemon, pull an image, or execute untrusted code.
            from sandbox.runner import _docker_ready
            docker = shutil.which("docker")
            ready = bool(docker) and await asyncio.to_thread(_docker_ready, docker)
            if not ready:
                return Sample(
                    "",
                    {"score": None, "status": "unsupported",
                     "details": "Docker daemon or cached python:3.12-alpine sandbox image unavailable; provider request skipped"},
                    {"prompt_tokens_estimated": estimated_prompt,
                     "token_source": "estimated", "sandbox_preflight": "blocked"},
                )
        if case["category"] == "agentic":
            return await self._agentic(case, provider, manifest, cancel_event, repetition, max_tokens, timeout)
        try:
            for attempt in range(2):
                try:
                    options = {"prompt": case["prompt"], "temperature": manifest["temperature"], "max_tokens": max_tokens,
                               "timeout": timeout, "seed": manifest["seed"] + repetition, "stream": True,
                               **_sampling(manifest)}
                    if isinstance(provider, MockProvider):
                        options["case"] = case
                    comp: Completion = await self._call_with_cancel(provider.complete(**options), cancel_event)
                    if comp.finish_reason == "length" and not comp.content.strip():
                        return Sample("", _completion_truncated(comp, comp.content),
                                      comp.metrics(case["prompt"]))
                    if case["category"] in {"programming", "debugging"}:
                        # Docker start and regression runs are blocking; offload to a worker
                        # thread so the event loop can continue serving SSE and cancellation.
                        grade = await self._grade_isolated(case, comp.content, cancel_event)
                    else:
                        grade = grade_case(case, comp.content)
                    if comp.finish_reason == "length" and grade.get("status") not in {"graded", "wrong"}:
                        return Sample(_bounded_utf8(comp.content), _completion_truncated(comp, comp.content),
                                      comp.metrics(case["prompt"]))
                    if grade["status"] == "graded" and grade["score"] == 0:
                        grade["status"] = "wrong"
                    return Sample(comp.content, grade, comp.metrics(case["prompt"]))
                except ProviderError as exc:
                    if _is_context_limit_error(exc):
                        return Sample("", {"score": None, "status": "unsupported", **_provider_diagnostic(exc)},
                                      {"prompt_tokens_estimated": estimated_prompt, "token_source": "estimated",
                                       "context_preflight": "provider_rejected"})
                    if attempt == 0 and exc.status_code in (429, 500, 502, 503, 504):
                        try:
                            await asyncio.wait_for(cancel_event.wait(), timeout=0.5)
                            raise asyncio.CancelledError()
                        except asyncio.TimeoutError:
                            pass
                        continue
                    status = "timeout" if "timeout" in str(exc).lower() else "provider_error"
                    return Sample("", {"score": None, "status": status, **_provider_diagnostic(exc)}, {"prompt_tokens_estimated": estimated_prompt, "token_source": "estimated"})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Evaluator error for %s", case["id"])
            return Sample("", {"score": None, "status": "benchmark_error", "details": f"{type(exc).__name__}: {exc}"}, {})
        return Sample("", {"score": None, "status": "benchmark_error", "details": "Unexpected retry exhaustion"}, {})

    async def _agentic(self, case: dict, provider, manifest: dict, cancel_event: asyncio.Event, repetition: int, max_tokens: int, timeout: float) -> Sample:
        mod = importlib.import_module("benchmark.agentic")
        session = mod.create_session(case)
        protocol = manifest["tool_protocol"]
        calls = []
        measures = []
        parsed_from_text = False
        used_native_calls = False
        deadline = time.monotonic() + float(timeout)
        try:
            if isinstance(provider, MockProvider):
                for action in mod.reference_plan(case):
                    if time.monotonic() >= deadline:
                        raise asyncio.TimeoutError()
                    outcome = mod.execute(session, action["name"], action["arguments"])
                    calls.append({"name": action["name"], "arguments": action["arguments"], "outcome": outcome})
            else:
                tools = mod.tool_definitions(case)
                if protocol not in ("native", "json"):
                    return Sample("", {"score": None, "status": "unsupported", "details": "Unsupported tool protocol"}, {})
                intro = case["prompt"]
                if protocol == "json":
                    intro += '\nUse a JSON calls array with {name,arguments} entries, or one {"tool":"name","arguments":{...}} at a time. Available tools: ' + json.dumps(tools)
                messages: list[dict] = [{"role": "user", "content": intro}]
                limit = int(case.get("metadata", {}).get("max_steps", 15))
                for _ in range(limit):
                    for attempt in range(2):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise asyncio.TimeoutError()
                        try:
                            comp: Completion = await asyncio.wait_for(
                                self._call_with_cancel(provider.complete(messages=messages, temperature=manifest["temperature"],
                                        max_tokens=max_tokens, timeout=remaining, seed=manifest["seed"] + repetition,
                                        tools=tools if protocol == "native" else None, stream=True,
                                        **_sampling(manifest)), cancel_event),
                                timeout=remaining)
                            break
                        except ProviderError as exc:
                            if attempt == 0 and exc.status_code in (429, 500, 502, 503, 504):
                                backoff = min(0.25, deadline - time.monotonic())
                                if backoff <= 0:
                                    raise asyncio.TimeoutError() from exc
                                try:
                                    await asyncio.wait_for(cancel_event.wait(), timeout=backoff)
                                    raise asyncio.CancelledError()
                                except asyncio.TimeoutError:
                                    continue
                            raise
                    measures.append(comp.metrics(intro))
                    if time.monotonic() >= deadline:
                        raise asyncio.TimeoutError()
                    declared = {t.get("function", {}).get("name") for t in tools}
                    native: list[tuple[str, dict, dict]] = []
                    if protocol == "native" and comp.tool_calls:
                        for call in comp.tool_calls:
                            if not isinstance(call, dict):
                                continue
                            fn = call.get("function", {})
                            if not isinstance(fn, dict) or fn.get("name") not in declared:
                                continue
                            try:
                                args = json.loads(fn.get("arguments") or "{}")
                            except (ValueError, TypeError):
                                continue
                            if not isinstance(args, dict):
                                continue
                            native.append((fn["name"], args, call))
                    if native:
                        used_native_calls = True
                        valid_calls = [row[2] for row in native]
                        messages.append({"role": "assistant", "content": comp.content or None, "tool_calls": valid_calls})
                        for name, args, call in native:
                            if time.monotonic() >= deadline:
                                raise asyncio.TimeoutError()
                            if mod.assess(session).get("score") == 1 or session["operations_used"] >= session["max_operations"]:
                                # Every announced native call needs a tool reply,
                                # even when the goal or operation budget stops
                                # further execution within the same batch.
                                output = {"ok": False, "error": "Operation budget or goal already reached; tool not executed"}
                            else:
                                output = mod.execute(session, name, args)
                                calls.append({"name": name, "arguments": args, "outcome": output})
                            messages.append({"role": "tool", "tool_call_id": call.get("id") or "call",
                                             "content": json.dumps(output)})
                    else:
                        # Some local servers alternate native tool_calls and
                        # JSON-in-content across turns, even when native tools
                        # were supplied. Treat content as a verified fallback.
                        pending = _decode_tool_text(comp.content, tools)
                        if not pending:
                            if comp.finish_reason == "length":
                                grade = _completion_truncated(comp, comp.content)
                                return Sample(json.dumps(calls, ensure_ascii=False), grade,
                                              {"tool_protocol": protocol, "effective_tool_protocol":
                                               "text" if parsed_from_text else protocol,
                                               "parsed_from_text": parsed_from_text,
                                               "operations": len(calls), **comp.metrics(intro)})
                            break
                        parsed_from_text = True
                        outcomes = []
                        for step in pending:
                            if time.monotonic() >= deadline:
                                raise asyncio.TimeoutError()
                            name, args = step["name"], step["arguments"]
                            output = mod.execute(session, name, args)
                            calls.append({"name": name, "arguments": args, "outcome": output})
                            outcomes.append({"name": name, "result": output})
                            if mod.assess(session).get("score") == 1 or session["operations_used"] >= session["max_operations"]:
                                break
                        messages.extend([{"role": "assistant", "content": comp.content},
                                         {"role": "user", "content": "Tool results: " +
                                          json.dumps(outcomes, ensure_ascii=False) +
                                          ". Continue with the next tool action until the task is complete."}])
                    grade_now = mod.assess(session)
                    if grade_now.get("score") == 1 or session["operations_used"] >= session["max_operations"]:
                        break
            if time.monotonic() >= deadline:
                raise asyncio.TimeoutError()
            grade = mod.assess(session)
            status = grade.get("status", "graded")
            if status == "graded" and grade.get("score") == 0:
                status = "wrong"
            usage = {"duration": sum(x.get("duration", 0) for x in measures),
                     "ttft": measures[0].get("ttft") if measures else None,
                     "prompt_tokens": sum(x.get("prompt_tokens") or 0 for x in measures),
                     "completion_tokens": sum(x.get("completion_tokens") or 0 for x in measures),
                     "token_source": "synthetic" if isinstance(provider, MockProvider) else "provider" if measures and all(x.get("token_source") == "provider" for x in measures) else "estimated",
                     "tool_protocol": protocol,
                     "effective_tool_protocol": ("mixed" if used_native_calls and parsed_from_text else
                                                 "text" if parsed_from_text else protocol),
                     "parsed_from_text": parsed_from_text, "operations": len(calls)}
            return Sample(json.dumps(calls, ensure_ascii=False), {"score": grade.get("score"), "status": status, "details": grade.get("details", "")}, usage)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            return Sample(json.dumps(calls), {"score": None, "status": "timeout",
                    "details": f"Agentic test exceeded its total {timeout}s deadline"}, {})
        except ProviderError as exc:
            status = ("unsupported" if _is_context_limit_error(exc) else
                      "timeout" if "timeout" in str(exc).lower() else "provider_error")
            return Sample(json.dumps(calls), {"score": None, "status": status, **_provider_diagnostic(exc)},
                          {"tool_protocol": protocol,
                           "effective_tool_protocol": "mixed" if parsed_from_text and used_native_calls else "text" if parsed_from_text else protocol,
                           "parsed_from_text": parsed_from_text, "operations": len(calls)})
        except Exception as exc:
            logger.exception("Agentic grader error")
            return Sample(json.dumps(calls), {"score": None, "status": "benchmark_error", "details": f"{type(exc).__name__}: {exc}"}, {})

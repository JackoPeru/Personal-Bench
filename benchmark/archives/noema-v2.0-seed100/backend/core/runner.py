"""Serial, resumable benchmark runner shared by the CLI and HTTP API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import importlib
import json
import logging
import math
import re
import shutil
import subprocess
import threading
import time
from typing import Any

from backend.core.catalog import DATASET_VERSION, MODULES, catalog_hash, category_from_suite, estimate_tokens, generate_catalog, grade_case
from backend.core.resource_lock import resource_lease
from backend.core.scoring import summarize
from backend.providers.openai import Completion, MockProvider, ProviderError, make_provider
from backend.storage.db import ResultWriteCancelled, Store, encode, utcnow

logger = logging.getLogger("noema.runner")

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
    return {k: config.get(k) for k in ("id", "name", "family", "parameters", "quantization", "engine", "base_url", "provider_model", "context_window", "hardware", "tool_protocol")}


def _model_digest(config: dict) -> str:
    return sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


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


def build_manifest(model: dict, *, seed: int = 100, repeats: int = 1, suite: str = "full", test_ids: list[str] | None = None,
                   temperature: float = 0.0, max_tokens: int | None = None, timeout: float | None = None) -> dict:
    if repeats < 1 or repeats > 50:
        raise ValueError("repeats must be between 1 and 50")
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
    return {
        "dataset_version": DATASET_VERSION, "dataset_hash": catalog_hash(seed), "seed": seed,
        "test_ids": [x["id"] for x in selected], "suite": suite, "repeats": repeats,
        "temperature": temperature, "max_tokens": max_tokens, "timeout": timeout,
        "tool_protocol": model.get("tool_protocol", "native"), "model": _model_identity(model),
        "sandbox_image_id": sandbox_image_id(),
        "model_config_hash": _model_digest(model), "synthetic": model.get("base_url") == "mock://local",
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
        for run in reversed(self.store.runs(10000)):
            if run["status"] == "queued":
                await self.queue.put(run["id"])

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
            run_id = await self.queue.get()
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
        from sandbox.runner import cancellation_scope

        stop_signal = threading.Event()

        def work() -> dict:
            with cancellation_scope(stop_signal):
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
        max_tokens = manifest["max_tokens"] or case["max_tokens"]
        timeout = manifest["timeout"] or case["timeout"]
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
                               "timeout": timeout, "seed": manifest["seed"] + repetition, "stream": True}
                    if isinstance(provider, MockProvider):
                        options["case"] = case
                    comp: Completion = await self._call_with_cancel(provider.complete(**options), cancel_event)
                    if case["category"] in {"programming", "debugging"}:
                        # Docker start and regression runs are blocking; offload to a worker
                        # thread so the event loop can continue serving SSE and cancellation.
                        grade = await self._grade_isolated(case, comp.content, cancel_event)
                    else:
                        grade = grade_case(case, comp.content)
                    if grade["status"] == "graded" and grade["score"] == 0:
                        grade["status"] = "wrong"
                    return Sample(comp.content, grade, comp.metrics(case["prompt"]))
                except ProviderError as exc:
                    if _is_context_limit_error(exc):
                        return Sample("", {"score": None, "status": "unsupported", "details": str(exc)},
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
                    return Sample("", {"score": None, "status": status, "details": str(exc)}, {"prompt_tokens_estimated": estimated_prompt, "token_source": "estimated"})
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
                                        tools=tools if protocol == "native" else None, stream=True), cancel_event),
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
                    if protocol == "native":
                        if not comp.tool_calls:
                            break
                        messages.append({"role": "assistant", "content": comp.content or None, "tool_calls": comp.tool_calls})
                        for call in comp.tool_calls:
                            if time.monotonic() >= deadline:
                                raise asyncio.TimeoutError()
                            func = call.get("function", {})
                            try:
                                args = json.loads(func.get("arguments") or "{}")
                            except json.JSONDecodeError:
                                args = {"_invalid_json": func.get("arguments")}
                            output = mod.execute(session, func.get("name", ""), args)
                            calls.append({"name": func.get("name"), "arguments": args, "outcome": output})
                            messages.append({"role": "tool", "tool_call_id": call.get("id", "call"), "content": json.dumps(output)})
                    else:
                        try:
                            action = json.loads(comp.content.strip().removeprefix("```json").removesuffix("```").strip())
                        except (json.JSONDecodeError, AttributeError):
                            break
                        if not isinstance(action, dict):
                            break
                        batch = action.get("calls")
                        if isinstance(batch, list):
                            pending = batch
                        elif "tool" in action:
                            pending = [action]
                        else:
                            break
                        if not pending:
                            break
                        outcomes = []
                        for step in pending:
                            if time.monotonic() >= deadline:
                                raise asyncio.TimeoutError()
                            if not isinstance(step, dict):
                                break
                            tool_name = step.get("name", step.get("tool", ""))
                            arguments = step.get("arguments", {})
                            output = mod.execute(session, tool_name, arguments)
                            calls.append({"name": tool_name, "arguments": arguments, "outcome": output})
                            outcomes.append(output)
                            if mod.assess(session).get("score") == 1 or session["operations_used"] >= session["max_operations"]:
                                break
                        if outcomes:
                            messages.extend([{"role": "assistant", "content": comp.content},
                                             {"role": "user", "content": "Tool results: " + json.dumps(outcomes) + ". Continue until task complete."}])
                    grade_now = mod.assess(session)
                    if grade_now.get("score") == 1:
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
                     "tool_protocol": protocol, "operations": len(calls)}
            return Sample(json.dumps(calls, ensure_ascii=False), {"score": grade.get("score"), "status": status, "details": grade.get("details", "")}, usage)
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            return Sample(json.dumps(calls), {"score": None, "status": "timeout",
                    "details": f"Agentic test exceeded its total {timeout}s deadline"}, {})
        except ProviderError as exc:
            status = ("unsupported" if _is_context_limit_error(exc) else
                      "timeout" if "timeout" in str(exc).lower() else "provider_error")
            return Sample(json.dumps(calls), {"score": None, "status": status, "details": str(exc)}, {})
        except Exception as exc:
            logger.exception("Agentic grader error")
            return Sample(json.dumps(calls), {"score": None, "status": "benchmark_error", "details": f"{type(exc).__name__}: {exc}"}, {})

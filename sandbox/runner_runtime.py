"""Runtime sandbox with trustworthy host-side timeout attribution.

The host keeps each expected answer.  Each hidden input is sent individually to
one ephemeral container; no container receives the answer or the other inputs.
There is deliberately no local execution fallback when Docker is unavailable.

Prerequisite: a locally cached, trusted ``python:3.12-alpine`` Docker image.
The runner uses ``--pull=never`` and does not perform any downloads.

This is an isolated runtime copy of the frozen catalog sandbox.  Keep the
catalog's source and fingerprint unchanged.  Exit codes and stderr are
controlled by the submitted process and cannot attest a CPU-limit timeout.
Only an observed host watchdog deadline may produce a timeout status.
"""

from __future__ import annotations

import ast
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator

from sandbox import runner as _catalog_runner

_IMAGE = "python:3.12-alpine"
_MAX_SOURCE_BYTES = 65536
_MAX_OUTPUT_BYTES = 65536
_MAX_TESTS = 64
# The normal benchmark grading scope is entered by the main runner from
# sandbox.runner.  Sharing its event is essential: cancelling that scope must
# still terminate the Docker process while this runtime adapter is active.
_CANCELLATION = _catalog_runner._CANCELLATION


@contextmanager
def cancellation_scope(event: threading.Event) -> Iterator[None]:
    """Attach a cooperative stop event to the current grading thread.

    Enter this scope in the thread running run_python.
    Nested scopes restore the previous event, including on exceptions.
    Triggering event.set() from another thread cancels the active Docker
    process and discards partial test results.
    """
    previous = getattr(_CANCELLATION, "event", None)
    _CANCELLATION.event = event
    try:
        yield
    finally:
        if previous is None:
            del _CANCELLATION.event
        else:
            _CANCELLATION.event = previous


def _cancel_event() -> threading.Event | None:
    return getattr(_CANCELLATION, "event", None)


def _cancelled() -> bool:
    event = _cancel_event()
    return event is not None and event.is_set()


def _cancel_result(total: int) -> dict:
    return {"status": "cancelled", "passed": 0, "total": total,
            "details": "Sandbox execution cancelled."}

# This is trusted runner code, placed in a read-only mount next to the submitted
# source.  It reads only the current case from stdin and writes one JSON result.
_HARNESS = r'''import json
import os
import pathlib
import resource
import signal
import sys

cpu = int(sys.argv[1])

def _cpu_timeout(_signum, _frame):
    os.write(2, b"NOEMA_CPU_TIMEOUT\n")
    os._exit(124)

signal.signal(signal.SIGXCPU, _cpu_timeout)
# Keep the hard SIGKILL beyond the host wall watchdog (cpu + 8 seconds).
# If a submission replaces the SIGXCPU handler, the host will still report
# timeout instead of misclassifying CPU hard-limit SIGKILL as memory OOM.
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 16))
# A successful Python/container startup is distinct from Docker CLI failures.
# Submitted code may itself exit(125/126/127); these are not daemon errors.
sys.stderr.write("NOEMA_CONTAINER_STARTED\n")
sys.stderr.flush()
source = pathlib.Path("/submission/answer.py").read_text(encoding="utf-8")
namespace = {"__name__": "__submission__"}
exec(compile(source, "/submission/answer.py", "exec"), namespace)
answer = namespace["solve"](sys.stdin.read())
if not isinstance(answer, str):
    raise TypeError("solve must return str")
sys.stdout.write(json.dumps({"answer": answer}, ensure_ascii=False))
'''


def _unwrap_code(code: object) -> object:
    """Accept one enclosing Markdown code block around Python source."""
    if not isinstance(code, str):
        return code
    lines = code.strip().splitlines()
    marker = chr(96) * 3
    if len(lines) >= 3 and lines[0].strip().lower() in (
        marker, marker + "python", marker + "py"
    ) and lines[-1].strip() == marker:
        return "\n".join(lines[1:-1]) + "\n"
    return code


def _check_code(code: object) -> bool:
    if not isinstance(code, str) or not code.strip():
        return False
    try:
        source_bytes = code.encode("utf-8")
    except UnicodeError:
        return False
    if len(source_bytes) > _MAX_SOURCE_BYTES:
        return False
    try:
        tree = ast.parse(code)
        # Validation only; compile does not execute candidate code on host.
        compile(tree, "<noema-submission>", "exec")
    except (SyntaxError, UnicodeError, ValueError, OverflowError,
            RecursionError, MemoryError):
        return False
    return any(
        isinstance(node, ast.FunctionDef) and node.name == "solve"
        for node in tree.body
    )


def _docker_ready(docker: str) -> bool:
    """Require a reachable daemon and a preloaded image; never pull from net."""
    for cmd in (
        [docker, "info", "--format", "{{.ServerVersion}}"],
        [docker, "image", "inspect", _IMAGE, "--format", "{{.Id}}"],
    ):
        if _cancelled():
            return False
        try:
            result = subprocess.run(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, timeout=6, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return False
        if result.returncode != 0 or not result.stdout.strip():
            return False
    return not _cancelled()


def _remove_container(docker: str, name: str) -> None:
    try:
        subprocess.run(
            [docker, "rm", "--force", name], stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass


def _kill_cli(process: subprocess.Popen) -> None:
    """Ignore a Docker CLI that already exited while cleanup was in flight."""
    try:
        process.kill()
    except ProcessLookupError:
        pass


def _limited_read(stream, buffer: bytearray, overflow: threading.Event) -> None:
    try:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                break
            remaining = _MAX_OUTPUT_BYTES - len(buffer)
            if len(chunk) > remaining:
                buffer.extend(chunk[:max(remaining, 0)])
                overflow.set()
                break
            buffer.extend(chunk)
    except (OSError, ValueError):
        overflow.set()


def _limited_write(stream, data: bytes) -> None:
    """Avoid a blocking host-side write while Docker is starting or stalled."""
    try:
        stream.write(data)
        stream.flush()
    except (BrokenPipeError, OSError, ValueError):
        pass
    finally:
        try:
            stream.close()
        except (OSError, ValueError):
            pass


def _run_one(docker: str, directory: str, data: str,
             timeout: int, memory_mb: int) -> tuple[bool | None | str, str]:
    """One input per container; timeout/cancel are not incorrect answers."""
    if _cancelled():
        return "cancelled", "cancelled"
    name = "noema-" + uuid.uuid4().hex[:20]
    # Docker invokes Python without a shell.  The submission folder is mounted
    # read-only and Docker blocks container networking, capabilities and writes.
    cmd = [
        docker, "run", "--rm", "--pull=never", "--name", name,
        "--interactive", "--network", "none", "--read-only", "--ipc", "none",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
        "--pids-limit", "32", "--cpus", "1.0",
        "--memory", f"{memory_mb}m", "--memory-swap", f"{memory_mb}m",
        "--user", "65534:65534", "--ulimit", "nofile=64:64",
        "--ulimit", "core=0:0",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=8m",
        "--mount", f"type=bind,source={directory},target=/submission,readonly",
        "--workdir", "/submission", "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--env", "PYTHONHASHSEED=0", "--env", "PYTHONIOENCODING=utf-8",
        _IMAGE, "python", "-I", "-S", "-B", "/submission/harness.py",
        str(timeout),
    ]
    try:
        process = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
    except OSError:
        return None, "sandbox_unavailable"

    stdout = bytearray()
    stderr = bytearray()
    overflow = threading.Event()
    out_thread = threading.Thread(
        target=_limited_read, args=(process.stdout, stdout, overflow), daemon=True,
    )
    err_thread = threading.Thread(
        target=_limited_read, args=(process.stderr, stderr, overflow), daemon=True,
    )
    input_thread = threading.Thread(
        target=_limited_write, args=(process.stdin, data.encode("utf-8")),
        daemon=True,
    )
    out_thread.start()
    err_thread.start()
    input_thread.start()
    wall_timed_out = False
    output_limited = False
    cancelled = False
    try:
        # The hard limit includes bounded startup overhead; the harness also
        # applies an in-container CPU-time limit with resource.setrlimit.
        deadline = time.monotonic() + timeout + 8
        while True:
            if _cancelled():
                cancelled = True
                try:
                    _kill_cli(process)
                finally:
                    # The Docker CLI may already be exiting; still force the
                    # container itself down even if killing the CLI fails.
                    _remove_container(docker, name)
                break
            if process.poll() is not None:
                break
            if overflow.is_set():
                output_limited = True
                _remove_container(docker, name)
                _kill_cli(process)
                break
            if time.monotonic() >= deadline:
                wall_timed_out = True
                _remove_container(docker, name)
                _kill_cli(process)
                break
            event = _cancel_event()
            if event is None:
                time.sleep(0.02)
            else:
                event.wait(0.02)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            _kill_cli(process)
            process.wait(timeout=2)
        out_thread.join(timeout=1)
        err_thread.join(timeout=1)
        input_thread.join(timeout=1)
    finally:
        if process.poll() is None:
            _kill_cli(process)
            _remove_container(docker, name)
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                pipe.close()

    if cancelled or _cancelled():
        return "cancelled", "cancelled"
    if wall_timed_out:
        return "timeout", "timeout"
    # Docker CLI reserves these codes; when our trusted harness started, the
    # same code originated inside the container (possibly from os._exit()).
    if (process.returncode in (125, 126, 127) and
            b"NOEMA_CONTAINER_STARTED\n" not in stderr):
        return None, "sandbox_unavailable"
    # A model can execute os._exit(124) or os._exit(152), emit either marker
    # on stderr, or replace the SIGXCPU handler.  These are not reliable proof
    # of CPU exhaustion.  The host watchdog above is the only authority for
    # a timeout; other exit codes are scored as execution failures.
    if output_limited or overflow.is_set():
        return False, "output_limit"
    if process.returncode in (137, -9):
        # SIGKILL can mean memory OOM or CPU hard limit; it is ambiguous.
        return False, "resource_limit"
    if process.returncode != 0:
        return False, "runtime_error"
    try:
        obj = json.loads(stdout.decode("utf-8"))
        if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
            return True, obj["answer"]
    except (UnicodeError, ValueError):
        pass
    return False, "invalid_output"


def run_python(code: str, cases: list[dict], timeout: int = 3,
               memory_mb: int = 128) -> dict:
    """Grade isolated inputs against host-side expected strings.

    Return ``status``, ``passed``, ``total`` and ``details``.  ``details`` never
    contains a hidden input, hidden answer, submission stdout or error trace.
    Docker absent, daemon unreachable, or image missing => ``unsupported``.
    Any failure to run user code inside Docker is a failed test, never host exec.
    """
    if _cancelled():
        return _cancel_result(len(cases) if isinstance(cases, list) else 0)
    code = _unwrap_code(code)
    if not _check_code(code):
        return {"status": "invalid", "passed": 0, "total": 0,
                "details": "Python source must define def solve(data: str) -> str."}
    def _valid_case(case: object) -> bool:
        if not isinstance(case, dict):
            return False
        if not isinstance(case.get("input"), str) or not isinstance(case.get("expected"), str):
            return False
        try:
            return (len(case["input"].encode("utf-8")) <= 65536 and
                    len(case["expected"].encode("utf-8")) <= 65536)
        except UnicodeError:
            return False

    if (not isinstance(cases, list) or not 1 <= len(cases) <= _MAX_TESTS or
            any(not _valid_case(case) for case in cases)):
        return {"status": "benchmark_error", "passed": 0, "total": 0,
                "details": "Malformed internal test cases."}
    if not isinstance(timeout, int) or not 1 <= timeout <= 30 or \
            not isinstance(memory_mb, int) or not 64 <= memory_mb <= 512:
        return {"status": "benchmark_error", "passed": 0, "total": 0,
                "details": "Invalid sandbox resource limits."}
    docker = shutil.which("docker")
    if _cancelled():
        return _cancel_result(len(cases))
    if not docker or not _docker_ready(docker):
        if _cancelled():
            return _cancel_result(len(cases))
        return {"status": "unsupported", "passed": 0, "total": len(cases),
                "details": "Docker daemon and cached Python 3.12 image required."}

    passed = 0
    try:
        with tempfile.TemporaryDirectory(prefix="noema-sandbox-") as folder:
            # Linux temporary directories default to mode 0700.  The
            # unprivileged container UID 65534 must traverse this read-only
            # bind mount.  Nothing private (inputs/oracles) is stored here.
            os.chmod(folder, 0o755)
            for filename, contents in (("answer.py", code), ("harness.py", _HARNESS)):
                path = Path(folder, filename)
                path.write_text(contents, encoding="utf-8")
                # The container's nobody user must be able to read both files,
                # including on hosts with a restrictive umask.
                path.chmod(0o644)
            for case in cases:
                if _cancelled():
                    return _cancel_result(len(cases))
                ok, output = _run_one(docker, folder, case["input"],
                                      timeout, memory_mb)
                if ok == "cancelled" or _cancelled():
                    return _cancel_result(len(cases))
                if ok == "timeout":
                    return {"status": "timeout", "passed": 0,
                            "total": len(cases),
                            "details": "Sandbox execution timed out."}
                if ok is None:
                    return {"status": "unsupported", "passed": 0,
                            "total": len(cases),
                            "details": "Docker execution unavailable."}
                # The expected answer stays in the grading process: only the
                # current input is written to the container's stdin.
                if ok and output == case["expected"]:
                    passed += 1
    except (OSError, UnicodeError):
        if _cancelled():
            return _cancel_result(len(cases))
        return {"status": "benchmark_error", "passed": 0, "total": len(cases),
                "details": "Host sandbox setup failed."}
    if _cancelled():
        return _cancel_result(len(cases))
    return {"status": "graded", "passed": passed, "total": len(cases),
            "details": f"{passed}/{len(cases)} hidden tests passed."}

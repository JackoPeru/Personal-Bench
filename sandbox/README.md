# NOEMA programming sandbox

The interface is:

    run_python(code: str, cases: list[dict], timeout: int = 3,
               memory_mb: int = 128) -> dict

Each case has internal string fields input and expected. The candidate
receives only the current input string via stdin. The expected string stays
in the host grading process. Every input starts a separate Docker container.
Hidden inputs and reference source are never included in a model prompt.

The runner requires a Docker daemon and a locally cached, trusted image named
python:3.12-alpine. Docker uses --pull=never. Before taking a benchmark
environment offline, preload this image from a trusted image archive.
Missing Docker or image returns unsupported. There is no host Python fallback.

Every container runs as UID 65534, without networking, with a read-only root
filesystem and read-only submission bind mount, dropped capabilities,
no-new-privileges, memory/CPU/PID/file descriptor limits, and a small
temporary filesystem. A Python CPU-time limit complements a host deadline.
Host output capture is bounded. Timed-out containers are forcibly removed.

The submission must define a top-level synchronous solve(data: str) -> str.
The returned string is compared exactly. Startup prints, exceptions,
timeouts, wrong return types and wrong answers fail individual tests.
Invalid syntax or absent solve produce invalid. Details never contain
private inputs, expected answers or exception traces.

Local validation:

    python -m unittest -v sandbox.tests.test_programming

These tests execute only trusted authored references on the host.
Untrusted submissions are never executed on the host. Live sandbox checks
require Docker and the cached image, unavailable on the current Windows PATH.

"""Advisory cross-process lease for one shared local inference installation.

The API worker, its performance endpoint and independent CLI processes use the
same OS file lock. No GPU API is touched. A dead process releases the kernel
lock automatically; the small lock file may remain on disk.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import errno
import os
from pathlib import Path
from collections.abc import AsyncIterator

from backend.storage.db import PROJECT_ROOT


# Keep the default shared per-installation lock so distinct result directories
# cannot accidentally use the same inference hardware concurrently. Isolated
# test installations can explicitly opt into their own lock path without
# acquiring or creating the production installation's lock file.
LOCK_PATH = Path(os.environ.get("NOEMA_INFERENCE_LOCK", str(PROJECT_ROOT / "data" / "inference.lock")))


def _try_acquire(stream) -> None:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _release(stream) -> None:
    stream.seek(0)
    if os.name == "nt":
        import msvcrt
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


@asynccontextmanager
async def resource_lease(path: str | Path = LOCK_PATH, *,
                         cancel_event: asyncio.Event | None = None) -> AsyncIterator[None]:
    """Wait without blocking the event loop until all other NOEMA jobs end.

    The lock spans the capability suite or performance suite as a unit.
    Cancellation while waiting is safe and closes the local handle.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = target.open("a+b", buffering=0)
    locked = False
    try:
        if stream.seek(0, os.SEEK_END) == 0:
            stream.write(b"\0")
        while not locked:
            if cancel_event is not None and cancel_event.is_set():
                raise asyncio.CancelledError()
            try:
                _try_acquire(stream)
                locked = True
            except OSError as exc:
                if exc.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                    raise
                if cancel_event is None:
                    await asyncio.sleep(0.1)
                else:
                    try:
                        await asyncio.wait_for(cancel_event.wait(), timeout=0.1)
                    except asyncio.TimeoutError:
                        pass
        if cancel_event is not None and cancel_event.is_set():
            raise asyncio.CancelledError()
        yield
    finally:
        try:
            if locked:
                _release(stream)
        finally:
            stream.close()

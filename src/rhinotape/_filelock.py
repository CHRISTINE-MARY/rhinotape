"""Cross-platform reentrant advisory file locking for multi-process cassette writes."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

if sys.platform == "win32":
    import msvcrt  # pragma: no cover
else:
    import fcntl


@dataclass
class _LockState:
    rlock: threading.RLock = field(default_factory=threading.RLock)
    depth: int = 0
    fd: int | None = None


_STATES_GUARD = threading.Lock()
_LOCK_STATES: dict[Path, _LockState] = {}


def _get_lock_state(resolved_target: Path) -> _LockState:
    with _STATES_GUARD:
        state = _LOCK_STATES.get(resolved_target)
        if state is None:
            state = _LockState()
            _LOCK_STATES[resolved_target] = state
        return state


def _lock_file_for_target(resolved_target: Path) -> Path:
    digest = hashlib.sha256(str(resolved_target).encode("utf-8")).hexdigest()[:24]
    lock_dir = Path(tempfile.gettempdir()) / "rhinotape-locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    return lock_dir / f"{digest}.lock"


def _acquire_os_lock(fd: int, timeout: float) -> None:
    deadline = time.monotonic() + max(0.0, timeout)
    sleep_s = 0.005
    while True:
        try:
            if sys.platform == "win32":  # pragma: no cover
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout:.2f}s waiting for cassette file lock."
                ) from exc
            time.sleep(min(sleep_s, max(0.001, deadline - time.monotonic())))
            sleep_s = min(0.05, sleep_s * 1.5)


def _release_os_lock(fd: int) -> None:
    try:
        if sys.platform == "win32":  # pragma: no cover
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def advisory_file_lock(target_path: Path, *, timeout: float = 15.0) -> Iterator[None]:
    """Serialize concurrent thread and process writes targeting `target_path`.

    Lock sidecars live in the system temp directory so cassette directories remain
    clean and read-only source trees are never polluted. Safe for same-thread reentrancy.
    """
    resolved = target_path.resolve()
    state = _get_lock_state(resolved)
    if not state.rlock.acquire(timeout=timeout):
        raise TimeoutError(f"Timed out waiting for thread lock on {target_path}.")
    acquired_os = False
    try:
        if state.depth == 0:
            lock_path = _lock_file_for_target(resolved)
            fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                if sys.platform == "win32" and os.fstat(fd).st_size == 0:  # pragma: no cover
                    os.write(fd, b"\0")
                _acquire_os_lock(fd, timeout)
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            state.fd = fd
            acquired_os = True
        state.depth += 1
        try:
            yield
        finally:
            state.depth -= 1
            if state.depth == 0 and state.fd is not None:
                fd_to_close = state.fd
                state.fd = None
                try:
                    if acquired_os:
                        _release_os_lock(fd_to_close)
                finally:
                    try:
                        os.close(fd_to_close)
                    except OSError:
                        pass
    finally:
        state.rlock.release()

"""Hard-deadline process-tree supervisor (last-resort cleanup 15s before Kaggle's 9h cap)."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Mapping


def supervise_process_tree(
    command: list[str],
    *,
    env: Mapping[str, str] | None = None,
    deadline_epoch: float,
    grace_seconds: float = 10.0,
) -> None:
    """Run `command` in its own session and tear down all descendants before `deadline_epoch`."""
    remaining = deadline_epoch - time.time()
    if remaining <= 0:
        raise TimeoutError("Deadline already elapsed before launch")

    deadline = time.monotonic() + remaining
    child = subprocess.Popen(command, env=dict(env) if env is not None else None, start_new_session=True)

    try:
        import psutil  # type: ignore[import-untyped]
    except ImportError:
        psutil = None

    known: set[object] = set()
    if psutil is not None:
        known.add(psutil.Process(child.pid))

    def _track_children() -> None:
        if psutil is None:
            return
        for proc in list(known):
            try:
                if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:  # type: ignore[attr-defined]
                    known.discard(proc)
                    continue
                known.update(proc.children(recursive=True))  # type: ignore[attr-defined]
            except psutil.NoSuchProcess:
                known.discard(proc)

    prev_handlers: dict[int, object] = {}

    def _on_signal(signum: int, _frame: object) -> None:
        raise InterruptedError(f"Supervisor received signal {signum}")

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.signal(sig, _on_signal)
        while child.poll() is None:
            _track_children()
            if time.monotonic() >= deadline:
                raise TimeoutError("Supervisor wall-clock deadline reached")
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))
        if child.returncode:
            raise subprocess.CalledProcessError(child.returncode, command)
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)  # type: ignore[arg-type]
        _track_children()
        if psutil is not None and known:
            for proc in known:
                with contextlib.suppress(psutil.NoSuchProcess):
                    proc.terminate()  # type: ignore[attr-defined]
            _, alive = psutil.wait_procs(list(known), timeout=grace_seconds)
            _track_children()
            for proc in set(alive) | known:
                with contextlib.suppress(psutil.NoSuchProcess):
                    proc.kill()  # type: ignore[attr-defined]
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(child.pid, signal.SIGKILL)
        with contextlib.suppress(subprocess.TimeoutExpired):
            child.wait(timeout=5)

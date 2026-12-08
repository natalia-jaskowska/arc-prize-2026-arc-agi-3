"""Background vLLM engine watchdog with process-group cleanup and automatic recovery.

Monitors the inference server every `poll_s` seconds (default 20 s). If the server exits:
1. Invokes `on_exit()` (which extends per-game failure tolerance from 10 to 200 retries so
   active games wait out the reload instead of forfeiting).
2. Prints the tail of the server log for postmortem visibility.
3. Kills any lingering child processes in the server's process group so VRAM is fully freed.
4. Restarts the engine (up to `max_restarts`, default 3) and polls `/health` for up to 60 min.
"""

from __future__ import annotations

import os
import signal
import threading
import time
from typing import Any
from collections.abc import Callable
import urllib.request

MARKER = "#ARC3_GUARD"


def _kill_process_group(proc: Any) -> None:
    """Terminate the server and all descendants via its POSIX session PGID."""
    pid = getattr(proc, "pid", None)
    if pid is None:
        return
    try:
        proc.kill()
    except Exception:
        pass
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, AttributeError):
        pass


class ServerGuard:
    """Daemon watchdog that restarts a crashed vLLM engine without aborting active games."""

    def __init__(
        self,
        launch: Callable[[], Any],
        health_url: str,
        log_path: str | None = None,
        *,
        poll_s: float = 20.0,
        ready_timeout_s: float = 3600.0,
        max_restarts: int = 3,
        kill_test_after_s: float | None = None,
        on_new_proc: Callable[[Any], None] | None = None,
        on_exit: Callable[[], None] | None = None,
        settle_s: float = 20.0,
        report_every_s: float = 120.0,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
        opener: Callable[[str], Any] | None = None,
        printer: Callable[..., None] = print,
        killpg: Callable[[Any], None] | None = None,
    ) -> None:
        self.launch = launch
        self.health_url = health_url
        self.log_path = log_path
        self.poll_s = poll_s
        self.ready_timeout_s = ready_timeout_s
        self.max_restarts = max_restarts
        self.kill_test_after_s = kill_test_after_s
        self.on_new_proc = on_new_proc
        self.on_exit = on_exit
        self.settle_s = settle_s
        self.report_every_s = report_every_s
        self.sleep = sleep
        self.monotonic = monotonic
        self.opener = opener or (lambda url: urllib.request.urlopen(url, timeout=5))
        self.printer = printer
        self.killpg = killpg or _kill_process_group

        self.proc: Any = None
        self.started_at: float = 0.0
        self.restarts: int = 0
        self.stopped: bool = False
        self.killed_for_test: bool = False
        self.thread: threading.Thread | None = None
        self.events: list[tuple[str, float]] = []

    def start(self, proc: Any) -> threading.Thread:
        self.proc = proc
        self.started_at = self.monotonic()
        self.thread = threading.Thread(target=self._run, daemon=True, name="arc3-server-guard")
        self.thread.start()
        return self.thread

    def stop(self) -> None:
        self.stopped = True

    def _say(self, msg: str) -> None:
        self.printer(f"{MARKER} {msg}", flush=True)

    def _elapsed(self) -> float:
        return self.monotonic() - self.started_at

    def _run(self) -> None:
        try:
            while not self.stopped:
                self.check_once()
                if self.stopped:
                    break
                self.sleep(self.poll_s)
        except Exception as exc:
            self._say(f"guard error {exc!r}; stopping watchdog")

    def check_once(self) -> None:
        """Inspect server process once and trigger restart recovery if it exited."""
        if (
            self.kill_test_after_s is not None
            and not self.killed_for_test
            and self._elapsed() >= self.kill_test_after_s
            and self.proc.poll() is None
        ):
            self.killed_for_test = True
            self._say(f"test kill triggered at {self._elapsed():.0f}s")
            self.events.append(("test_kill", self._elapsed()))
            self.proc.kill()

        code = self.proc.poll()
        if code is None or self.stopped:
            return

        if self.on_exit is not None:
            try:
                self.on_exit()
            except Exception as exc:
                self._say(f"on_exit callback failed: {exc!r}")

        while not self.stopped:
            if self.restarts >= self.max_restarts:
                self._say(f"server exited (code {code}); max restarts ({self.restarts}) reached")
                self.events.append(("give_up", self._elapsed()))
                self.stopped = True
                return
            self.restarts += 1
            self._say(
                f"server exited (code {code}) at {self._elapsed():.0f}s; restart {self.restarts}/{self.max_restarts}"
            )
            self.events.append(("exited", self._elapsed()))
            self._log_tail()
            self.killpg(self.proc)
            self.sleep(self.settle_s)

            t0 = self.monotonic()
            self.proc = self.launch()
            if self.on_new_proc is not None:
                self.on_new_proc(self.proc)
            if self._wait_ready(t0):
                self._say(
                    f"server recovered in {self.monotonic() - t0:.0f}s (pid {getattr(self.proc, 'pid', '?')})"
                )
                self.events.append(("back", self._elapsed()))
                return
            code = self.proc.poll()
            if code is None:
                self._say(f"restarted server timed out after {self.ready_timeout_s:.0f}s; killing")
                self.killpg(self.proc)
                code = "timeout"

    def _wait_ready(self, t0: float) -> bool:
        last_report = t0
        while not self.stopped and self.monotonic() - t0 < self.ready_timeout_s:
            if self.proc.poll() is not None:
                self._say(f"restarted server exited during startup (code {self.proc.poll()})")
                self._log_tail()
                return False
            try:
                with self.opener(self.health_url) as resp:
                    if getattr(resp, "status", 200) == 200:
                        return True
            except Exception:
                pass
            if self.monotonic() - last_report >= self.report_every_s:
                last_report = self.monotonic()
                self._say(f"waiting for restarted server ({self.monotonic() - t0:.0f}s)")
            self.sleep(10.0)
        return False

    def _log_tail(self, chars: int = 3000) -> None:
        if not self.log_path:
            return
        try:
            with open(self.log_path, "rb") as stream:
                stream.seek(0, 2)
                stream.seek(max(0, stream.tell() - chars))
                tail = stream.read().decode(errors="replace")
            self._say("server log tail:\n" + tail)
        except OSError as exc:
            self._say(f"unable to read server log ({exc!r})")

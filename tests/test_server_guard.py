"""Tests for ServerGuard automatic restart, retry escalation, and max-restart cap."""

from __future__ import annotations

import contextlib
import unittest

from arc3_agent.runtime.server_guard import ServerGuard


class _FakeProc:
    def __init__(self, pid: int, exit_code: int | None = None) -> None:
        self.pid = pid
        self._code = exit_code
        self.killed = False

    def poll(self) -> int | None:
        return self._code

    def kill(self) -> None:
        self.killed = True
        self._code = -9


class _FakeHealthResp:
    status = 200

    def __enter__(self) -> _FakeHealthResp:
        return self

    def __exit__(self, *_: object) -> None:
        pass


class TestServerGuard(unittest.TestCase):
    def test_restarts_crashed_server_and_invokes_callbacks(self) -> None:
        clock = [0.0]
        launched: list[_FakeProc] = []
        on_exit_calls = [0]
        latest_proc: list[_FakeProc] = []

        def launch() -> _FakeProc:
            p = _FakeProc(pid=1000 + len(launched), exit_code=None)
            launched.append(p)
            return p

        guard = ServerGuard(
            launch=launch,
            health_url="http://127.0.0.1:8000/health",
            max_restarts=3,
            on_exit=lambda: on_exit_calls.__setitem__(0, on_exit_calls[0] + 1),
            on_new_proc=latest_proc.append,
            sleep=lambda dt: clock.__setitem__(0, clock[0] + dt),
            monotonic=lambda: clock[0],
            opener=lambda _url: _FakeHealthResp(),
            printer=lambda *a, **k: None,
            killpg=lambda _p: None,
        )
        dead = _FakeProc(pid=500, exit_code=137)
        guard.proc = dead
        guard.started_at = 0.0

        guard.check_once()
        self.assertEqual(guard.restarts, 1)
        self.assertEqual(on_exit_calls[0], 1)
        self.assertEqual(len(latest_proc), 1)
        self.assertEqual([ev[0] for ev in guard.events], ["exited", "back"])

    def test_stops_watching_after_max_restarts_exhausted(self) -> None:
        clock = [0.0]
        guard = ServerGuard(
            launch=lambda: _FakeProc(pid=2000, exit_code=1),
            health_url="http://127.0.0.1:8000/health",
            max_restarts=2,
            sleep=lambda dt: clock.__setitem__(0, clock[0] + dt),
            monotonic=lambda: clock[0],
            opener=lambda _url: contextlib.nullcontext(),
            printer=lambda *a, **k: None,
            killpg=lambda _p: None,
        )
        guard.proc = _FakeProc(pid=1, exit_code=1)
        guard.started_at = 0.0
        guard.check_once()
        self.assertEqual(guard.restarts, 2)
        self.assertTrue(guard.stopped)
        self.assertEqual(guard.events[-1][0], "give_up")


if __name__ == "__main__":
    unittest.main()

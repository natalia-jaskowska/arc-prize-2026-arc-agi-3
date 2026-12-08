"""Tests for prefix-preserving rolling summaries and Qwen3 closed-think compat repair."""

from __future__ import annotations

import sys
import types
import unittest

from arc3_agent.harness.rolling_summary import CLOSED_THINK, install_rolling_summary, summary_failed
from arc3_agent.harness.summary_compat import restore_closed_summary


class _FakeResult:
    def __init__(self, message: dict, finish_reason: str = "stop") -> None:
        self.message = message
        self.finish_reason = finish_reason


class TestRollingSummary(unittest.TestCase):
    def test_restore_closed_summary_moves_misclassified_reasoning_to_content(self) -> None:
        res = _FakeResult(
            {"role": "assistant", "content": "", "reasoning_content": "- Rules: blue walls block movement."}
        )
        repaired = restore_closed_summary(res, prefill=CLOSED_THINK, log=lambda *a, **k: None)
        self.assertTrue(repaired)
        self.assertEqual(res.message["content"], "- Rules: blue walls block movement.")
        self.assertIsNone(res.message["reasoning_content"])

    def test_restore_closed_summary_ignores_tool_calls_or_tags(self) -> None:
        res_tags = _FakeResult(
            {"role": "assistant", "content": "", "reasoning_content": "text <think> nested"}
        )
        self.assertFalse(restore_closed_summary(res_tags, prefill=CLOSED_THINK, log=lambda *a, **k: None))

        res_tool = _FakeResult(
            {"role": "assistant", "content": "", "reasoning_content": "summary", "tool_calls": [{"id": "1"}]}
        )
        self.assertFalse(restore_closed_summary(res_tool, prefill=CLOSED_THINK, log=lambda *a, **k: None))

    def test_summary_prefill_preserves_template_and_handles_transient_errors(self) -> None:
        mod = types.ModuleType("_fake_duck_tool_agent")
        captured: list[dict] = []

        def build_chat_payload(messages, **kw):
            return {"messages": messages, **kw}

        def _strip_control_keys(messages):
            return list(messages)

        class FakeToolAgent:
            def __init__(self) -> None:
                self.raise_mode = None

            def _chat_completion(self, messages, *args, **kw):
                payload = mod.build_chat_payload(mod._strip_control_keys(messages), **kw)
                captured.append(payload)
                if self.raise_mode == "timeout":
                    raise TimeoutError("transient read timeout")
                if self.raise_mode == "bad_request":
                    raise ValueError("continue_final_message unsupported")
                return _FakeResult(
                    {"role": "assistant", "content": "", "reasoning_content": "- Durable game rules."}
                )

        FakeToolAgent.__module__ = mod.__name__
        mod.build_chat_payload = build_chat_payload
        mod._strip_control_keys = _strip_control_keys
        mod.SUMMARY_REQUEST_PROMPT = "old"
        sys.modules[mod.__name__] = mod

        try:
            pf = install_rolling_summary(FakeToolAgent, content=CLOSED_THINK, log=lambda *a, **k: None)
            agent = FakeToolAgent()

            # Summary call keeps enable_thinking=None (prefix cache hit!) and prefills CLOSED_THINK
            res = agent._chat_completion([{"role": "user", "content": "summarize"}], enable_thinking=False)
            self.assertEqual(res.message["content"], "- Durable game rules.")
            self.assertEqual(pf.used_closed, 1)
            self.assertEqual(pf.parser_repairs, 1)
            self.assertTrue(captured[-1]["continue_final_message"])
            self.assertFalse(captured[-1]["add_generation_prompt"])
            self.assertEqual(captured[-1]["messages"][-1]["content"], CLOSED_THINK)

            # Transient timeout must NOT disable the prefill wrapper
            agent.raise_mode = "timeout"
            with self.assertRaises(TimeoutError):
                agent._chat_completion([{"role": "user", "content": "summarize"}], enable_thinking=False)
            self.assertEqual(pf.transient, 1)
            self.assertIsNone(pf.disabled)

            # Permanent schema rejection disables wrapper cleanly and falls back once
            agent.raise_mode = "bad_request"
            with self.assertRaises(ValueError):
                agent._chat_completion([{"role": "user", "content": "summarize"}], enable_thinking=False)
            self.assertEqual(pf.fallbacks, 1)
            self.assertIsNotNone(pf.disabled)
        finally:
            sys.modules.pop(mod.__name__, None)

    def test_summary_failed_conditions(self) -> None:
        self.assertTrue(summary_failed({"content": ""}, "stop"))
        self.assertTrue(summary_failed({"content": "cut off"}, "length"))
        self.assertTrue(summary_failed({"content": "too short", "tool_calls": [{}]}, "stop"))
        self.assertFalse(summary_failed({"content": "Complete durable summary."}, "stop"))


if __name__ == "__main__":
    unittest.main()

"""Prefix-cache-preserving rolling context summarization for long ARC-AGI-3 episodes.

Problem solved:
- Calling `_chat_completion(..., enable_thinking=False)` for periodic summaries changes the
  Qwen chat template system header, invalidating the entire 70k-92k KV prefix cache and
  forcing a full conversation re-prefill (causing cache hit rate to drop from ~75% to ~45%).
- Instead, we leave the chat template untouched (preserving 100% prefix cache reuse) and
  prefill an already-closed thinking block (`<think>\\n\\n</think>\\n\\n`) via
  `continue_final_message=True, add_generation_prompt=False`.
- Transient network/timeout errors during engine restarts are passed through without
  disabling the wrapper, while unsupported-parameter rejections fall back safely.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
from typing import Any
from collections.abc import Callable

from .summary_compat import CLOSED_THINK, restore_closed_summary

MARKER = "#ARC3_SUMMARY_PREFILL"
MIN_USABLE_CHARS = 1_000
TRANSIENT_ERROR_NAMES = frozenset(
    {"ConnectionError", "Timeout", "TimeoutError", "ChunkedEncodingError"}
)

SUMMARY_REQUEST_PROMPT = (
    "Write a summary of what you have learned, for your future self. Focus on durable, general knowledge:\n"
    "- Rules: what the objects and colors mean, what each action does, how things move and interact, what ends a level or causes a reset.\n"
    "- Goal: what clearing a level requires, as far as you know, marked as confirmed (a test showed it) or assumed (not yet tested on its own).\n"
    "- Ruled out: ideas you tested that turned out false, and which test showed it.\n"
    "- Open questions: the main unresolved hypotheses, and the next test that would decide each one.\n"
    "Write down everything a later turn will need to keep playing well; leaving out something needed is worse than writing more.\n"
    "Keep specific coordinates, cell positions, pixel counts, step-by-step action histories and other details of the current board to a minimum - "
    "include them only where a rule or an open question cannot be stated without them; most of them can be read again from the frames in Python. "
    "Use bullet points.\n"
    "Do not act and do not call any tool - write the summary only. Write it to stand on its own: everything above this point will eventually be dropped and replaced by this summary."
)


def _is_transient(exc: BaseException) -> bool:
    return any(cls.__name__ in TRANSIENT_ERROR_NAMES for cls in type(exc).__mro__)


def summary_failed(message: dict[str, Any] | Any, finish_reason: str = "") -> bool:
    """Return True if a summary reply is empty, truncated at length, or too short with tool calls."""
    text = (message.get("content") or "").strip() if isinstance(message, dict) else ""
    if not text or str(finish_reason or "").strip() == "length":
        return True
    return bool(message.get("tool_calls")) and len(text) < MIN_USABLE_CHARS


class _ThreadLocalState(threading.local):
    active: bool = False
    content: str | None = None
    reasoning: str = ""


class SummaryPrefill:
    """State holder and policy for prefix-preserving rolling summary requests."""

    def __init__(
        self,
        *,
        content: str = CLOSED_THINK,
        think_after_tokens: int | None = None,
        open_prefill: bool = True,
        log: Callable[..., None] = print,
    ) -> None:
        self.content = content
        self.think_after_tokens = think_after_tokens
        self.open_prefill = open_prefill
        self.log = log
        self.local = _ThreadLocalState()

        self.used: int = 0
        self.used_closed: int = 0
        self.used_open: int = 0
        self.parser_repairs: int = 0
        self.unusable: int = 0
        self.fallbacks: int = 0
        self.rescued: int = 0
        self.rescue_failed: int = 0
        self.cut_rejected: int = 0
        self.transient: int = 0
        self.disabled: str | None = None
        self._lock = threading.Lock()

    def choose_prefill(self, agent: Any) -> str:
        if getattr(agent, "_arc3_summary_force_closed", False):
            return CLOSED_THINK
        if self.think_after_tokens is None:
            return self.content
        spent = getattr(agent, "_session_generated_tokens", 0) or 0
        return "" if spent >= self.think_after_tokens else CLOSED_THINK

    def prefill_message(self) -> dict[str, str]:
        key = os.environ.get("ARC3_REASONING_HISTORY_KEY", "reasoning_content") or "reasoning_content"
        content = self.local.content if self.local.content is not None else self.content
        return {"role": "assistant", "content": content, key: self.local.reasoning or ""}

    def disable(self, reason: str) -> None:
        with self._lock:
            if self.disabled:
                return
            self.disabled = reason
        self.log(f"{MARKER} disabled: {reason}", flush=True)


def install_rolling_summary(
    agent_cls: Any,
    prompts_module: Any | None = None,
    *,
    content: str = CLOSED_THINK,
    think_after_tokens: int | None = None,
    open_prefill: bool = True,
    summary_prompt: str = SUMMARY_REQUEST_PROMPT,
    log: Callable[..., None] = print,
) -> SummaryPrefill:
    """Wrap `ToolAgent._chat_completion` and prompt templates for prefix-preserving summaries."""
    orig = getattr(agent_cls, "_chat_completion", None)
    if not callable(orig):
        raise RuntimeError("Expected `ToolAgent._chat_completion`")
    existing = getattr(orig, "_arc3_summary_prefill", None)
    if existing is not None:
        return existing

    mod = sys.modules[agent_cls.__module__]
    build = getattr(mod, "build_chat_payload", None)
    strip = getattr(mod, "_strip_control_keys", None)
    if not callable(build) or not callable(strip):
        raise RuntimeError("Expected `build_chat_payload` and `_strip_control_keys` on tool_agent module")

    pf = SummaryPrefill(
        content=content,
        think_after_tokens=think_after_tokens,
        open_prefill=open_prefill,
        log=log,
    )

    @functools.wraps(build)
    def wrapped_build_chat_payload(*args: Any, **kwargs: Any) -> dict[str, Any]:
        payload = build(*args, **kwargs)
        if pf.local.active:
            payload["continue_final_message"] = True
            payload["add_generation_prompt"] = False
        return payload

    @functools.wraps(strip)
    def wrapped_strip_control_keys(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out = strip(messages)
        if pf.local.active:
            out = [*out, pf.prefill_message()]
        return out

    mod.build_chat_payload = wrapped_build_chat_payload
    mod._strip_control_keys = wrapped_strip_control_keys
    if hasattr(mod, "SUMMARY_REQUEST_PROMPT"):
        mod.SUMMARY_REQUEST_PROMPT = summary_prompt
    if prompts_module is not None and hasattr(prompts_module, "SUMMARY_REQUEST_PROMPT"):
        prompts_module.SUMMARY_REQUEST_PROMPT = summary_prompt

    @functools.wraps(orig)
    def wrapped_chat_completion(self: Any, messages: list[dict[str, Any]], *args: Any, **kw: Any) -> Any:
        if kw.get("enable_thinking") is not False or pf.disabled:
            return orig(self, messages, *args, **kw)

        fast_kw = dict(kw, enable_thinking=None)
        pf.local.content = pf.choose_prefill(self)
        pf.local.active = bool(pf.local.content) or pf.open_prefill
        try:
            result = orig(self, messages, *args, **fast_kw)
        except Exception as exc:
            pf.local.active = False
            if _is_transient(exc):
                pf.transient += 1
                raise
            pf.fallbacks += 1
            pf.disable(f"server rejected prefilled summary: {type(exc).__name__}: {str(exc)[:200]}")
            return orig(self, messages, *args, **kw)
        finally:
            pf.local.active = False
            chosen, pf.local.content = pf.local.content, None

        if restore_closed_summary(result, prefill=chosen or "", log=pf.log):
            pf.parser_repairs += 1

        message = getattr(result, "message", None) or {}
        if not chosen and isinstance(message, dict) and summary_failed(message, getattr(result, "finish_reason", "")):
            key = os.environ.get("ARC3_REASONING_HISTORY_KEY", "reasoning_content") or "reasoning_content"
            reasoning = (message.get(key) or "").strip()
            if reasoning:
                pf.local.content, pf.local.reasoning, pf.local.active = "", reasoning, True
                try:
                    retry = orig(self, messages, *args, **fast_kw)
                except Exception as exc:
                    if _is_transient(exc):
                        pf.transient += 1
                    retry = None
                finally:
                    pf.local.active, pf.local.content, pf.local.reasoning = False, None, ""
                retry_msg = getattr(retry, "message", None) or {}
                if retry is not None and isinstance(retry_msg, dict) and not summary_failed(
                    retry_msg, getattr(retry, "finish_reason", "")
                ):
                    pf.rescued += 1
                    result, message = retry, retry_msg
                else:
                    pf.rescue_failed += 1

        if not pf.open_prefill and isinstance(message, dict) and str(getattr(result, "finish_reason", "")).strip() == "length":
            message["content"] = ""
            pf.cut_rejected += 1

        text = message.get("content") if isinstance(message, dict) else None
        if isinstance(text, str) and "<think>" in text:
            pf.disable("reply still contained an unclosed <think> block")
        elif isinstance(text, str) and text.strip():
            pf.used += 1
            if chosen:
                pf.used_closed += 1
            else:
                pf.used_open += 1
        else:
            pf.unusable += 1
        return result

    wrapped_chat_completion._arc3_summary_prefill = pf  # type: ignore[attr-defined]
    agent_cls._chat_completion = wrapped_chat_completion
    return pf

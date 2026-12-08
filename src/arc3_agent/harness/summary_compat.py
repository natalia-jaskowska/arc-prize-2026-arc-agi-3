"""Repair vLLM's Qwen3 reasoning-parser output for an already-closed summary prefill.

The pinned Qwen3 reasoning parser begins in REASONING mode unless `enable_thinking=False`
is passed. Our rolling-summary wrapper deliberately leaves `enable_thinking` unchanged so the
system prompt prefix stays bit-identical and hits the KV prefix cache, closing the thinking
block via assistant prefill (`<think>\\n\\n</think>\\n\\n`). When the parser routes the
completed summary into `reasoning_content` instead of `content`, this helper restores it
without regenerating a single token.
"""

from __future__ import annotations

from typing import Any
from collections.abc import Callable

CLOSED_THINK: str = "<think>\n\n</think>\n\n"
REASONING_KEYS: tuple[str, ...] = ("reasoning", "reasoning_content")
_FORBIDDEN_MARKERS: tuple[str, ...] = ("<think>", "</think>", "<tool_call>", "<function=")


def restore_closed_summary(
    result: Any,
    *,
    prefill: str,
    log: Callable[..., None] = print,
) -> bool:
    """Move a completed misclassified summary from reasoning into `content` without re-running."""
    if prefill != CLOSED_THINK or getattr(result, "finish_reason", "") != "stop":
        return False
    message = getattr(result, "message", None)
    if not isinstance(message, dict) or message.get("tool_calls"):
        return False
    content = message.get("content")
    if content is not None and (not isinstance(content, str) or content.strip()):
        return False
    values = [message.get(key) for key in REASONING_KEYS if message.get(key)]
    if not values or any(not isinstance(val, str) for val in values):
        return False
    text = values[0].strip()
    if not text or any(val.strip() != text for val in values):
        return False
    if any(marker in text for marker in _FORBIDDEN_MARKERS):
        return False

    message["content"] = text
    for key in REASONING_KEYS:
        if key in message:
            message[key] = None
    log(
        f"#ARC3_SUMMARY_COMPAT restored {len(text)} chars from reasoning to summary content",
        flush=True,
    )
    return True

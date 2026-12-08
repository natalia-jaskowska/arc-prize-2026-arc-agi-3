"""Explicit RESET action guidance installed onto Duck harness prompts."""

from __future__ import annotations

import os
from typing import Any

RESET_INFO_ADDENDUM: str = (
    "- `RESET` restarts the current level, including its action/time bar; completed levels are kept. "
    "Spent actions still count and RESET costs one more, so reset only when starting over takes fewer "
    "actions than continuing. Never burn the remaining actions to force a restart; use RESET. "
    "RESET must be the first game action in a Python snippet (inspection may precede it).\n"
)


def install_reset_policy(tool_agent: Any, prompts_module: Any) -> None:
    """Expose RESET and update `RESET_INFO_ADDENDUM` with clear action-economy wording."""
    if not hasattr(tool_agent, "RESET_INFO_ADDENDUM") or not hasattr(prompts_module, "RESET_INFO_ADDENDUM"):
        raise RuntimeError("Expected `RESET_INFO_ADDENDUM` on Duck prompts and tool_agent modules")
    os.environ["EXPOSE_RESET"] = "on"
    prompts_module.RESET_INFO_ADDENDUM = RESET_INFO_ADDENDUM
    tool_agent.RESET_INFO_ADDENDUM = RESET_INFO_ADDENDUM

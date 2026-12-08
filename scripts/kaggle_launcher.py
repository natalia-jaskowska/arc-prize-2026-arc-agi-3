#!/usr/bin/env python3
"""Refactored Kaggle orchestration script installing all ARC-AGI-3 extensions cleanly.

Replaces the embedded base64/zlib notebook cells with direct Python imports:
1. Configures REAP360 load-time pruning + GDN output-state cache environment variables.
2. Starts the vLLM server guarded by `ServerGuard` (up to 3 automatic restarts).
3. Installs our Duck / Milestone 2 harness hooks:
   - D' game priority scheduler (`install_dprime`)
   - Adaptive KV + prefix-hit-rate stream admission (`install_adaptive_admission`)
   - Prefix-cache-preserving rolling summaries (`install_rolling_summary`)
   - Explicit RESET action guidance (`install_reset_policy`)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from arc3_agent.config import ARC3Config, EngineConfig
from arc3_agent.engine.expert_prune import read_prune_table
from arc3_agent.engine.gdn_state_cache import GDN_CACHE_ENV_VAR
from arc3_agent.harness.reset_policy import install_reset_policy
from arc3_agent.harness.rolling_summary import CLOSED_THINK, install_rolling_summary
from arc3_agent.scheduler.admission import install_adaptive_admission
from arc3_agent.scheduler.dprime import install_dprime


def install_all_harness_hooks(
    tool_agent: object,
    prompts_module: object,
    solver_module: object,
    *,
    config: ARC3Config,
    metrics_url: str,
) -> dict[str, object]:
    """Attach D', adaptive admission, prefix-preserving rolling summaries, and RESET policy."""
    os.environ["ARC3_SUMMARY_INTERVAL_TOKENS"] = "30000"
    os.environ["ARC3_DRAIN_STOP_AT_SUMMARIES"] = "1"
    os.environ[GDN_CACHE_ENV_VAR] = str(config.engine.gdn_output_state_cache_mode)

    dprime_stats = install_dprime(tool_agent, solver_module, params=config.priority)
    summary_prefill = install_rolling_summary(
        tool_agent.ToolAgent,  # type: ignore[attr-defined]
        prompts_module=prompts_module,
        content=CLOSED_THINK,
    )
    install_reset_policy(tool_agent, prompts_module)
    get_admission = install_adaptive_admission(tool_agent, metrics_url, config=config.admission)
    return {
        "dprime_stats": dprime_stats,
        "summary_prefill": summary_prefill,
        "get_admission": get_admission,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ARC-AGI-3 configuration & REAP360 table.")
    parser.add_argument("--scheduler-config", default="configs/dprime_scheduler.json")
    parser.add_argument("--prune-table", default="configs/expert_prune_table.json")
    args = parser.parse_args(argv)

    cfg = ARC3Config.from_json(args.scheduler_config) if Path(args.scheduler_config).is_file() else ARC3Config()
    keep, digest = read_prune_table(args.prune_table)
    engine = EngineConfig()
    print(
        f"Verified REAP360 table ({len(keep)} layers x {len(keep[0])} experts, sha256={digest[:12]}...) "
        f"| D' token_scale={cfg.priority.token_scale:g}, fade={cfg.priority.fade}, "
        f"slots=[{cfg.admission.min_slots}..{cfg.admission.max_slots}], endpoint={engine.base_url}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

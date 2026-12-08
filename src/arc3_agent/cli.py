"""Command-line interface for inspecting D' priorities, pruning tables, KV formats, and serving."""

from __future__ import annotations

import argparse
import json
import sys

from .config import ARC3Config, EngineConfig
from .engine.expert_prune import read_prune_table
from .engine.launcher import build_rtx6000_serve_command
from .engine.qsa_lowbit import CacheFormat
from .scheduler.dprime import GameState, rank_games


def _cmd_simulate(args: argparse.Namespace) -> int:
    cfg = ARC3Config.from_json(args.config) if args.config else ARC3Config()
    sample_games = [
        GameState("unstarted_10lvl", level=1, actions=0, tokens=0, mean_tokens_per_clear=0, total_levels=10),
        GameState("fast_deep_lvl4", level=4, actions=25, tokens=40_000, mean_tokens_per_clear=25_000, total_levels=8),
        GameState("slow_lvl2", level=2, actions=180, tokens=240_000, mean_tokens_per_clear=120_000, total_levels=8),
        GameState("stuck_lvl1_heavy", level=1, actions=300, tokens=500_000, mean_tokens_per_clear=0, total_levels=10),
        GameState("near_win_lvl7", level=7, actions=40, tokens=60_000, mean_tokens_per_clear=35_000, total_levels=8),
    ]
    ranked = rank_games(
        sample_games,
        remaining_run_fraction=args.remaining_fraction,
        params=cfg.priority,
    )
    rows = [
        {
            "rank": idx + 1,
            "game_id": game.game_id,
            "priority": prio,
            "level": f"{game.level}/{game.total_levels}",
            "actions": game.actions,
            "tokens": int(game.tokens),
            "pace_tok_per_lvl": int(game.mean_tokens_per_clear),
        }
        for idx, (game, prio) in enumerate(ranked)
    ]
    print(json.dumps({"remaining_run_fraction": args.remaining_fraction, "ranking": rows}, indent=2))
    return 0


def _cmd_verify_prune(args: argparse.Namespace) -> int:
    keep, digest = read_prune_table(args.table)
    summary = {
        "valid": True,
        "layers": len(keep),
        "kept_experts_per_layer": len(keep[0]),
        "original_experts_per_layer": 512,
        "pruned_fraction": round(1.0 - len(keep[0]) / 512.0, 4),
        "table_sha256": digest,
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_kv_format(args: argparse.Namespace) -> int:
    fmt = CacheFormat(mode=args.mode)
    print(json.dumps(fmt.receipt(), indent=2))
    return 0


def _cmd_serve_cmd(args: argparse.Namespace) -> int:
    cmd = build_rtx6000_serve_command(args.model_path, EngineConfig())
    print(" \\\n  ".join(cmd))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arc3-agent",
        description="ARC Prize 2026 (ARC-AGI-3) — 32nd Private / 19th Public LB agent toolkit.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sim = sub.add_parser("simulate", help="Simulate D' priority rankings across representative game states.")
    p_sim.add_argument("--config", default=None, help="Optional dprime_scheduler.json path.")
    p_sim.add_argument(
        "--remaining-fraction",
        type=float,
        default=0.8,
        help="Remaining fraction of the 9-hour run (1.0=start, 0.0=end).",
    )

    p_prune = sub.add_parser("verify-prune", help="Verify a REAP360 expert pruning table JSON.")
    p_prune.add_argument("--table", default="configs/expert_prune_table.json")

    p_kv = sub.add_parser("kv-format", help="Print byte-layout & memory savings receipt for packed QSA KV cache.")
    p_kv.add_argument("--mode", choices=["k4v4", "k8v4", "k6v6"], default="k4v4")

    p_srv = sub.add_parser("serve-cmd", help="Print the RTX PRO 6000 Blackwell vLLM serve command.")
    p_srv.add_argument("--model-path", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "simulate":
        return _cmd_simulate(args)
    if args.command == "verify-prune":
        return _cmd_verify_prune(args)
    if args.command == "kv-format":
        return _cmd_kv_format(args)
    if args.command == "serve-cmd":
        return _cmd_serve_cmd(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

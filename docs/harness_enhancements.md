# Harness Enhancements & Fault-Tolerant Runtime

Our agent builds on **Tufa Labs' Duck harness** and **Daniel Franzen's Milestone 2 patch**, introducing five targeted reliability and efficiency upgrades:

1. **Prefix-Cache-Preserving Rolling Summaries (`arc3_agent.harness.rolling_summary`)**
   - Enabled periodic summaries every **~30k tokens** using a structured durable-knowledge prompt (confirmed vs. assumed rules, goals, ruled-out hypotheses, and open questions).
   - Context trims (`92k → 60k` tokens) stop cleanly at the newest summary so discoveries from earlier levels persist across hours of play.
   - Instead of toggling `enable_thinking=False` (which alters the Qwen chat template header and flushes the entire 60k–92k KV prefix cache), we preserve the exact prompt prefix and inject a closed thinking prefill (`<think>\n\n</think>\n\n`) with `continue_final_message=True`.
   - `restore_closed_summary` (`summary_compat.py`) repairs Qwen3 reasoning-parser outputs if the server routes the closed-prefill summary text into `reasoning_content`.

2. **Verbatim Reasoning History**
   - Earlier assistant thinking blocks are kept verbatim (no blank-line stripping), preserving exact token-ID prefixes across multi-turn play so prefix cache hit rate stays at **~89%**.

3. **Explicit `RESET` Policy (`arc3_agent.harness.reset_policy`)**
   - Exposes `RESET` to the agent with clear guidance that spent actions still count and `RESET` costs one action, encouraging strategic resets instead of burning remaining steps.

4. **Persistent Sandbox Helpers & 16 GiB Memory Cap**
   - Preserves user-defined Python helper functions across 30-second execution timeouts.
   - Caps Python sandbox RSS at **16 GiB** (with higher OOM score than vLLM) so runaway game analysis code never crashes the inference engine.

5. **Watchdog Recovery & Layered Wall-Clock Safety (`arc3_agent.runtime`)**
   - **Startup keep-alive**: One game sends an early `RESET` while weights load so the competition gateway observes live activity; client requests retry for up to 2 hours.
   - **`ServerGuard`**: Checks the vLLM process every **20s**, kills orphaned GPU child processes via `os.killpg`, restarts up to **3 times** (up to 60 min each), and bumps per-game consecutive failure tolerance from `10` to `200`.
   - **Three-tier shutdown**: Games stop **5 min** before the 9h limit, the engine stops **60 s** before it, and `supervise_process_tree` kills the entire session tree **15 s** before the limit.

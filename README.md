# ARC Prize 2026 — ARC-AGI-3 (32nd Place Silver Medal / 19th Public LB)

[![Rank](https://img.shields.io/badge/Kaggle_Private_LB-32nd_%2F_4%2C923_(Silver)-C0C0C0?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
[![Private Score](https://img.shields.io/badge/Private_LB-41.65-brightgreen)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/leaderboard)
[![Public Score](https://img.shields.io/badge/Public_LB-43.73_(19th)-blue)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup)
[![License: MIT](https://img.shields.io/badge/License-MIT-black.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)

Open-source, modular Python implementation of our **32nd Place Silver Medal / 19th Public LB** solution (**41.65 Private LB / 43.73 Public LB**, out of **4,923 teams**) in **[ARC Prize 2026 — ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)** by Team **大阪公立大学 & Maciej & Natalia**.

> **Zero training. 1,480 generated tokens/sec on a single RTX PRO 6000 Blackwell.**
> We combine load-time **REAP360** expert pruning (360/512 experts), **MTP-3 speculative decoding**, **INT4 (`K4V4`) affine KV quantization (~3.77M KV tokens)**, **GDN linear-attention output-state prefix caching**, an **adaptive KV + prefix-hit-rate stream admission controller (39–48 concurrent games)**, the simulation-tuned **D′ priority scheduler**, **prefix-cache-preserving rolling summaries**, and a fault-tolerant **ServerGuard** watchdog.

---

## Competition Results & Kaggle Artifacts

| Metric / Artifact | Details |
| :--- | :--- |
| **Private Leaderboard** | **32nd / 4,923 teams** — **41.65** (Silver Medal, Top 0.65%) |
| **Public Leaderboard** | **19th** — **43.73** |
| **Solution Writeup** | [19th Public LB Place Writeup (Kaggle)](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup) |
| **Primary Submission Notebook** | [`shiiin9/arc-agi-3-19th-43-73`](https://www.kaggle.com/code/shiiin9/arc-agi-3-19th-43-73) (41.65 Private / 43.73 Public) |
| **Second Submission Notebook** | [`shiiin9/ak-ap2aa3-rt-vllm-w4-reap360-s56-models`](https://www.kaggle.com/code/shiiin9/ak-ap2aa3-rt-vllm-w4-reap360-s56-models) (36.29 Public) |
| **Public Kaggle Models** | [`shiiin9/vllm-main-e975732-arc3`](https://www.kaggle.com/models/shiiin9/vllm-main-e975732-arc3) · [`shiiin9/taaf-kaggle-source-bundle-copy`](https://www.kaggle.com/models/shiiin9/taaf-kaggle-source-bundle-copy) · [`shiiin9/ak-ap2aa3-throughput`](https://www.kaggle.com/models/shiiin9/ak-ap2aa3-throughput) |

---

## System Architecture

<p align="center">
  <img src="docs/architecture.svg" alt="ARC Prize 2026 ARC-AGI-3 System Architecture" width="100%" />
</p>

---

## Key Engineering Highlights

### 1. High-Throughput Single-GPU Engine (1,480 tok/s on RTX PRO 6000)
| Component | Configuration & Measured Impact |
| :--- | :--- |
| **Model & Precision** | `Qwen3.8-Flash-Next` mixed **NVFP4** (4-bit routed experts) / **FP8** (attention) / **BF16** (53.75 GiB) |
| **REAP360 Pruning** | Load-time pruning from **512 → 360 experts/layer** across 48 layers via pinned SHA-256 table (`configs/expert_prune_table.json`), leaving MTP draft weights untouched |
| **Speculative Decoding** | **MTP-3** (3 draft tokens/step, ~1.6 accepted/step) |
| **INT4 KV Cache (`K4V4`)** | Per-group-64 affine INT4 main KV cache (**43.75% smaller than FP8**); **33.19 GiB → ~3.77M KV tokens** |
| **GDN Output-State Cache** | Hashes & retains linear-attention decode boundary states every **1,664 tokens** (`VLLM_ARC3_GDN_OUTPUT_STATE_CACHE=2`), preventing full reply re-prefill next turn |
| **Rehearsal Performance** | **~1,480 tok/s**, median **42 concurrent games**, **89% prefix cache hit rate**, **0 preemptions** |

### 2. D′ Game Priority Scheduler & Adaptive Admission
- **D′ Formula (`arc3_agent.scheduler.dprime`)**: Balances level depth, action efficiency `(450/(450+a))^2.5`, clearing pace, pace-scaled patience (90% tokens / 10% actions), a saturating first-level exploration bonus, and a fading `levels_left` bonus over the final 60% of the run.
- **Adaptive Concurrency (`arc3_agent.scheduler.admission`)**: Dynamically resizes active streams between **39 and 48** using both `vllm:kv_cache_usage_perc` (`<0.80` step up, `>0.86` step down) **and** a 180-second sliding-window prefix cache hit rate (`<0.83` step down, `>=0.87` allow step up) — preventing the cache-thrashing cliff where 50 active games caused hit rate to collapse from 89% to 17%.

### 3. Harness Improvements Over Duck / Milestone 2
| Area | Baseline (Franzen Milestone 2) | Our Enhancements |
| :--- | :--- | :--- |
| **Rolling Summaries** | Switched off | Enabled every **~30k tokens** with a custom durable-knowledge prompt; trims stop cleanly at summaries |
| **Prefix Cache on Summaries** | `enable_thinking=False` invalidates prefix cache | Preserves exact system template + closed `<think>\n\n</think>\n\n` assistant prefill + Qwen3 parser repair |
| **Context Window** | 128k window, ~58k trim drop | **92k window**, ~32k trim drop (fits 42+ active games in 3.77M KV tokens) |
| **RESET Action** | Hidden | Exposed with explicit action-economy guidance |
| **Reasoning History** | Blank lines stripped | Exact verbatim reasoning history preserved for **89% KV prefix cache hits** |
| **Sandbox Resilience** | Helpers lost on 30s timeout; uncapped RAM | Helpers preserved across timeouts; **16 GiB** sandbox memory cap |
| **Engine Crash Recovery** | 10 failed requests forfeit game | `ServerGuard` auto-restarts vLLM up to 3x & extends game retry cap to **200** |

---

## Repository Structure

```text
.
├── configs/
│   ├── competition_rtx6000.json    # Single-GPU RTX PRO 6000 serving & safety configuration
│   ├── dprime_scheduler.json       # Tuned D' priority & adaptive admission parameters
│   └── expert_prune_table.json     # Exact pinned 48-layer REAP360 (360/512) expert keep table
├── docs/
│   ├── architecture.svg            # System architecture diagram
│   ├── inference_engine.md         # REAP360, K4V4 Triton KV cache, MTP-3, GDN output-state caching
│   ├── dprime_scheduler.md         # D' / D'' mathematical formulation & adaptive concurrency control
│   └── harness_enhancements.md     # Prefix-preserving rolling summaries, RESET, crash recovery
├── prompts/
│   ├── rolling_summary.md          # Custom durable-knowledge rolling summary prompt
│   └── reset_addendum.md           # Explicit RESET action-economy prompt addendum
├── scripts/
│   ├── kaggle_launcher.py          # Clean Python installer wiring all hooks onto Duck / Milestone 2
│   └── simulate_scheduler.py       # Inspect D' rankings across early / mid / late run phases
├── src/arc3_agent/
│   ├── config.py                   # Typed EngineConfig, DPrimeParams, AdmissionConfig, GuardConfig
│   ├── cli.py                      # Unified CLI (`arc3-agent`)
│   ├── scheduler/
│   │   ├── dprime.py               # Exact D' priority formula, FormPace, D'' early-stop, Duck installer
│   │   └── admission.py            # Prometheus KV + sliding-window prefix-hit-rate stream controller
│   ├── harness/
│   │   ├── rolling_summary.py      # Prefix-cache-preserving summary prefill & rescue retry
│   │   ├── summary_compat.py       # Qwen3 reasoning-parser repair for closed-prefill summaries
│   │   └── reset_policy.py         # RESET action exposure & prompt installer
│   ├── runtime/
│   │   ├── server_guard.py         # Background vLLM watchdog with process-group cleanup & auto-restart
│   │   └── lifecycle.py            # Hard-deadline process-tree supervisor (SIGTERM -> SIGKILL)
│   └── engine/
│       ├── expert_prune.py         # Load-time REAP360 weight remapper, table validator, symlink view
│       ├── qsa_lowbit.py           # K4V4 / K8V4 / K6V6 byte ABI & exact CPU reference quantizer
│       ├── qsa_triton_kernels.py   # Fused Triton GPU kernels (store_side, load_tile, round_even)
│       ├── qsa_vllm_runtime.py     # vLLM packed QSA runtime integration, warmup & receipt verifier
│       ├── qsa_vllm_patch.py       # Opt-in AST source transforms for vLLM Qwen4Exp QSA ops
│       ├── gdn_state_cache.py      # GDN output-state prefix cache geometry & verified vLLM patcher
│       └── launcher.py             # RTX PRO 6000 vLLM serve command builder
└── tests/                          # Comprehensive unit test suite
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/natalia-jaskowska/arc-prize-2026-arc-agi-3.git
cd arc-prize-2026-arc-agi-3
pip install -e ".[dev]"
```

### 2. Run the Test Suite
```bash
pytest -v
# Or using Python's built-in test runner without extra dependencies:
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### 3. Inspect Scheduler, Pruning Table, and K4V4 KV Layout via CLI
```bash
# Simulate D' priority rankings at early, mid, and late stages of a 9-hour run
arc3-agent simulate --config configs/dprime_scheduler.json --remaining-fraction 0.8
arc3-agent simulate --config configs/dprime_scheduler.json --remaining-fraction 0.1

# Verify integrity & SHA-256 of the pinned 48-layer REAP360 expert pruning table
arc3-agent verify-prune --table configs/expert_prune_table.json

# Print exact byte layout & 43.75% memory savings of the INT4 K4V4 KV cache
arc3-agent kv-format --mode k4v4

# Print the RTX PRO 6000 Blackwell vLLM serve command
arc3-agent serve-cmd --model-path /path/to/qwen3.8-flash-next-reap360-view
```

---

## Reproducing the Exact Kaggle Run

To reproduce the submitted Kaggle run on an **NVIDIA RTX PRO 6000 Blackwell** (9-hour budget):
1. Reference the public submission notebook [`shiiin9/arc-agi-3-19th-43-73`](https://www.kaggle.com/code/shiiin9/arc-agi-3-19th-43-73).
2. Attach the public runtime & harness models:
   - [`shiiin9/vllm-main-e975732-arc3`](https://www.kaggle.com/models/shiiin9/vllm-main-e975732-arc3) (vLLM commit `e975732` + GDN RecoverSSM + SM120 GEMM patches, Apache 2.0)
   - [`shiiin9/taaf-kaggle-source-bundle-copy`](https://www.kaggle.com/models/shiiin9/taaf-kaggle-source-bundle-copy) (Tufa Labs Duck harness, MIT)
   - [`shiiin9/ak-ap2aa3-throughput`](https://www.kaggle.com/models/shiiin9/ak-ap2aa3-throughput) (offline Python 3.12 runtime, CC0)
   - Upstream `qwen3-8-flash-next-mixed-nvfp4-fp8` weights

---

## Authors & Acknowledgments

- **Team 大阪公立大学 & Maciej & Natalia**: [田口雄大 (ydi102143)](https://www.kaggle.com/ydi102143), [shiiin9](https://www.kaggle.com/shiiin9), [Taiiiiiichi](https://www.kaggle.com/taiiiiiichi), [kTomoya (k0mbat)](https://www.kaggle.com/k0mbat), [Maciej Sypetkowski](https://www.kaggle.com/maciejsypetkowski), and [Natalia Jaśkowska](https://www.kaggle.com/nataliajakowska).
- **Upstream Community Credits**: Built upon [Tufa Labs' Duck harness](https://www.kaggle.com/code/jeroencottaar/tufa-labs-duck-harness) (MIT), [Daniel Franzen's Milestone 2 notebook](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution), Lord Han Solo's public vLLM build (Apache 2.0), and `Qwen3.8-Flash-Next`. All code in this repository is released under the **MIT License**.

## Citation

```bibtex
@misc{arc3_2026_silver,
  title  = {ARC Prize 2026 - ARC-AGI-3: 32nd Private / 19th Public LB Solution (REAP360, INT4 KV Cache, GDN State Caching, and D' Adaptive Scheduling)},
  author = {Taguchi, Yudai and shiiin9 and Taiiiiiichi and kTomoya and Sypetkowski, Maciej and Ja{\'s}kowska, Natalia},
  year   = {2026},
  url    = {https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/writeups/19th-public-lb-place-writeup}
}
```

# Single-GPU Inference Engine Architecture (RTX PRO 6000 Blackwell)

In ARC-AGI-3, **110 hidden interactive games** compete for compute inside a **9-hour** single-GPU wall budget. Achieving high score requires maximizing **effective multi-turn decode throughput** across ~40–48 long-context game episodes simultaneously without inducing KV preemptions or prefix-cache thrashing.

## Five Stacked Systems Optimizations

### 1. Mixed NVFP4 / FP8 Checkpoint + CPU Embedding Offload
- Routed experts load natively in **NVFP4 (4-bit)**, attention projections in **FP8**, and remaining weights in **BF16** (53.75 GiB resident).
- Token embeddings and N-gram embeddings are offloaded to host CPU memory to maximize VRAM left for KV cache.

### 2. Load-Time REAP360 Expert Pruning (`arc3_agent.engine.expert_prune`)
- Reduces routed experts by **~30%** (**512 → 360 experts per layer** across all 48 layers) using a pinned, SHA-256-verified keep table (`configs/expert_prune_table.json`).
- Applied dynamically during checkpoint streaming — the source checkpoint on disk is never modified, and the **MTP draft layer (`mtp.*`)** retains its original 512-expert configuration untouched.

### 3. Packed INT4 (`K4V4`) Affine Group-64 KV Cache (`arc3_agent.engine.qsa_lowbit`)
- Target-model main QSA KV tensors are quantized per 64-dim group using **affine 4-bit codes + FP16 `(scale, min)` metadata**, while the MTP draft layer and indexer remain FP8.
- Memory footprint per `head_dim=256` slot drops from **512 bytes (FP8)** to **288 bytes (K4V4)** — a **43.75% memory reduction**.
- With `gpu_memory_utilization = 0.94`, **33.19 GiB** is dedicated to KV cache, holding **~3.77M tokens** (sufficient for 42–48 active games averaging ~62k tokens each).

### 4. MTP-3 Speculative Decoding
- Multi-Token Prediction (MTP) drafts **3 tokens per decode step** with an observed acceptance rate of **~1.6 / 3 tokens**, substantially boosting per-stream interactive responsiveness.

### 5. GDN Linear-Attention Output-State Prefix Caching (`arc3_agent.engine.gdn_state_cache`)
- In Qwen3.8-Flash-Next's hybrid architecture, decode steps write exact GDN (`align` mode) recurrent states at every **1,664-token** block boundary.
- Stock vLLM only hashes prompt-side boundaries, causing the next agent turn to re-prefill the entire previous assistant response.
- Our mode-2 patch (`VLLM_ARC3_GDN_OUTPUT_STATE_CACHE=2`) hashes decode-written boundary states and retains the newest output state referenced until request completion, driving prefix cache hit rates to **89%** at **~1,480 generated tokens/sec**.

# D′ Priority Scheduler & Adaptive Concurrency Control

## 1. D′ Priority Formula (`arc3_agent.scheduler.dprime`)

All 110 ARC-AGI-3 games enter a shared priority queue. An active game holds its slot while reasoning, executing Python, and taking environment actions, and yields its slot only at a **context trim handover** (since its prefix must be re-prefilled after trimming anyway). At each handover, every waiting game — including unstarted games — is re-ranked by:

$$\text{priority} = A \cdot M \cdot C \cdot F + B \cdot \phi$$

| Term | Exact Expression | Role |
| :--- | :--- | :--- |
| **Level Value & Efficiency ($A$)** | $\big(1 + 0.5(\ell - 1)\big)\cdot\frac{55}{\tilde{N}(\tilde{N}+1)/2}\cdot\left(\frac{450}{450 + a}\right)^{2.5}$ | Rewards deeper levels ($\ell$), normalizes across games of varying total levels ($\tilde{N} = \text{clip}(N, 6, 10)$), and penalizes high action counts ($a$). |
| **Clearing Pace ($M$)** | $\text{clip}\!\left(\left(\frac{30{,}000}{\text{mean\_tok\_per\_clear}}\right)^{0.4},\; 0.25,\; 4.0\right)$ | Prioritizes games that clear levels token-efficiently ($M = 1$ before level 1 is cleared). |
| **Patience ($C$)** | $0.1 \max(0.1, 1 - a / 115) + 0.9 \max(0.1, 1 - t / T)$ | Decays linearly with level tokens ($t$, 90%) and actions ($a$, 10%), floored at 0.1. Token scale $T = 675{,}659 \cdot \text{clip}(\text{pace}/30{,}000, 0.5, 2)^{0.5}$ adapts to game speed. |
| **First-Level Bonus ($F$)** | $1 + 2.0 \cdot \frac{t}{675{,}659 + t}$ for $\ell = 1$, else $1$ | Encourages completing initial rule discovery before abandoning level 1. |
| **Levels-Left Bonus ($B$)** | Additive: `16` ($\ge 3$ left), `14` ($2$ left), `10` ($1$ left), `0` ($0$ left) | Favors games with large remaining scoring upside early in the run. |
| **Tail Fade ($\phi$)** | Linearly fades $1 \to 0$ over the last **60%** of the run | Shifts focus cleanly to maximizing immediate current-level clears near the 9-hour deadline. |

## 2. Adaptive KV + Prefix-Hit-Rate Admission (`arc3_agent.scheduler.admission`)

Active concurrency moves dynamically between **39 and 48 slots** by polling vLLM's `/metrics` every 10 seconds:

- **Step Up (+1 slot, cooldown 30s)** when:
  - games are waiting in the queue,
  - `vllm:kv_cache_usage_perc < 0.80`, **and**
  - 180-second sliding-window prefix cache hit rate is `>= 0.87` (or insufficient query volume `< 300k` tokens).
- **Step Down (-1 slot, cooldown 20s)** when:
  - `vllm:kv_cache_usage_perc > 0.86`, **or**
  - 180-second sliding-window prefix cache hit rate drops below `0.83`.

Crucially, stepping down never kills an in-flight game — it decrements available gate capacity so the next game reaching a context trim yields its slot cleanly.

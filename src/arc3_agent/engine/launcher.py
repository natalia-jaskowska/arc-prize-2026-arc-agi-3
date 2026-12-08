"""Structured vLLM launch command builder for the single-GPU RTX PRO 6000 Blackwell engine."""

from __future__ import annotations

import json
from pathlib import Path

from ..config import EngineConfig


def build_rtx6000_serve_command(
    model_path: str | Path,
    config: EngineConfig | None = None,
    *,
    python_executable: str = "python",
) -> list[str]:
    """Build the vLLM serve command matching our 1,480 tok/s RTX PRO 6000 deployment."""
    config = config or EngineConfig()
    speculative_cfg = {
        "method": "mtp",
        "num_speculative_tokens": config.mtp_num_speculative_tokens,
    }
    return [
        python_executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        str(model_path),
        "--served-model-name",
        config.served_model_name,
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
        "--max-num-seqs",
        str(config.max_num_seqs),
        "--max-model-len",
        str(config.max_model_len),
        "--max-num-batched-tokens",
        str(config.max_num_batched_tokens),
        "--enable-chunked-prefill",
        "--enable-prefix-caching",
        "--speculative-config",
        json.dumps(speculative_cfg),
        "--compilation-config",
        json.dumps({"max_cudagraph_capture_size": config.cudagraph_max_size}),
        "--mm-processor-kwargs",
        json.dumps({"max_pixels": config.max_image_pixels}),
        "--reasoning-parser",
        config.reasoning_parser,
        "--tool-call-parser",
        config.tool_call_parser,
        "--enable-auto-tool-choice",
    ]

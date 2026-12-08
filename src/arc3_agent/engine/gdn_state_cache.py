"""GDN linear-attention output-state prefix caching specification & verified vLLM patcher.

In Qwen3.8-Flash-Next's hybrid linear-attention + sparse-attention architecture, decoding
writes exact GDN (Mamba `align` mode) recurrent states at every 1,664-token block boundary.
Stock vLLM never hashes output-side boundary states, forcing the next agent turn to re-read
the entire previous assistant reply from the last prompt boundary.

Setting `VLLM_ARC3_GDN_OUTPUT_STATE_CACHE=2` hashes output boundary states past the prompt
and retains the newest output state referenced until request completion (at most one extra
block per running sequence), eliminating redundant re-prefill across multi-turn episodes.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import os
from pathlib import Path

GDN_CACHE_ENV_VAR = "VLLM_ARC3_GDN_OUTPUT_STATE_CACHE"
GDN_TARGET_FILE = "vllm/v1/core/single_type_kv_cache_manager.py"
GDN_SOURCE_SHA256 = "97a0a4518c757cbe48e0d13d7a1890f48bc0db777004a3d66a8eb9ea73ba2405"
GDN_RESULT_SHA256 = "75910d9f181acc04228da78917c8a6b644345f3449a32f4f2101ed9001d984d0"

GDN_PATCH_HUNKS: tuple[tuple[str, str], ...] = (
    (
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
        "import itertools\n"
        "from abc import ABC, abstractmethod\n"
        "from collections import defaultdict\n"
        "from collections.abc import Sequence\n",
        "# SPDX-License-Identifier: Apache-2.0\n"
        "# SPDX-FileCopyrightText: Copyright contributors to the vLLM project\n"
        "import itertools\n"
        "import os\n"
        "from abc import ABC, abstractmethod\n"
        "from collections import defaultdict\n"
        "from collections.abc import Sequence\n",
    ),
    (
        "\nlogger = init_logger(__name__)\n\n\n"
        "class SingleTypeKVCacheManager(ABC):\n"
        '    """An abstract base class for a manager that handle the kv cache management\n',
        "\nlogger = init_logger(__name__)\n\n"
        '# ARC3: keep GDN (Mamba "align") states that decode writes past the prompt.\n'
        "#   0 (default): stock behaviour.\n"
        "#   1: hash decode-written block-boundary states + full-attention entry one hash unit above.\n"
        "#   2: as 1, and hold the newest such state referenced until request completion.\n"
        'ARC3_GDN_OUTPUT_STATE_CACHE_SWITCH = "VLLM_ARC3_GDN_OUTPUT_STATE_CACHE"\n\n\n'
        "def arc3_gdn_output_state_cache_mode() -> int:\n"
        '    """Read the ARC3 output-state cache switch (0, 1 or 2; 0 when unset)."""\n'
        '    value = os.environ.get(ARC3_GDN_OUTPUT_STATE_CACHE_SWITCH, "0").strip() or "0"\n'
        '    if value not in ("0", "1", "2"):\n'
        '        raise ValueError(f"{ARC3_GDN_OUTPUT_STATE_CACHE_SWITCH} must be 0, 1 or 2")\n'
        "    return int(value)\n\n\n"
        "class SingleTypeKVCacheManager(ABC):\n"
        '    """An abstract base class for a manager that handle the kv cache management\n',
    ),
    (
        "        if self.block_size == hash_block_size:\n"
        "            return\n"
        "        self._cache_partial_tail_block(request, num_tokens)\n\n"
        "    def _cache_partial_tail_block(\n"
        "        self,\n",
        "        if self.block_size == hash_block_size:\n"
        "            return\n"
        "        self._cache_partial_tail_block(request, num_tokens)\n"
        "        if self.arc3_output_state_mode:\n"
        "            self._cache_output_partial_block(request, num_tokens)\n\n"
        "    @property\n"
        "    def arc3_output_state_mode(self) -> int:\n"
        '        mode = self.__dict__.get("_arc3_output_state_mode")\n'
        "        if mode is None:\n"
        "            mode = (\n"
        "                arc3_gdn_output_state_cache_mode()\n"
        "                if type(self) is FullAttentionManager\n"
        "                else 0\n"
        "            )\n"
        '            self.__dict__["_arc3_output_state_mode"] = mode\n'
        "        return mode\n\n"
        "    def _cache_output_partial_block(self, request: Request, num_tokens: int) -> None:\n"
        "        hash_block_size = self.block_pool.hash_block_size\n"
        "        if num_tokens < request.num_prompt_tokens + hash_block_size:\n"
        "            return\n"
        "        block_idx = (num_tokens - hash_block_size) // self.block_size\n"
        "        if block_idx * self.block_size <= request.num_prompt_tokens:\n"
        "            return\n"
        "        boundary_tokens = block_idx * self.block_size + hash_block_size\n"
        "        blocks = self.req_to_blocks.get(request.request_id)\n"
        "        if blocks is None or block_idx >= len(blocks):\n"
        "            return\n"
        "        block = blocks[block_idx]\n"
        "        if block.is_null or block.block_hash is not None:\n"
        "            return\n"
        "        self.block_pool.cache_partial_block(\n"
        "            request=request,\n"
        "            block=block,\n"
        "            num_tokens=boundary_tokens,\n"
        "            kv_cache_group_id=self.kv_cache_group_id,\n"
        "            block_size=self.block_size,\n"
        "        )\n\n"
        "    def _cache_partial_tail_block(\n"
        "        self,\n",
    ),
)


@dataclass(frozen=True)
class GDNStateCacheSpec:
    """Configuration & block geometry for GDN output-state prefix caching."""

    mode: int = 2
    block_size_tokens: int = 1_664
    hash_unit_tokens: int = 128
    target_vllm_module: str = GDN_TARGET_FILE

    def output_boundary_positions(self, prompt_tokens: int, total_tokens: int) -> list[int]:
        """Return token offsets past the prompt where decode writes cacheable GDN states."""
        if self.mode == 0 or total_tokens <= prompt_tokens:
            return []
        first_block = prompt_tokens // self.block_size_tokens
        end_block = total_tokens // self.block_size_tokens
        return [b * self.block_size_tokens for b in range(first_block + 1, end_block + 1)]

    def full_attention_entry_tokens(self, total_tokens: int, prompt_tokens: int) -> int | None:
        """Return the full-attention partial-block token offset needed for MTP joint hit."""
        if self.mode == 0 or total_tokens < prompt_tokens + self.hash_unit_tokens:
            return None
        block_idx = (total_tokens - self.hash_unit_tokens) // self.block_size_tokens
        if block_idx * self.block_size_tokens <= prompt_tokens:
            return None
        return block_idx * self.block_size_tokens + self.hash_unit_tokens


def get_gdn_cache_mode() -> int:
    """Read `VLLM_ARC3_GDN_OUTPUT_STATE_CACHE` (`0`, `1`, or `2`; defaults to `0`)."""
    raw = os.environ.get(GDN_CACHE_ENV_VAR, "0").strip() or "0"
    if raw not in ("0", "1", "2"):
        raise ValueError(f"{GDN_CACHE_ENV_VAR} must be 0, 1, or 2 (got {raw!r})")
    return int(raw)


def apply_gdn_patch_text(source: str, hunks: tuple[tuple[str, str], ...] = GDN_PATCH_HUNKS) -> str:
    """Apply `hunks` cleanly to `single_type_kv_cache_manager.py` source text."""
    patched = source
    for old, new in hunks:
        if patched.count(old) != 1:
            raise RuntimeError("GDN output-state patch hunk did not match uniquely")
        patched = patched.replace(old, new, 1)
    return patched


def verify_installed_vllm_gdn_target() -> dict[str, str]:
    """Locate and hash vLLM's `single_type_kv_cache_manager.py` against pinned SHAs."""
    path = Path(str(importlib.metadata.distribution("vllm").locate_file(GDN_TARGET_FILE)))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    state = (
        "patched"
        if digest == GDN_RESULT_SHA256
        else ("unpatched_compatible" if digest == GDN_SOURCE_SHA256 else "different_version")
    )
    return {"path": str(path), "sha256": digest, "state": state}

"""Load-time REAP360 MoE expert pruning (512 -> 360 experts/layer) preserving MTP draft weights.

Instead of mutating or duplicating the ~54 GiB NVFP4/FP8 source checkpoint on disk, this
module builds a lightweight symlinked config view (`num_experts: 360`) and remaps expert
and router weight tensors on the fly during vLLM checkpoint loading using a pinned,
SHA-256-verified 48-layer keep table (`configs/expert_prune_table.json`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any
from collections.abc import Callable, Iterable, Iterator

EXPERT_TENSOR_RE = re.compile(
    r"^(model\.(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.)(\d+)(\..+)$"
)
ROUTER_TENSOR_RE = re.compile(
    r"^model\.(?:language_model\.)?layers\.(\d+)\.mlp\.gate\.weight$"
)


def read_prune_table(
    path: str | Path,
    *,
    expected_layers: int = 48,
    expected_kept: int = 360,
    original_experts: int = 512,
) -> tuple[dict[int, list[int]], str]:
    """Validate and parse a REAP expert keep table, returning `(layer -> keep_ids, sha256)`."""
    table_path = Path(path)
    raw_bytes = table_path.read_bytes()
    digest = hashlib.sha256(raw_bytes).hexdigest()
    table = json.loads(raw_bytes.decode("utf-8"))

    if table.get("num_experts") != expected_kept:
        raise ValueError(
            f"Expected num_experts={expected_kept}, got {table.get('num_experts')!r}"
        )
    expected_keys = {str(i) for i in range(expected_layers)}
    if set(table.get("keep", {})) != expected_keys:
        raise ValueError(f"Expected keep entries for layers 0..{expected_layers - 1}")

    keep: dict[int, list[int]] = {int(layer): ids for layer, ids in table["keep"].items()}
    for layer, ids in keep.items():
        if (
            len(ids) != expected_kept
            or any(type(i) is not int for i in ids)
            or ids != sorted(set(ids))
            or ids[0] < 0
            or ids[-1] >= original_experts
        ):
            raise ValueError(f"Invalid sorted expert keep list for layer {layer}")
    return keep, digest


def remap_weights(
    weights: Iterable[tuple[str, Any]],
    keep: dict[int, list[int]],
    select_rows: Callable[[Any, list[int]], Any],
    counts: dict[str, Any] | None = None,
    *,
    original_experts: int = 512,
) -> Iterator[tuple[str, Any]]:
    """Stream-filter and renumber target MoE experts & slice router gates while leaving MTP intact."""
    mapping = {
        layer: {old_id: new_id for new_id, old_id in enumerate(ids)}
        for layer, ids in keep.items()
    }
    stats = (
        counts
        if counts is not None
        else {"kept_tensors": 0, "dropped_tensors": 0, "experts": set(), "routers": set()}
    )

    for name, tensor in weights:
        match = EXPERT_TENSOR_RE.fullmatch(name)
        if match:
            layer, expert = int(match.group(2)), int(match.group(3))
            if layer not in mapping or not (0 <= expert < original_experts):
                raise ValueError(f"Unexpected target expert tensor: {name}")
            if expert not in mapping[layer]:
                stats["dropped_tensors"] += 1
                continue
            stats["kept_tensors"] += 1
            stats["experts"].add((layer, expert))
            yield f"{match.group(1)}{mapping[layer][expert]}{match.group(4)}", tensor
            continue

        match = ROUTER_TENSOR_RE.fullmatch(name)
        if match:
            layer = int(match.group(1))
            if layer not in keep or tensor.shape[0] != original_experts:
                raise ValueError(f"Unexpected target router tensor: {name}")
            stats["routers"].add(layer)
            yield name, select_rows(tensor, keep[layer])
            continue

        # MTP draft weights (`mtp.*`), shared experts, PLE, attention, and lm_head pass through unchanged.
        yield name, tensor


def create_pruned_model_view(
    model_dir: str | Path,
    destination: str | Path,
    prune_table: str | Path,
    *,
    kept_experts: int = 360,
    original_experts: int = 512,
    expected_layers: int = 48,
) -> Path:
    """Create a symlinked directory with `config.json` updated to `num_experts=360`."""
    source = Path(model_dir)
    dest = Path(destination)
    read_prune_table(
        prune_table,
        expected_layers=expected_layers,
        expected_kept=kept_experts,
        original_experts=original_experts,
    )
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    text_cfg = config["text_config"]
    if (
        text_cfg.get("num_experts") != original_experts
        or text_cfg.get("num_hidden_layers") != expected_layers
    ):
        raise ValueError("Source checkpoint architecture does not match 48-layer 512-expert backbone")

    text_cfg["num_experts"] = kept_experts
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for entry in source.iterdir():
        if entry.name != "config.json":
            (dest / entry.name).symlink_to(entry.resolve(), target_is_directory=entry.is_dir())
    return dest

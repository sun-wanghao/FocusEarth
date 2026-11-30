"""File hashing, inference resource validation, and execution status."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path, PurePosixPath
from typing import Any


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha256(value: Any) -> str:
    """Hash a UTF-8 JSON value with sorted keys and compact separators."""
    serialized = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def check_output_path(path):
    """Validate a new output path without creating directories."""
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing output path: {path}")
    parent = next(p for p in path.absolute().parents if p.exists())
    if not parent.is_dir():
        raise NotADirectoryError(str(parent))


def check_qwen_files(directory):
    """Validate local Qwen metadata and indexed weight shards."""
    root = Path(directory)
    required = (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "preprocessor_config.json",
        "model.safetensors.index.json",
    )
    missing = [
        str(root / name)
        for name in required
        if not (root / name).is_file() or (root / name).stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError("missing Qwen files: " + ", ".join(missing))
    index = json.loads((root / required[-1]).read_text(encoding="utf-8"))
    weights = index.get("weight_map") if isinstance(index, dict) else None
    if not isinstance(weights, dict) or not weights:
        raise ValueError("Qwen weight index has no weight_map")
    if any(not isinstance(name, str) for name in weights.values()):
        raise ValueError("invalid Qwen shard name")
    for name in sorted(set(weights.values())):
        relative = PurePosixPath(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or "\\" in name
            or not name.endswith(".safetensors")
        ):
            raise ValueError(f"invalid Qwen shard name: {name!r}")
        shard = root / name
        if not shard.is_file() or shard.stat().st_size == 0:
            raise FileNotFoundError(f"missing or empty Qwen shard: {shard}")


def check_inference_resources(config):
    """Validate model files, runtime dependencies, and CUDA availability."""
    from .models.qwen3_vl import TRANSFORMERS_VERSION

    missing = [
        f"{name}: {path}"
        for name, path in config["scoring_encoders"]["checkpoints"].items()
        if not Path(path).is_file()
    ]
    if missing:
        raise FileNotFoundError("missing encoder checkpoints: " + ", ".join(missing))
    check_qwen_files(config['answer_model']['checkpoint'])
    try:
        version = importlib.metadata.version('transformers')
        importlib.metadata.version('en-core-web-sm')
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"missing inference dependency: {exc.name}; follow README Installation") from exc
    if version != TRANSFORMERS_VERSION:
        raise RuntimeError(f"requires transformers=={TRANSFORMERS_VERSION}, found {version}")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the documented inference configuration')
    device = torch.device(config['scoring_encoders']['device'])
    if (
        device.type == "cuda"
        and device.index is not None
        and device.index >= torch.cuda.device_count()
    ):
        raise RuntimeError(f'CUDA device unavailable: {device}')


def prediction_status(predictions, expected):
    """Report execution health separately from answer correctness."""
    failed = sum(
        row.get("status") in {"ERROR", "FAILED", "FAILURE"}
        for row in predictions
    )
    if len(predictions) != expected:
        raise RuntimeError(f'prediction population mismatch: {len(predictions)} != {expected}')
    state = (
        "FAILED" if failed == expected and expected
        else "PARTIAL" if failed
        else "COMPLETE"
    )
    return {
        "state": state,
        "failed_predictions": failed,
        "total_predictions": expected,
    }

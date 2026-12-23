"""Resolve and enforce the reviewed E0 and P2.9 settings."""

import copy
from pathlib import Path

import torch

from htl.eval.artifacts import read_json
from htl.train.checkpoint import compute_config_hash


CONFIG_ROOT = Path(__file__).resolve().parents[3] / "configs"


def reviewed_golden(root=CONFIG_ROOT):
    root = Path(root)
    golden = read_json(root / "golden.json")
    ledger = read_json(root / "golden_changelog.json")
    previous = None
    for item in ledger:
        if (set(item) != {"previous", "sha256", "reference", "decision"}
                or item["previous"] != previous or not item["reference"] or not item["decision"]):
            raise ValueError("Invalid golden configuration change log.")
        previous = item["sha256"]
    if compute_config_hash(golden) != previous:
        raise ValueError("Golden configuration change has no matching change-log entry.")
    return golden


def _merge(dst, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)


def resolve_config(architecture, strategy, experiment="e0", *, root=CONFIG_ROOT):
    """Merge base → model → strategy → approved experiment, with strict layer parity."""
    root = Path(root)
    golden = reviewed_golden(root)
    if (architecture not in golden["models"] or strategy not in {"FE", "PFT", "FFT"}
            or experiment not in {"e0", "smoke"}):
        raise ValueError("Unsupported run configuration.")
    if experiment == "smoke" and (architecture, strategy) != ("efficientnet_b0", "FE"):
        raise ValueError("P2.9 uses EfficientNet-B0 FE on CPU only.")
    result = {}
    for path, expected in (
        ("base.yaml", golden["base"]),
        (f"models/{architecture}.yaml", golden["models"][architecture]),
        (f"strategies/{strategy.lower()}.yaml", golden["strategies"][strategy.lower()]),
        (f"experiments/{experiment}.yaml", golden["experiments"][experiment]),
    ):
        layer = read_json(root / path)
        if compute_config_hash(layer) != compute_config_hash(expected):
            raise ValueError(f"{path} differs from the reviewed specification (fields, types or values).")
        _merge(result, layer)
    return result


def check_resolved(config):
    experiment = {"E0": "e0", "P2.9": "smoke"}.get(config.get("experiment"))
    expected = resolve_config(config.get("architecture"), config.get("strategy"), experiment)
    if "batch_fallback" in config and experiment == "e0":
        expected = _with_batch_fallback(expected)
    if compute_config_hash(config) != compute_config_hash(expected):
        raise ValueError("Resolved request differs from the reviewed configuration.")


def run_id(config, fixture_id=None):
    lr = config["optimizer"]["head_lr" if config["strategy"] == "FE" else "backbone_lr"]
    display = f"{lr:.0e}".replace("e-0", "e-")
    core = f"{config['architecture'].replace('_', '-')}-{config['strategy'].lower()}-lr{display}-s{config['seed']}"
    if config["kind"] == "synthetic":
        import re

        if not isinstance(fixture_id, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]*", fixture_id):
            raise ValueError("Synthetic runs need a short lowercase fixture ID.")
        return f"synthetic-{fixture_id}-{core}"
    return core


def oom_fallback(config, error, *, device, committed_epochs):
    """Return the C6 configuration for a clean first-epoch CUDA OOM restart."""
    check_resolved(config)
    if (config["kind"] != "production" or not is_cuda_oom(error, device)):
        raise ValueError("Batch fallback is reserved for a qualifying production CUDA OOM.")
    if "batch_fallback" in config:
        raise ValueError("A second CUDA OOM at batch 32 requires explicit disposition.")
    if committed_epochs != 0:
        raise ValueError("Batch-64 progress cannot resume with batch 32. Preserve the run for disposition.")
    return _with_batch_fallback(config)


def is_cuda_oom(error, device):
    # PyTorch exposes the same exception type for some non-CUDA allocators.
    # Require a CUDA allocator message as well as the typed exception.
    return (torch.device(device).type == "cuda" and isinstance(error, torch.cuda.OutOfMemoryError)
            and ("cuda out of memory" in str(error).lower() or "cuda error: out of memory" in str(error).lower()))


def _with_batch_fallback(config):
    fallback = copy.deepcopy(config)
    fallback["train"]["batch_size"] = fallback["train"]["fallback_batch_size"]
    fallback["batch_fallback"] = {
        "reason": "cuda_out_of_memory", "original_batch": 64, "effective_batch": 32,
        "bn_batch_size_changed": True,
    }
    return fallback

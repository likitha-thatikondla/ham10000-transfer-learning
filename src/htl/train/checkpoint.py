
"""Checkpoint persistence and reproducibility utilities."""

import hashlib
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_VERSION = 2

def compute_config_hash(config):
    """Return a stable SHA-256 hash for a JSON-serializable config."""

    try:
        canonical = json.dumps(
            config,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Configuration must be JSON-serializable."
        ) from exc

    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

def capture_rng_state(loader_generator=None, validation_generator=None, *, include_cuda=None):
    """Capture Python, NumPy, PyTorch and optional loader RNG states."""

    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if (torch.cuda.is_available() if include_cuda is None else include_cuda)
            else None
        ),
        "loader_generator": (
            loader_generator.get_state()
            if loader_generator is not None
            else None
        ),
        "validation_generator": (
            validation_generator.get_state() if validation_generator is not None else None
        ),
    }

    return state

def validate_rng_state(state, loader_generator=None, validation_generator=None, *, expect_cuda=None):
    """Check topology and state shape without changing active RNG streams."""

    required = {
        "python",
        "numpy",
        "torch_cpu",
        "torch_cuda",
        "loader_generator",
        "validation_generator",
    }

    if not isinstance(state, dict) or not required.issubset(state):
        raise ValueError("Invalid RNG state structure.")

    cuda_state = state["torch_cuda"]
    if expect_cuda is not None and (cuda_state is not None) != expect_cuda:
        raise ValueError("Checkpoint CPU/CUDA RNG mode differs from the active run.")
    if cuda_state is not None:
        if (not isinstance(cuda_state, (tuple, list)) or not torch.cuda.is_available()
                or len(cuda_state) != torch.cuda.device_count() or not cuda_state):
            raise RuntimeError(
                "Checkpoint CUDA RNG state does not match the available CUDA devices."
            )

    generators = {
        "torch_cpu": torch.Generator(device="cpu"),
        "loader_generator": loader_generator,
        "validation_generator": validation_generator,
    }
    for key, generator in generators.items():
        if (state[key] is None) != (generator is None):
            raise ValueError(
                f"Checkpoint DataLoader generator configuration mismatch for {key}."
            )
        if generator is not None:
            if not torch.is_tensor(state[key]) or state[key].dtype != torch.uint8 or state[key].ndim != 1:
                raise ValueError(f"Malformed checkpoint RNG tensor for {key}.")
            probe = torch.Generator(device="cpu")
            probe.set_state(state[key].cpu())
    if cuda_state is not None and any(
        not torch.is_tensor(item) or item.dtype != torch.uint8 or item.ndim != 1 or not item.numel()
        for item in cuda_state
    ):
        raise ValueError("Malformed checkpoint CUDA RNG tensor.")
    random.Random(0).setstate(state["python"])
    np.random.RandomState(0).set_state(state["numpy"])


def restore_rng_state(state, loader_generator=None, validation_generator=None):
    """Restore previously captured RNG states."""
    validate_rng_state(state, loader_generator, validation_generator)

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all([item.cpu() for item in state["torch_cuda"]])
    for key, generator in (("loader_generator", loader_generator),
                           ("validation_generator", validation_generator)):
        if generator is not None:
            generator.set_state(state[key].cpu())


def validate_precision_state(checkpoint, *, amp_enabled):
    """Check GradScaler mode and state before loading the model or optimizer."""
    import math

    state = checkpoint["scaler_state"]
    fields = {"scale", "growth_factor", "backoff_factor", "growth_interval", "_growth_tracker"}
    if not isinstance(state, dict) or (set(state) != fields if amp_enabled else bool(state)):
        raise ValueError("Checkpoint GradScaler state differs from the active precision mode.")
    if amp_enabled and (
        any(type(state[key]) not in (int, float) or not math.isfinite(state[key])
            for key in ("scale", "growth_factor", "backoff_factor"))
        or state["scale"] <= 0 or state["growth_factor"] <= 1 or not 0 < state["backoff_factor"] < 1
        or type(state["growth_interval"]) is not int or state["growth_interval"] <= 0
        or type(state["_growth_tracker"]) is not int or state["_growth_tracker"] < 0
    ):
        raise ValueError("Malformed CUDA GradScaler state.")


def validate_epoch_progress(checkpoint, *, epochs, steps_per_epoch):
    """Check the position of the epoch-only checkpoint against the schedule."""
    completed = checkpoint["epoch_completed"]
    if (
        checkpoint["epochs"] != epochs
        or checkpoint["total_steps"] != steps_per_epoch * epochs
        or checkpoint["warmup_steps"] != steps_per_epoch
        or type(completed) is not int or not 1 <= completed <= epochs
        or len(checkpoint["history"]) != completed
        or not 1 <= checkpoint["best_epoch"] <= completed
        or checkpoint["global_step"] != completed * steps_per_epoch
    ):
        raise ValueError("Checkpoint schedule or completed epoch is inconsistent.")


def restore_training_state(checkpoint, model, optimizer, scaler, *, cuda):
    """Restore through PyTorch's parameter-aware optimizer loader."""
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if cuda:
        for group in optimizer.param_groups:
            for param in group["params"]:
                for key, value in optimizer.state.get(param, {}).items():
                    # Non-capturable AdamW stores the scalar step on CPU.
                    device = "cpu" if key == "step" and not (group["capturable"] or group["fused"]) else param.device
                    if torch.is_tensor(value) and value.device != torch.device(device):
                        raise ValueError(f"Restored AdamW tensor {key} has the wrong device.")
    scaler.load_state_dict(checkpoint["scaler_state"])

def save_checkpoint_atomic(checkpoint, path):
    """Save a checkpoint atomically using a temporary file."""
    _write_atomic(path, lambda stream: torch.save(checkpoint, stream))


def save_completion_marker(marker, path):
    """Persist the validated completion record before checkpoint cleanup."""
    payload = json.dumps(marker, sort_keys=True, allow_nan=False).encode("utf-8")
    _write_atomic(path, lambda stream: stream.write(payload))


def _write_atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            write(temporary_file)

            temporary_file.flush()
            os.fsync(temporary_file.fileno())

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def clean_checkpoint_temps(run_path):
    """Remove abandoned atomic files after validating this run's identity."""
    for artifact in ("last.pt", "best.pt", "DONE"):
        for temporary in run_path.glob(f".{artifact}.????????.tmp"):
            temporary.unlink(missing_ok=True)


def load_checkpoint(path, map_location="cpu"):
    """Load a trusted project checkpoint."""

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Checkpoint must contain a dictionary.")

    if checkpoint.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported or missing checkpoint version. Expected v{CHECKPOINT_VERSION}; "
            "legacy checkpoints lack the required identity or resume state."
        )

    return checkpoint

def validate_config_hash(checkpoint, config):
    """Reject a checkpoint created with a different configuration."""

    expected_hash = compute_config_hash(config)
    saved_hash = checkpoint.get("config_hash")

    if saved_hash != expected_hash:
        raise ValueError(
            "Checkpoint configuration hash mismatch. "
            "Resume aborted."
        )


def selected_checkpoint(checkpoint):
    """Build the best-weights artifact from a committed last checkpoint."""
    return {
        "checkpoint_version": CHECKPOINT_VERSION,
        "config_hash": checkpoint["config_hash"],
        "epoch": checkpoint["best_epoch"],
        "best_val_macro_f1": checkpoint["best_macro_f1"],
        "best_val_loss_unweighted": checkpoint["best_val_ce"],
        "model_state": checkpoint["best_model_state"],
    }


def best_matches_checkpoint(best, expected):
    """Compare the persisted selection and tensor values to the authority."""
    for key in ("checkpoint_version", "config_hash", "epoch",
                "best_val_macro_f1", "best_val_loss_unweighted"):
        if best.get(key) != expected[key]:
            return False
    saved = best.get("model_state")
    weights = expected["model_state"]
    return (
        isinstance(saved, dict)
        and saved.keys() == weights.keys()
        and all(torch.is_tensor(saved[key]) and saved[key].dtype == tensor.dtype
                and torch.equal(saved[key], tensor) for key, tensor in weights.items())
    )

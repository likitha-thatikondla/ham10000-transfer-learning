
import random

import numpy as np
import pytest
import torch

from htl.train.checkpoint import (
    CHECKPOINT_VERSION,
    capture_rng_state,
    compute_config_hash,
    load_checkpoint,
    restore_rng_state,
    save_checkpoint_atomic,
    validate_config_hash,
)

def test_config_hash_is_order_independent():
    first = {"seed": 42, "model": "resnet50"}
    second = {"model": "resnet50", "seed": 42}

    assert compute_config_hash(first) == compute_config_hash(second)

def test_config_hash_changes_when_value_changes():
    first = {"seed": 42}
    second = {"seed": 43}

    assert compute_config_hash(first) != compute_config_hash(second)

def test_config_hash_rejects_non_serializable_values():
    with pytest.raises(ValueError, match="JSON-serializable"):
        compute_config_hash({"invalid": object()})

def test_rng_state_round_trip_including_loader_generator():
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)

    loader_generator = torch.Generator()
    loader_generator.manual_seed(123)
    validation_generator = torch.Generator().manual_seed(456)

    state = capture_rng_state(loader_generator, validation_generator)

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(1)
    expected_loader = torch.rand(1, generator=loader_generator)
    expected_validation = torch.rand(1, generator=validation_generator)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    loader_generator.manual_seed(999)
    validation_generator.manual_seed(999)

    restore_rng_state(state, loader_generator, validation_generator)

    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    assert torch.equal(torch.rand(1), expected_torch)
    assert torch.equal(
        torch.rand(1, generator=loader_generator),
        expected_loader,
    )
    assert torch.equal(torch.rand(1, generator=validation_generator), expected_validation)

def test_rng_state_requires_loader_generator_when_saved():
    generator = torch.Generator()
    state = capture_rng_state(generator)

    with pytest.raises(ValueError, match="DataLoader generator"):
        restore_rng_state(state, loader_generator=None)

def test_rng_state_rejects_invalid_structure():
    with pytest.raises(ValueError, match="Invalid RNG state"):
        restore_rng_state({"python": None})

def test_atomic_save_and_load_round_trip(tmp_path):
    path = tmp_path / "last.pt"

    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": 3,
        "model_state": {"weight": torch.tensor([1.0, 2.0])},
    }

    save_checkpoint_atomic(checkpoint, path)
    loaded = load_checkpoint(path)

    assert loaded["epoch"] == 3
    assert torch.equal(
        loaded["model_state"]["weight"],
        checkpoint["model_state"]["weight"],
    )

def test_atomic_save_preserves_previous_checkpoint_on_failure(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "last.pt"

    original = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": 1,
    }

    save_checkpoint_atomic(original, path)

    def interrupted_save(checkpoint, file_object):
        file_object.write(b"partial checkpoint")
        raise RuntimeError("Simulated write failure")

    monkeypatch.setattr(torch, "save", interrupted_save)

    with pytest.raises(RuntimeError, match="Simulated write failure"):
        save_checkpoint_atomic(
            {
                "checkpoint_version": CHECKPOINT_VERSION,
                "epoch": 2,
            },
            path,
        )

    # The previously valid checkpoint must remain usable.
    loaded = load_checkpoint(path)

    assert loaded["epoch"] == 1

    # Failed temporary files must be cleaned up.
    assert list(tmp_path.glob("*.tmp")) == []
    assert list(tmp_path.glob(".*.tmp")) == []

def test_load_checkpoint_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "missing.pt")

def test_load_checkpoint_rejects_invalid_version(tmp_path):
    path = tmp_path / "invalid.pt"

    torch.save({"checkpoint_version": 999}, path)

    with pytest.raises(ValueError, match="Unsupported"):
        load_checkpoint(path)


def test_legacy_checkpoint_cannot_be_resumed(tmp_path):
    path = tmp_path / "last.pt"
    torch.save({"checkpoint_version": 1}, path)
    with pytest.raises(ValueError, match="legacy checkpoints"):
        load_checkpoint(path)

def test_config_hash_validation_accepts_matching_config():
    config = {
        "architecture": "resnet50",
        "strategy": "FE",
        "seed": 42,
    }

    checkpoint = {
        "config_hash": compute_config_hash(config)
    }

    validate_config_hash(checkpoint, config)

def test_config_hash_validation_rejects_changed_config():
    original_config = {"seed": 42}
    changed_config = {"seed": 43}

    checkpoint = {
        "config_hash": compute_config_hash(original_config)
    }

    with pytest.raises(ValueError, match="hash mismatch"):
        validate_config_hash(checkpoint, changed_config)

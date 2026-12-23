
import random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from htl.utils import paths
from htl.utils.constants import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    NUM_CLASSES,
)
from htl.utils.hashing import sha256_file
from htl.utils.seeding import seed_everything
from htl.utils.environment import capture_environment


# T-03.1: Verify canonical class order and mapping.
def test_class_order_and_mapping():
    expected_classes = (
        "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"
    )

    assert CLASS_NAMES == expected_classes
    assert CLASS_TO_IDX == {
        "akiec": 0,
        "bcc": 1,
        "bkl": 2,
        "df": 3,
        "mel": 4,
        "nv": 5,
        "vasc": 6,
    }
    assert NUM_CLASSES == 7


# T-03.2: Verify name-index round trip.
def test_class_mapping_round_trip():
    for class_name, index in CLASS_TO_IDX.items():
        assert IDX_TO_CLASS[index] == class_name


# Hashing: Verify SHA-256 against a known test value.
def test_sha256_file(tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_bytes(b"abc")

    expected_hash = (
        "ba7816bf8f01cfea414140de5dae2223"
        "b00361a396177a9cb410ff61f20015ad"
    )

    assert sha256_file(test_file) == expected_hash


# Hashing: Reject an invalid chunk size.
def test_sha256_invalid_chunk_size(tmp_path):
    test_file = tmp_path / "sample.txt"
    test_file.write_text("test", encoding="utf-8")

    with pytest.raises(ValueError):
        sha256_file(test_file, chunk_size=0)


# Seeding: Verify reproducibility.
def test_seed_everything_reproducibility():
    seed_everything(42)

    first_python = random.random()
    first_numpy = np.random.rand()
    first_torch = torch.rand(1).item()

    seed_everything(42)

    assert random.random() == first_python
    assert np.random.rand() == first_numpy
    assert torch.rand(1).item() == first_torch


# Seeding: Reject invalid seeds.
@pytest.mark.parametrize("invalid_seed", [-1, 1.5, True])
def test_seed_everything_invalid_seed(invalid_seed):
    with pytest.raises(ValueError):
        seed_everything(invalid_seed)


# Environment: Verify required information is returned.
def test_environment_capture():
    environment = capture_environment()

    assert isinstance(environment, dict)
    assert "versions" in environment
    assert "python" in environment["versions"]
    assert "pytorch" in environment["versions"]
    assert "gpu_name" in environment
    assert "vcpu_count" in environment


@pytest.mark.parametrize(
    ("platform_stat", "facts", "expected"),
    [
        (SimpleNamespace(), SimpleNamespace(), False),
        (SimpleNamespace(), SimpleNamespace(st_reparse_tag=0xA0000003), False),
        (SimpleNamespace(IO_REPARSE_TAG_MOUNT_POINT=0xA0000003), SimpleNamespace(), False),
        (SimpleNamespace(IO_REPARSE_TAG_MOUNT_POINT=0xA0000003),
         SimpleNamespace(st_reparse_tag=0xA0000003), True),
        (SimpleNamespace(IO_REPARSE_TAG_MOUNT_POINT=0xA0000003),
         SimpleNamespace(st_reparse_tag=0x8000001B), False),
    ],
    ids=["linux", "missing-constant", "missing-path-tag", "windows-junction", "other-reparse-tag"],
)
def test_is_link_reparse_tags(monkeypatch, platform_stat, facts, expected):
    monkeypatch.setattr(paths, "stat", platform_stat)
    path = Mock(spec=Path)
    path.is_symlink.return_value = False
    path.lstat.return_value = facts

    assert paths.is_link(path) is expected


def test_is_link_preserves_symlink_detection(monkeypatch):
    monkeypatch.setattr(paths, "stat", SimpleNamespace())
    path = Mock(spec=Path)
    path.is_symlink.return_value = True

    assert paths.is_link(path)
    path.lstat.assert_not_called()


def test_is_link_rejects_missing_path(tmp_path):
    assert not paths.is_link(tmp_path / "missing")

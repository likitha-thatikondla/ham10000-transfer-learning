
import random

import numpy as np
import pytest
import torch

from PIL import Image
from torch.utils.data import TensorDataset

from htl.data.transforms import (
    get_train_transform,
    get_eval_transform,
)

from htl.data.loader import (
    create_dataloader,
    create_generator,
    seed_worker,
)

from htl.data.normalization import normalize_batch


# ============================================================
# TRANSFORMS
# ============================================================

def test_train_transform_output_shape_and_dtype():
    transform = get_train_transform()

    image = Image.new(
        "RGB",
        (300, 200),
        color=(120, 100, 80),
    )

    result = transform(image)

    assert result.shape == (3, 224, 224)
    assert result.dtype == torch.uint8


def test_eval_transform_output_shape_and_dtype():
    transform = get_eval_transform()

    image = Image.new(
        "RGB",
        (224, 224),
        color=(120, 100, 80),
    )

    result = transform(image)

    assert result.shape == (3, 224, 224)
    assert result.dtype == torch.uint8


def test_eval_transform_is_deterministic():
    transform = get_eval_transform()

    image = Image.new(
        "RGB",
        (224, 224),
        color=(100, 120, 140),
    )

    first = transform(image)
    second = transform(image)

    assert torch.equal(first, second)


# ============================================================
# NORMALIZATION
# ============================================================

def test_normalization_output_shape_and_dtype():
    images = torch.full(
        (4, 3, 224, 224),
        128,
        dtype=torch.uint8,
    )

    result = normalize_batch(images)

    assert result.shape == (4, 3, 224, 224)
    assert result.dtype == torch.float32


def test_normalization_output_is_finite():
    images = torch.randint(
        0,
        256,
        (4, 3, 224, 224),
        dtype=torch.uint8,
    )

    result = normalize_batch(images)

    assert torch.isfinite(result).all()


def test_normalization_matches_imagenet_formula():
    images = torch.full(
        (1, 3, 224, 224),
        128,
        dtype=torch.uint8,
    )

    result = normalize_batch(images)

    pixel_value = 128.0 / 255.0

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(1, 3, 1, 1)

    expected = (pixel_value - mean) / std

    assert torch.allclose(
        result,
        expected.expand_as(result),
        atol=1e-6,
    )


def test_normalization_rejects_wrong_dtype():
    images = torch.rand(
        (2, 3, 224, 224),
        dtype=torch.float32,
    )

    with pytest.raises(TypeError, match="torch.uint8"):
        normalize_batch(images)


def test_normalization_rejects_wrong_shape():
    images = torch.zeros(
        (2, 1, 224, 224),
        dtype=torch.uint8,
    )

    with pytest.raises(ValueError):
        normalize_batch(images)


def test_normalization_rejects_empty_batch():
    images = torch.empty(
        (0, 3, 224, 224),
        dtype=torch.uint8,
    )

    with pytest.raises(ValueError, match="empty"):
        normalize_batch(images)


# ============================================================
# DATALOADER
# ============================================================

@pytest.fixture
def sample_tensor_dataset():
    images = torch.arange(40).reshape(20, 2)

    labels = torch.arange(20)

    return TensorDataset(images, labels)


def collect_label_order(loader):
    """Collect sample order from a DataLoader."""

    return torch.cat([
        labels for _, labels in loader
    ]).tolist()


def test_training_loader_shuffles_data(sample_tensor_dataset):
    loader = create_dataloader(
        dataset=sample_tensor_dataset,
        split="train",
        batch_size=4,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )

    order = collect_label_order(loader)

    assert sorted(order) == list(range(20))
    assert order != list(range(20))


@pytest.mark.parametrize(
    "split",
    ["validation", "test"],
)
def test_evaluation_loader_preserves_order(
    sample_tensor_dataset,
    split,
):
    loader = create_dataloader(
        dataset=sample_tensor_dataset,
        split=split,
        batch_size=4,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )

    order = collect_label_order(loader)

    assert order == list(range(20))


def test_dataloader_reproducible_with_same_seed(
    sample_tensor_dataset,
):
    loader_one = create_dataloader(
        dataset=sample_tensor_dataset,
        split="train",
        batch_size=4,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )

    loader_two = create_dataloader(
        dataset=sample_tensor_dataset,
        split="train",
        batch_size=4,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )

    order_one = collect_label_order(loader_one)
    order_two = collect_label_order(loader_two)

    assert order_one == order_two


def test_different_seeds_produce_different_order(
    sample_tensor_dataset,
):
    loader_one = create_dataloader(
        dataset=sample_tensor_dataset,
        split="train",
        batch_size=4,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )

    loader_two = create_dataloader(
        dataset=sample_tensor_dataset,
        split="train",
        batch_size=4,
        num_workers=0,
        seed=43,
        pin_memory=False,
    )

    assert (
        collect_label_order(loader_one)
        != collect_label_order(loader_two)
    )


def test_invalid_batch_size_rejected(sample_tensor_dataset):
    with pytest.raises(ValueError, match="batch_size"):
        create_dataloader(
            dataset=sample_tensor_dataset,
            split="train",
            batch_size=0,
        )


def test_invalid_worker_count_rejected(sample_tensor_dataset):
    with pytest.raises(ValueError, match="num_workers"):
        create_dataloader(
            dataset=sample_tensor_dataset,
            split="train",
            num_workers=-1,
        )


def test_dataset_split_mismatch_rejected():
    class SplitDataset:
        split = "validation"

    with pytest.raises(ValueError, match="Dataset split"):
        create_dataloader(
            dataset=SplitDataset(),
            split="train",
        )


# ============================================================
# RANDOM SEEDING
# ============================================================

def test_create_generator_is_reproducible():
    generator_one = create_generator(seed=42)
    generator_two = create_generator(seed=42)

    values_one = torch.rand(
        10,
        generator=generator_one,
    )

    values_two = torch.rand(
        10,
        generator=generator_two,
    )

    assert torch.equal(values_one, values_two)


def test_worker_seeding_is_reproducible(monkeypatch):
    monkeypatch.setattr(
        torch,
        "initial_seed",
        lambda: 12345,
    )

    seed_worker(0)

    python_value_one = random.random()
    numpy_value_one = np.random.random()

    seed_worker(0)

    python_value_two = random.random()
    numpy_value_two = np.random.random()

    assert python_value_one == python_value_two
    assert numpy_value_one == numpy_value_two


def test_negative_generator_seed_rejected():
    with pytest.raises(ValueError, match="Seed"):
        create_generator(seed=-1)

@pytest.mark.parametrize(
    "split, expected_drop_last, expected_batches",
    [
        ("train", True, 2),
        ("validation", False, 3),
        ("test", False, 3),
    ],
)
def test_dataloader_drop_last_policy(
    split,
    expected_drop_last,
    expected_batches,
):
    dataset = TensorDataset(
        torch.arange(10).reshape(10, 1),
        torch.arange(10),
    )

    loader = create_dataloader(
        dataset=dataset,
        split=split,
        batch_size=4,
        num_workers=0,
        seed=42,
        pin_memory=False,
    )

    assert loader.drop_last is expected_drop_last
    assert len(loader) == expected_batches

    total_samples = sum(
        labels.size(0)
        for _, labels in loader
    )

    if split == "train":
        assert total_samples == 8
    else:
        assert total_samples == 10

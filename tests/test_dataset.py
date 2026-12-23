
import pickle

import numpy as np
import pandas as pd
import pytest
import torch

from htl.data.dataset import HAM10000Dataset
from htl.data.loader import create_dataloader
from htl.data.test_access import _issue_test_permit
from htl.train.identity import ARTIFACT_IDENTITIES, build_checkpoint_config
from htl.utils.constants import CLASS_NAMES, CLASS_TO_IDX
from htl.utils.hashing import sha256_file


@pytest.fixture
def synthetic_dataset(tmp_path):
    """Create a small synthetic HAM10000 cache and manifest."""

    records = []

    for index, class_name in enumerate(CLASS_NAMES):
        records.append({
            "image_id": f"ISIC_TEST_{index:04d}",
            "dx": class_name,
            "label": CLASS_TO_IDX[class_name],
            "split": "train",
        })

    records.extend([
        {
            "image_id": "ISIC_VALIDATION",
            "dx": CLASS_NAMES[0],
            "label": CLASS_TO_IDX[CLASS_NAMES[0]],
            "split": "validation",
        },
        {
            "image_id": "ISIC_TEST_SPLIT",
            "dx": CLASS_NAMES[1],
            "label": CLASS_TO_IDX[CLASS_NAMES[1]],
            "split": "test",
        },
    ])

    manifest = pd.DataFrame(records)

    manifest_path = tmp_path / "split_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    index = pd.DataFrame({
        "row": np.arange(len(records)),
        "image_id": manifest["image_id"],
    })

    index_path = tmp_path / "cache_index.csv"
    index.to_csv(index_path, index=False)

    cache = np.zeros(
        (len(records), 224, 224, 3),
        dtype=np.uint8,
    )

    for row in range(len(records)):
        cache[row, :, :, :] = row * 20

    cache_path = tmp_path / "cache_224.npy"
    np.save(cache_path, cache)

    return {
        "cache_path": cache_path,
        "index_path": index_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "index": index,
        "cache": cache,
        "tmp_path": tmp_path,
    }


def create_dataset(data, split="train"):
    """Create a Dataset using the synthetic fixture."""

    permit = (_issue_test_permit(data["manifest_path"], data["index_path"], data["cache_path"])
              if split == "test" else None)
    return HAM10000Dataset(
        cache_path=data["cache_path"],
        index_path=data["index_path"],
        manifest_path=data["manifest_path"],
        split=split,
        test_permit=permit,
    )


def test_dataset_length_matches_split(synthetic_dataset):
    dataset = create_dataset(synthetic_dataset, "train")

    assert len(dataset) == len(CLASS_NAMES)


def test_spawn_serialization_reopens_cache_and_keeps_transform(synthetic_dataset):
    dataset = create_dataset(synthetic_dataset)
    serialized = pickle.dumps(dataset)
    assert len(serialized) < dataset.cache.nbytes
    worker_copy = pickle.loads(serialized)
    assert isinstance(worker_copy.cache, np.memmap)
    assert not worker_copy.cache.flags.writeable
    image, label = worker_copy[1]
    assert image.shape == (3, 224, 224)
    assert label == 1


@pytest.mark.parametrize("changed", ["split_sha256", "index_sha256"])
def test_production_identity_binds_active_manifest_and_index(synthetic_dataset, changed):
    metadata = dict.fromkeys(ARTIFACT_IDENTITIES, "a" * 64)
    metadata.update(
        seed=42,
        split_sha256=sha256_file(synthetic_dataset["manifest_path"]),
        index_sha256=sha256_file(synthetic_dataset["index_path"]),
        cache_sha256=sha256_file(synthetic_dataset["cache_path"]),
    )
    model = torch.nn.Linear(3, 7)
    optimizer = torch.optim.AdamW(model.parameters())
    train = create_dataloader(create_dataset(synthetic_dataset), "train", batch_size=2)
    val = create_dataloader(create_dataset(synthetic_dataset, "validation"), "validation")
    inputs = {
        "architecture": "resnet50", "strategy": "FE", "epochs": 1,
        "device": torch.device("cpu"), "amp_enabled": False, "class_weights": torch.ones(7),
        "normalization": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)), "max_grad_norm": 1.0,
    }
    config = build_checkpoint_config(metadata, model, optimizer, train, val, **inputs)
    assert config["run_config"]["kind"] == "production"
    assert config["validation_loader"]["batch_size"] == 128
    assert config["train_loader"]["persistent_workers"]
    metadata[changed] = "b" * 64
    with pytest.raises(ValueError, match=f"{changed} does not match"):
        build_checkpoint_config(metadata, model, optimizer, train, val, **inputs)


def test_dataset_returns_uint8_image(synthetic_dataset):
    dataset = create_dataset(synthetic_dataset, "train")

    image, label = dataset[0]

    assert image.dtype == torch.uint8
    assert image.shape == (3, 224, 224)


def test_dataset_returns_valid_integer_label(synthetic_dataset):
    dataset = create_dataset(synthetic_dataset, "train")

    for index in range(len(dataset)):
        image, label = dataset[index]

        assert isinstance(label, torch.Tensor)
        assert label.dtype == torch.long
        assert 0 <= label.item() < len(CLASS_NAMES)


def test_dataset_labels_match_class_mapping(synthetic_dataset):
    dataset = create_dataset(synthetic_dataset, "train")

    for index, class_name in enumerate(CLASS_NAMES):
        _, label = dataset[index]

        assert label.item() == CLASS_TO_IDX[class_name]


@pytest.mark.parametrize(
    "split",
    ["train", "validation", "test"],
)
def test_dataset_selects_correct_split(
    synthetic_dataset,
    split,
):
    dataset = create_dataset(synthetic_dataset, split)

    assert (dataset.records["split"] == split).all()


def test_validation_transform_has_no_random_augmentation(
    synthetic_dataset,
):
    dataset = create_dataset(
        synthetic_dataset,
        "validation",
    )

    assert len(dataset) == 1

    image, label = dataset[0]

    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.uint8


def test_test_transform_has_no_random_augmentation(
    synthetic_dataset,
):
    dataset = create_dataset(
        synthetic_dataset,
        "test",
    )

    assert len(dataset) == 1

    image, label = dataset[0]

    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.uint8


def test_duplicate_cache_rows_rejected(synthetic_dataset):
    index = synthetic_dataset["index"].copy()

    index.loc[1, "row"] = index.loc[0, "row"]

    index.to_csv(
        synthetic_dataset["index_path"],
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Multiple image IDs point to the same cache row",
    ):
        create_dataset(synthetic_dataset)


def test_non_contiguous_cache_rows_rejected(synthetic_dataset):
    index = synthetic_dataset["index"].copy()

    index.loc[0, "row"] = 100

    index.to_csv(
        synthetic_dataset["index_path"],
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="contiguous range",
    ):
        create_dataset(synthetic_dataset)


def test_duplicate_manifest_image_ids_rejected(synthetic_dataset):
    manifest = synthetic_dataset["manifest"].copy()

    manifest.loc[1, "image_id"] = manifest.loc[0, "image_id"]

    manifest.to_csv(
        synthetic_dataset["manifest_path"],
        index=False,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate image IDs in manifest",
    ):
        create_dataset(synthetic_dataset)


def test_unknown_split_rejected(synthetic_dataset):
    with pytest.raises(ValueError, match="Invalid split"):
        create_dataset(synthetic_dataset, "invalid")


def test_missing_cache_file_rejected(synthetic_dataset):
    with pytest.raises(FileNotFoundError):
        HAM10000Dataset(
            cache_path=synthetic_dataset["tmp_path"] / "missing.npy",
            index_path=synthetic_dataset["index_path"],
            manifest_path=synthetic_dataset["manifest_path"],
            split="train",
        )


def test_invalid_cache_dtype_rejected(synthetic_dataset):
    cache = np.zeros(
        (len(synthetic_dataset["manifest"]), 224, 224, 3),
        dtype=np.float32,
    )

    np.save(
        synthetic_dataset["cache_path"],
        cache,
    )

    with pytest.raises(ValueError, match="Expected uint8 cache"):
        create_dataset(synthetic_dataset)

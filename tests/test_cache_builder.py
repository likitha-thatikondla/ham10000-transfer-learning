
import hashlib

import numpy as np
import pandas as pd
import pytest

from PIL import Image

from htl.data.cache_builder import (
    build_image_cache,
    build_image_lookup,
)


@pytest.fixture
def image_dataset(tmp_path):
    """Create a small synthetic image dataset."""

    image_dir = tmp_path / "images"
    image_dir.mkdir()

    records = []

    for index in range(4):
        image_id = f"ISIC_TEST_{index:04d}"

        # Create RGB images with distinct pixel values.
        image = Image.new(
            "RGB",
            (600, 450),
            color=(
                index * 40,
                index * 30,
                index * 20,
            ),
        )

        image.save(image_dir / f"{image_id}.jpg")

        records.append({
            "image_id": image_id,
            "lesion_id": f"LESION_{index}",
            "dx": "nv",
        })

    metadata = pd.DataFrame(records)

    manifest_path = tmp_path / "manifest.csv"
    metadata.to_csv(manifest_path, index=False)

    return {
        "image_dir": image_dir,
        "manifest_path": manifest_path,
        "metadata": metadata,
        "tmp_path": tmp_path,
    }


# ============================================================
# 1. IMAGE LOOKUP
# ============================================================

def test_image_lookup_finds_all_images(image_dataset):
    """Every image file must be found by its image ID."""

    lookup = build_image_lookup([
        image_dataset["image_dir"]
    ])

    assert len(lookup) == 4

    for image_id in image_dataset["metadata"]["image_id"]:
        assert image_id in lookup


def test_duplicate_image_ids_in_directories_rejected(
    image_dataset,
    tmp_path,
):
    """Duplicate image IDs across directories must be rejected."""

    second_dir = tmp_path / "second_images"
    second_dir.mkdir()

    duplicate_image = Image.new(
        "RGB",
        (600, 450),
        color=(100, 100, 100),
    )

    duplicate_image.save(
        second_dir / "ISIC_TEST_0000.jpg"
    )

    with pytest.raises(
        ValueError,
        match="Duplicate image ID",
    ):
        build_image_lookup([
            image_dataset["image_dir"],
            second_dir,
        ])


def test_missing_image_directory_rejected(tmp_path):
    """A nonexistent image directory must raise FileNotFoundError."""

    with pytest.raises(FileNotFoundError):
        build_image_lookup([
            tmp_path / "missing_directory"
        ])


# ============================================================
# 2. CACHE CREATION
# ============================================================

def test_cache_shape_and_dtype(image_dataset):
    """Cache must have the correct dimensions and uint8 dtype."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    cache = np.load(cache_path)

    assert cache.shape == (4, 32, 32, 3)
    assert cache.dtype == np.uint8


def test_cache_rgb_channels(image_dataset):
    """Cached images must contain three RGB channels."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    cache = np.load(cache_path)

    assert cache.shape[-1] == 3


def test_manifest_order_preserved(image_dataset):
    """Cache index order must match the input manifest order."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    index = pd.read_csv(index_path)

    expected_order = image_dataset["metadata"]["image_id"].tolist()

    assert index["image_id"].tolist() == expected_order
    assert index["row"].tolist() == [0, 1, 2, 3]


def test_index_csv_schema(image_dataset):
    """Index CSV must follow the TRD schema."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    index = pd.read_csv(index_path)

    assert list(index.columns) == [
        "row",
        "image_id",
        "orig_width",
        "orig_height",
    ]


def test_original_dimensions_recorded(image_dataset):
    """Original image dimensions must be preserved in the index."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    index = pd.read_csv(index_path)

    assert (index["orig_width"] == 600).all()
    assert (index["orig_height"] == 450).all()


# ============================================================
# 3. RESIZING AND PIXEL VALIDATION
# ============================================================

def test_resize_matches_pil_lanczos(image_dataset):
    """Cached pixels must match PIL Lanczos resizing."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    cache = np.load(cache_path)

    first_image_path = (
        image_dataset["image_dir"] / "ISIC_TEST_0000.jpg"
    )

    with Image.open(first_image_path) as image:
        expected = np.asarray(
            image.convert("RGB").resize(
                (32, 32),
                resample=Image.Resampling.LANCZOS,
            ),
            dtype=np.uint8,
        )

    np.testing.assert_array_equal(cache[0], expected)


def test_unexpected_original_dimensions_rejected(
    image_dataset,
):
    """Unexpected source dimensions must not be silently resized."""

    image_path = (
        image_dataset["image_dir"] / "ISIC_TEST_0000.jpg"
    )

    Image.new(
        "RGB",
        (500, 400),
        color=(10, 20, 30),
    ).save(image_path)

    with pytest.raises(
        ValueError,
        match="Unexpected dimensions",
    ):
        build_image_cache(
            manifest_path=image_dataset["manifest_path"],
            image_directories=[image_dataset["image_dir"]],
            output_path=image_dataset["tmp_path"] / "cache.npy",
            index_output_path=image_dataset["tmp_path"] / "index.csv",
            resolution=32,
        )


# ============================================================
# 4. INPUT VALIDATION
# ============================================================

def test_missing_manifest_rejected(tmp_path):
    """A nonexistent manifest must raise FileNotFoundError."""

    with pytest.raises(FileNotFoundError):
        build_image_cache(
            manifest_path=tmp_path / "missing.csv",
            image_directories=[],
            output_path=tmp_path / "cache.npy",
            index_output_path=tmp_path / "index.csv",
        )


def test_missing_image_rejected(image_dataset):
    """An image referenced by the manifest must exist."""

    metadata = image_dataset["metadata"].copy()
    metadata.loc[0, "image_id"] = "ISIC_MISSING"

    manifest_path = image_dataset["tmp_path"] / "missing_image.csv"
    metadata.to_csv(manifest_path, index=False)

    with pytest.raises(
        FileNotFoundError,
        match="manifest images are missing",
    ):
        build_image_cache(
            manifest_path=manifest_path,
            image_directories=[image_dataset["image_dir"]],
            output_path=image_dataset["tmp_path"] / "cache.npy",
            index_output_path=image_dataset["tmp_path"] / "index.csv",
            resolution=32,
        )


def test_duplicate_manifest_image_ids_rejected(image_dataset):
    """Duplicate IDs in the manifest must be rejected."""

    metadata = pd.concat(
        [
            image_dataset["metadata"],
            image_dataset["metadata"].iloc[[0]],
        ],
        ignore_index=True,
    )

    manifest_path = image_dataset["tmp_path"] / "duplicate.csv"
    metadata.to_csv(manifest_path, index=False)

    with pytest.raises(
        ValueError,
        match="duplicate image IDs",
    ):
        build_image_cache(
            manifest_path=manifest_path,
            image_directories=[image_dataset["image_dir"]],
            output_path=image_dataset["tmp_path"] / "cache.npy",
            index_output_path=image_dataset["tmp_path"] / "index.csv",
            resolution=32,
        )


def test_missing_image_id_rejected(image_dataset):
    """Missing image IDs in the manifest must be rejected."""

    metadata = image_dataset["metadata"].copy()
    metadata.loc[0, "image_id"] = None

    manifest_path = image_dataset["tmp_path"] / "null_id.csv"
    metadata.to_csv(manifest_path, index=False)

    with pytest.raises(
        ValueError,
        match="missing image IDs",
    ):
        build_image_cache(
            manifest_path=manifest_path,
            image_directories=[image_dataset["image_dir"]],
            output_path=image_dataset["tmp_path"] / "cache.npy",
            index_output_path=image_dataset["tmp_path"] / "index.csv",
            resolution=32,
        )


def test_empty_manifest_rejected(tmp_path):
    """An empty manifest must be rejected."""

    manifest_path = tmp_path / "empty.csv"

    pd.DataFrame(
        columns=["image_id"]
    ).to_csv(manifest_path, index=False)

    image_dir = tmp_path / "images"
    image_dir.mkdir()

    with pytest.raises(
        ValueError,
        match="Manifest is empty",
    ):
        build_image_cache(
            manifest_path=manifest_path,
            image_directories=[image_dir],
            output_path=tmp_path / "cache.npy",
            index_output_path=tmp_path / "index.csv",
        )


def test_invalid_resolution_rejected(image_dataset):
    """Resolution must be a positive integer."""

    with pytest.raises(
        ValueError,
        match="Resolution must be positive",
    ):
        build_image_cache(
            manifest_path=image_dataset["manifest_path"],
            image_directories=[image_dataset["image_dir"]],
            output_path=image_dataset["tmp_path"] / "cache.npy",
            index_output_path=image_dataset["tmp_path"] / "index.csv",
            resolution=0,
        )


# ============================================================
# 5. HASH VERIFICATION
# ============================================================

def test_cache_sha256_matches_file(image_dataset):
    """Returned cache hash must match the actual cache file."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    result = build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    actual_hash = hashlib.sha256(
        cache_path.read_bytes()
    ).hexdigest()

    assert result["cache_sha256"] == actual_hash


def test_index_sha256_matches_file(image_dataset):
    """Returned index hash must match the actual index CSV."""

    cache_path = image_dataset["tmp_path"] / "cache.npy"
    index_path = image_dataset["tmp_path"] / "index.csv"

    result = build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=cache_path,
        index_output_path=index_path,
        resolution=32,
    )

    actual_hash = hashlib.sha256(
        index_path.read_bytes()
    ).hexdigest()

    assert result["index_sha256"] == actual_hash
def test_cache_rebuild_is_deterministic(image_dataset):
    """Two builds from identical inputs must produce identical hashes."""

    first_result = build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=image_dataset["tmp_path"] / "cache_first.npy",
        index_output_path=image_dataset["tmp_path"] / "index_first.csv",
        resolution=32,
    )

    second_result = build_image_cache(
        manifest_path=image_dataset["manifest_path"],
        image_directories=[image_dataset["image_dir"]],
        output_path=image_dataset["tmp_path"] / "cache_second.npy",
        index_output_path=image_dataset["tmp_path"] / "index_second.csv",
        resolution=32,
    )

    assert first_result["cache_sha256"] == second_result["cache_sha256"]
    assert first_result["index_sha256"] == second_result["index_sha256"]
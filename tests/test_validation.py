
import shutil

import pandas as pd
import pytest
from PIL import Image

from htl.data.validation import validate_dataset


def create_image(path, size=(600, 450), mode="RGB"):
    """Create a small synthetic JPEG for testing."""
    image = Image.new(mode, size, color=100)
    image.save(path, format="JPEG")
    image.close()


def create_metadata(image_ids, lesion_ids=None, diagnoses=None):
    """Create metadata rows for synthetic images."""
    count = len(image_ids)

    if lesion_ids is None:
        lesion_ids = [f"HAM_{i:07d}" for i in range(count)]

    if diagnoses is None:
        diagnoses = ["nv"] * count

    return pd.DataFrame({
        "image_id": image_ids,
        "lesion_id": lesion_ids,
        "dx": diagnoses,
    })


def run_validation(metadata, image_dir):
    return validate_dataset(metadata, [image_dir])


def test_valid_synthetic_dataset(tmp_path):
    """Readable RGB images should be recognised correctly."""
    create_image(tmp_path / "ISIC_001.jpg")
    create_image(tmp_path / "ISIC_002.jpg")

    metadata = create_metadata([
        "ISIC_001",
        "ISIC_002",
    ])

    result = run_validation(metadata, tmp_path)

    assert result["counts"]["readable_images"] == 2
    assert result["checks"]["all_images_rgb"] is True
    assert result["checks"]["expected_dimensions"] is True


def test_missing_image_detected(tmp_path):
    """Metadata referencing an absent image must be reported."""
    metadata = create_metadata(["ISIC_MISSING"])

    result = run_validation(metadata, tmp_path)

    assert result["checks"]["no_missing_images"] is False
    assert result["missing_images"] == ["ISIC_MISSING"]


def test_extra_image_detected(tmp_path):
    """An image without a metadata record must be reported."""
    create_image(tmp_path / "ISIC_EXTRA.jpg")

    metadata = create_metadata([])

    result = run_validation(metadata, tmp_path)

    assert result["checks"]["no_extra_images"] is False
    assert result["extra_images"] == ["ISIC_EXTRA"]


def test_corrupt_image_detected(tmp_path):
    """An unreadable JPEG must be reported as corrupt."""
    (tmp_path / "ISIC_CORRUPT.jpg").write_bytes(
        b"this is not a valid image"
    )

    metadata = create_metadata(["ISIC_CORRUPT"])

    result = run_validation(metadata, tmp_path)

    assert result["counts"]["corrupt_images"] == 1
    assert result["checks"]["readable_images"] is False


def test_non_rgb_image_detected(tmp_path):
    """A grayscale image must fail the RGB check."""
    create_image(
        tmp_path / "ISIC_GRAY.jpg",
        mode="L",
    )

    metadata = create_metadata(["ISIC_GRAY"])

    result = run_validation(metadata, tmp_path)

    assert result["checks"]["all_images_rgb"] is False
    assert "ISIC_GRAY" in result["image_properties"]["non_rgb_images"]


def test_unexpected_dimensions_detected(tmp_path):
    """An image with unexpected dimensions must be reported."""
    create_image(
        tmp_path / "ISIC_SMALL.jpg",
        size=(300, 200),
    )

    metadata = create_metadata(["ISIC_SMALL"])

    result = run_validation(metadata, tmp_path)

    assert result["checks"]["expected_dimensions"] is False
    assert len(result["image_properties"]["unexpected_dimensions"]) == 1


def test_inconsistent_lesion_diagnosis_detected(tmp_path):
    """One lesion must not have multiple diagnosis labels."""
    create_image(tmp_path / "ISIC_001.jpg")
    create_image(tmp_path / "ISIC_002.jpg")

    metadata = create_metadata(
        image_ids=["ISIC_001", "ISIC_002"],
        lesion_ids=["HAM_SHARED", "HAM_SHARED"],
        diagnoses=["nv", "mel"],
    )

    result = run_validation(metadata, tmp_path)

    assert result["checks"]["no_inconsistent_lesions"] is False
    assert result["inconsistent_lesions"] == ["HAM_SHARED"]


def test_cross_lesion_exact_duplicate_detected(tmp_path):
    """Identical image bytes belonging to different lesions must be detected."""
    first = tmp_path / "ISIC_001.jpg"
    second = tmp_path / "ISIC_002.jpg"

    create_image(first)
    shutil.copyfile(first, second)

    metadata = create_metadata(
        image_ids=["ISIC_001", "ISIC_002"],
        lesion_ids=["HAM_0000001", "HAM_0000002"],
        diagnoses=["nv", "nv"],
    )

    result = run_validation(metadata, tmp_path)

    assert len(result["exact_duplicate_groups"]) == 1
    assert len(result["cross_lesion_duplicate_groups"]) == 1
    assert result["checks"]["no_cross_lesion_duplicates"] is False


def test_same_lesion_exact_duplicate_reported(tmp_path):
    """Duplicates within one lesion must be reported without cross-lesion failure."""
    first = tmp_path / "ISIC_001.jpg"
    second = tmp_path / "ISIC_002.jpg"

    create_image(first)
    shutil.copyfile(first, second)

    metadata = create_metadata(
        image_ids=["ISIC_001", "ISIC_002"],
        lesion_ids=["HAM_SHARED", "HAM_SHARED"],
        diagnoses=["nv", "nv"],
    )

    result = run_validation(metadata, tmp_path)

    assert len(result["exact_duplicate_groups"]) == 1
    assert len(result["cross_lesion_duplicate_groups"]) == 0
    assert result["checks"]["no_cross_lesion_duplicates"] is True

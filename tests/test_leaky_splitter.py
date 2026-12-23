
import hashlib

import pandas as pd
import pytest

from htl.data.leaky_splitter import create_leaky_demo_manifest


# ============================================================
# FIXTURE
# ============================================================

@pytest.fixture
def synthetic_metadata():
    """
    Seven classes, 70 lesions per class, two images per lesion.
    Total: 980 images.
    """

    rows = []

    classes = [
        "akiec",
        "bcc",
        "bkl",
        "df",
        "mel",
        "nv",
        "vasc",
    ]

    for class_name in classes:
        for lesion_num in range(70):
            lesion_id = f"HAM_{class_name}_{lesion_num:04d}"

            for image_num in range(2):
                image_id = (
                    f"ISIC_{class_name}_{lesion_num:04d}_{image_num}"
                )

                rows.append({
                    "image_id": image_id,
                    "lesion_id": lesion_id,
                    "dx": class_name,
                })

    return pd.DataFrame(rows)


# ============================================================
# 1. ASSIGNMENT COMPLETENESS
# ============================================================

def test_assignment_completeness(
    synthetic_metadata,
    tmp_path,
):
    """Every input image must appear exactly once."""

    output = tmp_path / "leaky_split.csv"

    create_leaky_demo_manifest(
        synthetic_metadata,
        output,
    )

    manifest = pd.read_csv(output)

    assert len(manifest) == len(synthetic_metadata)
    assert manifest["image_id"].is_unique

    assert set(manifest["image_id"]) == set(
        synthetic_metadata["image_id"]
    )


# ============================================================
# 2. MANIFEST SCHEMA
# ============================================================

def test_manifest_schema(
    synthetic_metadata,
    tmp_path,
):
    """Verify the expected manifest columns."""

    output = tmp_path / "leaky_split.csv"

    create_leaky_demo_manifest(
        synthetic_metadata,
        output,
    )

    manifest = pd.read_csv(output)

    expected_columns = {
        "image_id",
        "lesion_id",
        "dx",
        "label",
        "split",
    }

    assert set(manifest.columns) == expected_columns


# ============================================================
# 3. SPLIT NAMES
# ============================================================

def test_all_three_splits_present(
    synthetic_metadata,
    tmp_path,
):
    """Train, validation and test must all be present."""

    output = tmp_path / "leaky_split.csv"

    create_leaky_demo_manifest(
        synthetic_metadata,
        output,
    )

    manifest = pd.read_csv(output)

    assert set(manifest["split"].unique()) == {
        "train",
        "validation",
        "test",
    }


# ============================================================
# 4. SPLIT PROPORTIONS
# ============================================================

def test_split_proportions(
    synthetic_metadata,
    tmp_path,
):
    """Verify the approximate 70/15/15 allocation."""

    output = tmp_path / "leaky_split.csv"

    create_leaky_demo_manifest(
        synthetic_metadata,
        output,
    )

    manifest = pd.read_csv(output)

    counts = manifest["split"].value_counts()
    total = len(manifest)

    train_share = counts["train"] / total
    validation_share = counts["validation"] / total
    test_share = counts["test"] / total

    assert train_share == pytest.approx(0.70, abs=0.02)
    assert validation_share == pytest.approx(0.15, abs=0.02)
    assert test_share == pytest.approx(0.15, abs=0.02)


# ============================================================
# 5. STRATIFICATION
# ============================================================

def test_all_classes_present_in_each_split(
    synthetic_metadata,
    tmp_path,
):
    """Every split must contain all seven diagnosis classes."""

    output = tmp_path / "leaky_split.csv"

    create_leaky_demo_manifest(
        synthetic_metadata,
        output,
    )

    manifest = pd.read_csv(output)

    expected_classes = set(synthetic_metadata["dx"].unique())

    for split_name in ("train", "validation", "test"):
        actual_classes = set(
            manifest.loc[
                manifest["split"] == split_name,
                "dx",
            ].unique()
        )

        assert actual_classes == expected_classes


def test_class_distribution_is_stratified(
    synthetic_metadata,
    tmp_path,
):
    """Class proportions should remain close across splits."""

    output = tmp_path / "leaky_split.csv"

    create_leaky_demo_manifest(
        synthetic_metadata,
        output,
    )

    manifest = pd.read_csv(output)

    for split_name in ("train", "validation", "test"):
        split_data = manifest[
            manifest["split"] == split_name
        ]

        proportions = split_data["dx"].value_counts(
            normalize=True
        )

        for class_name in synthetic_metadata["dx"].unique():
            assert proportions[class_name] == pytest.approx(
                1 / 7,
                abs=0.03,
            )


# ============================================================
# 6. DETERMINISM
# ============================================================

def test_deterministic_manifest_hash(
    synthetic_metadata,
    tmp_path,
):
    """Same metadata and seed must produce the same manifest."""

    path_one = tmp_path / "split_one.csv"
    path_two = tmp_path / "split_two.csv"

    result_one = create_leaky_demo_manifest(
        synthetic_metadata,
        path_one,
        random_seed=42,
    )

    result_two = create_leaky_demo_manifest(
        synthetic_metadata,
        path_two,
        random_seed=42,
    )

    hash_one = hashlib.sha256(
        path_one.read_bytes()
    ).hexdigest()

    hash_two = hashlib.sha256(
        path_two.read_bytes()
    ).hexdigest()

    assert hash_one == hash_two

    assert result_one["manifest_sha256"] == hash_one
    assert result_two["manifest_sha256"] == hash_two


# ============================================================
# 7. SEED RECORDING
# ============================================================

def test_seed_is_recorded(
    synthetic_metadata,
    tmp_path,
):
    """The output summary must record the selected random seed."""

    output = tmp_path / "leaky_split.csv"

    result = create_leaky_demo_manifest(
        synthetic_metadata,
        output,
        random_seed=42,
    )

    assert result["seed"] == 42


# ============================================================
# 8. LESION OVERLAP
# ============================================================

def test_leakage_demo_has_lesion_overlap(
    synthetic_metadata,
    tmp_path,
):
    """
    Image-level splitting should permit the same lesion
    to occur in multiple splits.
    """

    output = tmp_path / "leaky_split.csv"

    result = create_leaky_demo_manifest(
        synthetic_metadata,
        output,
        random_seed=42,
    )

    overlap = result["lesion_overlap"]

    assert overlap["train_validation"] > 0
    assert overlap["train_test"] > 0
    assert overlap["validation_test"] > 0


# ============================================================
# 9. INVALID INPUTS
# ============================================================

def test_missing_required_column_rejected(
    synthetic_metadata,
    tmp_path,
):
    """Missing required columns must raise ValueError."""

    metadata = synthetic_metadata.drop(
        columns=["lesion_id"]
    )

    with pytest.raises(
        ValueError,
        match="Missing metadata columns",
    ):
        create_leaky_demo_manifest(
            metadata,
            tmp_path / "leaky_split.csv",
        )


def test_duplicate_image_id_rejected(
    synthetic_metadata,
    tmp_path,
):
    """Duplicate image IDs must be rejected."""

    metadata = pd.concat(
        [
            synthetic_metadata,
            synthetic_metadata.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="Duplicate image_id values found",
    ):
        create_leaky_demo_manifest(
            metadata,
            tmp_path / "leaky_split.csv",
        )


def test_unknown_class_rejected(
    synthetic_metadata,
    tmp_path,
):
    """Unknown diagnosis labels must be rejected."""

    metadata = synthetic_metadata.copy()
    metadata.loc[0, "dx"] = "unknown"

    with pytest.raises(
        ValueError,
        match="Unknown diagnosis labels",
    ):
        create_leaky_demo_manifest(
            metadata,
            tmp_path / "leaky_split.csv",
        )


def test_missing_class_rejected(
    synthetic_metadata,
    tmp_path,
):
    """All seven diagnosis classes must be present."""

    metadata = synthetic_metadata[
        synthetic_metadata["dx"] != "vasc"
    ].copy()

    with pytest.raises(
        ValueError,
        match="All seven HAM10000 classes must be present",
    ):
        create_leaky_demo_manifest(
            metadata,
            tmp_path / "leaky_split.csv",
        )


def test_empty_metadata_rejected(tmp_path):
    """An empty DataFrame must be rejected."""

    metadata = pd.DataFrame(
        columns=["image_id", "lesion_id", "dx"]
    )

    with pytest.raises(
        ValueError,
        match="Metadata is empty",
    ):
        create_leaky_demo_manifest(
            metadata,
            tmp_path / "leaky_split.csv",
        )


def test_missing_values_rejected(
    synthetic_metadata,
    tmp_path,
):
    """Missing required values must be rejected."""

    metadata = synthetic_metadata.copy()
    metadata.loc[0, "lesion_id"] = None

    with pytest.raises(
        ValueError,
        match="Missing values found",
    ):
        create_leaky_demo_manifest(
            metadata,
            tmp_path / "leaky_split.csv",
        )

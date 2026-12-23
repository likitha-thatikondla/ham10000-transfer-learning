
import hashlib

import pandas as pd
import pytest

from htl.data.splitter import (
    build_group_ids,
    calculate_class_shares,
    check_class_share_band,
    check_split_sizes,
    create_split_manifest,
)


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def synthetic_metadata():
    """
    Create a balanced synthetic dataset.

    7 classes × 70 lesions × 2 images per lesion
    = 980 images.

    Each lesion has two images.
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


@pytest.fixture
def tmp_path_for_manifest(tmp_path):
    """Temporary output path for split manifests."""
    return tmp_path / "split_manifest.csv"


# ============================================================
# 1. CLASS-SHARE CALCULATION
# ============================================================

def test_class_share_calculation():
    """Verify the fraction of each class assigned to a fold."""

    metadata = pd.DataFrame({
        "dx": ["nv"] * 140 + ["mel"] * 140
    })

    selected_indices = list(range(20))

    shares = calculate_class_shares(
        metadata,
        selected_indices,
    )

    assert shares["nv"] == pytest.approx(20 / 140)
    assert shares["mel"] == pytest.approx(0.0)


# ============================================================
# 2. CLASS-SHARE ACCEPTANCE BAND
# ============================================================

def test_class_share_acceptance_band():
    """Shares inside the 11.8%-16.8% band must be accepted."""

    shares = {
        "akiec": 0.14,
        "bcc": 0.15,
        "bkl": 0.13,
        "df": 0.14,
        "mel": 0.15,
        "nv": 0.14,
        "vasc": 0.13,
    }

    assert check_class_share_band(shares) is True


# ============================================================
# 3. SPLIT-SIZE ACCEPTANCE
# ============================================================

def test_split_size_acceptance():
    """
    Verify that 71.43% train, 14.29% validation,
    and 14.29% test are accepted.
    """

    total = 7000

    fold_indices = [
        list(range(0, 1000)),       # Fold 0: Test
        list(range(1000, 2000)),    # Fold 1: Validation
        list(range(2000, 3000)),    # Fold 2: Train
        list(range(3000, 4000)),    # Fold 3: Train
        list(range(4000, 5000)),    # Fold 4: Train
        list(range(5000, 6000)),    # Fold 5: Train
        list(range(6000, 7000)),    # Fold 6: Train
    ]

    accepted, counts, shares = check_split_sizes(
        fold_indices,
        total,
    )

    assert accepted is True

    assert counts["test"] == 1000
    assert counts["validation"] == 1000
    assert counts["train"] == 5000

    assert shares["test"] == pytest.approx(1000 / 7000)
    assert shares["validation"] == pytest.approx(1000 / 7000)
    assert shares["train"] == pytest.approx(5000 / 7000)


def test_split_size_rejection():
    """Split proportions outside the ±2 pp tolerance must fail."""

    total = 7000

    fold_indices = [
        list(range(0, 800)),          # Fold 0: Test
        list(range(800, 1600)),       # Fold 1: Validation
        list(range(1600, 2680)),      # Fold 2: Train
        list(range(2680, 3760)),      # Fold 3: Train
        list(range(3760, 4840)),      # Fold 4: Train
        list(range(4840, 5920)),      # Fold 5: Train
        list(range(5920, 7000)),      # Fold 6: Train
    ]

    accepted, _, _ = check_split_sizes(
        fold_indices,
        total,
    )

    assert accepted is False


# ============================================================
# 4. GROUP CONSTRUCTION
# ============================================================

def test_same_lesion_gets_same_group(synthetic_metadata):
    """Images belonging to the same lesion must share a group ID."""

    group_ids = build_group_ids(synthetic_metadata)

    first_lesion = synthetic_metadata.iloc[0]["lesion_id"]

    indices = synthetic_metadata.index[
        synthetic_metadata["lesion_id"] == first_lesion
    ].tolist()

    assert group_ids.iloc[indices[0]] == group_ids.iloc[indices[1]]


def test_cross_lesion_duplicate_groups_are_merged(synthetic_metadata):
    """
    Different lesions connected by an exact duplicate group
    must receive the same group ID.
    """

    image_a = synthetic_metadata.iloc[0]["image_id"]
    image_b = synthetic_metadata.iloc[2]["image_id"]

    # Match the exact structure expected by splitter.py.
    duplicate_groups = [
        {
            "images": [
                {"image_id": image_a},
                {"image_id": image_b},
            ]
        }
    ]

    group_ids = build_group_ids(
        synthetic_metadata,
        exact_duplicate_groups=duplicate_groups,
    )

    index_a = synthetic_metadata.index[
        synthetic_metadata["image_id"] == image_a
    ][0]

    index_b = synthetic_metadata.index[
        synthetic_metadata["image_id"] == image_b
    ][0]

    assert group_ids.iloc[index_a] == group_ids.iloc[index_b]


# ============================================================
# 5. GROUP SEPARATION
# ============================================================

def test_split_group_separation(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """No group may appear in more than one split."""

    create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
    )

    manifest = pd.read_csv(tmp_path_for_manifest)

    train_groups = set(
        manifest.loc[
            manifest["split"] == "train",
            "group_id",
        ]
    )

    validation_groups = set(
        manifest.loc[
            manifest["split"] == "validation",
            "group_id",
        ]
    )

    test_groups = set(
        manifest.loc[
            manifest["split"] == "test",
            "group_id",
        ]
    )

    assert train_groups.isdisjoint(validation_groups)
    assert train_groups.isdisjoint(test_groups)
    assert validation_groups.isdisjoint(test_groups)


# ============================================================
# 6. FOLD-TO-SPLIT MAPPING
# ============================================================

def test_fold_to_split_mapping(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Fold 0=test, fold 1=validation, folds 2-6=train."""

    create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
    )

    manifest = pd.read_csv(tmp_path_for_manifest)

    assert set(
        manifest.loc[manifest["fold"] == 0, "split"]
    ) == {"test"}

    assert set(
        manifest.loc[manifest["fold"] == 1, "split"]
    ) == {"validation"}

    for fold in range(2, 7):
        assert set(
            manifest.loc[manifest["fold"] == fold, "split"]
        ) == {"train"}


# ============================================================
# 7. ASSIGNMENT COMPLETENESS
# ============================================================

def test_assignment_completeness(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Every input image must appear exactly once in the manifest."""

    create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
    )

    manifest = pd.read_csv(tmp_path_for_manifest)

    assert len(manifest) == len(synthetic_metadata)
    assert manifest["image_id"].is_unique

    assert set(manifest["image_id"]) == set(
        synthetic_metadata["image_id"]
    )

    assert manifest["split"].notna().all()
    assert manifest["fold"].notna().all()


# ============================================================
# 8. GENERATED SPLIT SIZES
# ============================================================

def test_generated_split_sizes(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Generated split proportions must satisfy the ±2 pp tolerance."""

    create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
    )

    manifest = pd.read_csv(tmp_path_for_manifest)

    counts = manifest["split"].value_counts()
    total = len(manifest)

    train_share = counts["train"] / total
    validation_share = counts["validation"] / total
    test_share = counts["test"] / total

    assert abs(train_share - (5 / 7)) <= 0.02
    assert abs(validation_share - (1 / 7)) <= 0.02
    assert abs(test_share - (1 / 7)) <= 0.02


# ============================================================
# 9. DETERMINISM
# ============================================================

def test_deterministic_manifest_hash(
    synthetic_metadata,
    tmp_path,
):
    """Same input and seed must produce the same manifest hash."""

    path_one = tmp_path / "split_one.csv"
    path_two = tmp_path / "split_two.csv"

    result_one = create_split_manifest(
        synthetic_metadata,
        output_path=path_one,
        initial_seed=42,
    )

    result_two = create_split_manifest(
        synthetic_metadata,
        output_path=path_two,
        initial_seed=42,
    )

    hash_one = hashlib.sha256(
        path_one.read_bytes()
    ).hexdigest()

    hash_two = hashlib.sha256(
        path_two.read_bytes()
    ).hexdigest()

    assert hash_one == hash_two

    assert (
        result_one["manifest_sha256"]
        == result_two["manifest_sha256"]
    )


# ============================================================
# 10. FALLBACK SEED ORDER
# ============================================================

def test_fallback_seed_order(
    synthetic_metadata,
    tmp_path_for_manifest,
    monkeypatch,
):
    """A failed seed must be followed by the next sequential seed."""

    import htl.data.splitter as splitter

    original_check = splitter.check_class_share_band

    call_count = {"value": 0}

    def forced_failure_first_seed(shares):
        call_count["value"] += 1

        # Seed 42 checks test and validation.
        # Force both checks to fail.
        if call_count["value"] <= 2:
            return False

        return original_check(shares)

    monkeypatch.setattr(
        splitter,
        "check_class_share_band",
        forced_failure_first_seed,
    )

    result = create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
        initial_seed=42,
        max_attempts=3,
    )

    attempted_seeds = [
        attempt["seed"]
        for attempt in result["attempts"]
    ]

    assert attempted_seeds[:2] == [42, 43]
    assert result["seed"] == 43


# ============================================================
# 11. MANIFEST SCHEMA AND HASH
# ============================================================

def test_manifest_schema_and_hash(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Verify manifest columns and SHA-256."""

    result = create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
    )

    manifest = pd.read_csv(tmp_path_for_manifest)

    expected_columns = {
        "image_id",
        "lesion_id",
        "group_id",
        "dx",
        "label",
        "fold",
        "split",
    }

    assert expected_columns.issubset(set(manifest.columns))

    actual_hash = hashlib.sha256(
        tmp_path_for_manifest.read_bytes()
    ).hexdigest()

    assert result["manifest_sha256"] == actual_hash


# ============================================================
# 12. INPUT VALIDATION
# ============================================================

def test_missing_required_column_rejected(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Missing required metadata columns must raise ValueError."""

    metadata = synthetic_metadata.drop(columns=["lesion_id"])

    with pytest.raises(ValueError, match="Missing metadata columns"):
        create_split_manifest(
            metadata,
            output_path=tmp_path_for_manifest,
        )


def test_duplicate_image_id_rejected(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Duplicate image IDs must raise ValueError."""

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
        create_split_manifest(
            metadata,
            output_path=tmp_path_for_manifest,
        )


def test_unknown_class_rejected(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """Unknown diagnosis labels must be rejected."""

    metadata = synthetic_metadata.copy()
    metadata.loc[0, "dx"] = "unknown"

    with pytest.raises(
        ValueError,
        match="Unknown diagnosis labels",
    ):
        create_split_manifest(
            metadata,
            output_path=tmp_path_for_manifest,
        )


def test_missing_class_rejected(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """All seven HAM10000 classes must be present."""

    metadata = synthetic_metadata[
        synthetic_metadata["dx"] != "vasc"
    ].copy()

    with pytest.raises(
        ValueError,
        match="All seven HAM10000 classes must be present",
    ):
        create_split_manifest(
            metadata,
            output_path=tmp_path_for_manifest,
        )


def test_invalid_attempt_limit_rejected(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """A non-positive attempt limit must raise ValueError."""

    with pytest.raises(
        ValueError,
        match="max_attempts must be at least 1",
    ):
        create_split_manifest(
            synthetic_metadata,
            output_path=tmp_path_for_manifest,
            max_attempts=0,
        )


# ============================================================
# 13. GROUP COUNT
# ============================================================

def test_group_count_reported(
    synthetic_metadata,
    tmp_path_for_manifest,
):
    """The result must report the number of distinct groups."""

    result = create_split_manifest(
        synthetic_metadata,
        output_path=tmp_path_for_manifest,
    )

    expected_group_count = (
        synthetic_metadata["lesion_id"].nunique()
    )

    assert result["group_count"] == expected_group_count

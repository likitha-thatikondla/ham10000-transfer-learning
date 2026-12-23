
import json

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import htl.data.leakage_audit as audit


# ============================================================
# FIXTURES
# ============================================================

@pytest.fixture
def synthetic_manifest():
    """Small manifest with three splits and repeated lesions."""

    rows = []

    split_assignments = {
        "train": [
            ("img_001", "lesion_001", 0),
            ("img_002", "lesion_001", 0),
            ("img_003", "lesion_002", 1),
            ("img_004", "lesion_002", 1),
        ],
        "validation": [
            ("img_005", "lesion_003", 0),
            ("img_006", "lesion_004", 1),
        ],
        "test": [
            ("img_007", "lesion_005", 0),
            ("img_008", "lesion_006", 1),
        ],
    }

    for split, images in split_assignments.items():
        for image_id, lesion_id, label in images:
            rows.append({
                "image_id": image_id,
                "lesion_id": lesion_id,
                "group_id": lesion_id,
                "dx": "akiec" if label == 0 else "bcc",
                "label": label,
                "split": split,
            })

    return pd.DataFrame(rows)


@pytest.fixture
def synthetic_hashes():
    """Deterministic 64-bit hashes for eight synthetic images."""

    return [
        0b0000,
        0b0001,
        0b1111,
        0b1110,
        0b0000,
        0b1111,
        0b0011,
        0b1100,
    ]


# ============================================================
# 1. HAMMING DISTANCE
# ============================================================

def test_hamming_distance_identical_hashes():
    assert audit.hamming_distance(12345, 12345) == 0


def test_hamming_distance_one_bit_difference():
    assert audit.hamming_distance(0b0000, 0b0001) == 1


def test_hamming_distance_multiple_bit_difference():
    assert audit.hamming_distance(0b0000, 0b1111) == 4


def test_hamming_distance_maximum_64_bit_difference():
    assert audit.hamming_distance(
        0,
        (1 << 64) - 1,
    ) == 64


# ============================================================
# 2. VECTORIZED HAMMING DISTANCE
# ============================================================

def test_vectorized_hamming_matches_scalar():
    query_hash = 0b1010

    reference_hashes = np.asarray(
        [
            0b1010,
            0b1011,
            0b1111,
            0b0000,
        ],
        dtype=np.uint64,
    )

    actual = audit.vectorized_hamming(
        query_hash,
        reference_hashes,
    )

    expected = np.asarray(
        [
            audit.hamming_distance(query_hash, value)
            for value in reference_hashes
        ],
        dtype=np.uint8,
    )

    np.testing.assert_array_equal(actual, expected)


def test_vectorized_hamming_returns_uint8():
    result = audit.vectorized_hamming(
        0,
        np.asarray([0, 1, 3], dtype=np.uint64),
    )

    assert result.dtype == np.uint8


def test_vectorized_hamming_empty_reference():
    result = audit.vectorized_hamming(
        0,
        np.asarray([], dtype=np.uint64),
    )

    assert len(result) == 0
    assert result.dtype == np.uint8


# ============================================================
# 3. PHASH CALIBRATION
# ============================================================

def test_calibration_is_deterministic(
    synthetic_manifest,
    synthetic_hashes,
):
    first = audit.calibrate_phash_threshold(
        synthetic_manifest,
        synthetic_hashes,
        random_pairs=20,
        seed=42,
    )

    second = audit.calibrate_phash_threshold(
        synthetic_manifest,
        synthetic_hashes,
        random_pairs=20,
        seed=42,
    )

    assert first["threshold"] == second["threshold"]
    assert first["best_f1"] == second["best_f1"]


def test_calibration_returns_expected_fields(
    synthetic_manifest,
    synthetic_hashes,
):
    result = audit.calibrate_phash_threshold(
        synthetic_manifest,
        synthetic_hashes,
        random_pairs=20,
        seed=42,
    )

    expected_keys = {
        "threshold",
        "positive_pair_count",
        "negative_pair_count",
        "calibration_sample_count_per_class",
        "positive_distance_min",
        "positive_distance_median",
        "positive_distance_max",
        "negative_distance_min",
        "negative_distance_median",
        "negative_distance_max",
        "best_f1",
        "threshold_metrics",
    }

    assert expected_keys.issubset(result.keys())


def test_calibration_threshold_is_in_valid_range(
    synthetic_manifest,
    synthetic_hashes,
):
    result = audit.calibrate_phash_threshold(
        synthetic_manifest,
        synthetic_hashes,
        random_pairs=20,
        seed=42,
    )

    assert 0 <= result["threshold"] <= 64


def test_calibration_rejects_manifest_without_positive_pairs():
    manifest = pd.DataFrame([
        {
            "image_id": "img_001",
            "lesion_id": "lesion_001",
            "split": "train",
        },
        {
            "image_id": "img_002",
            "lesion_id": "lesion_002",
            "split": "train",
        },
    ])

    with pytest.raises(
        ValueError,
        match="No same-lesion image pairs",
    ):
        audit.calibrate_phash_threshold(
            manifest,
            [0, 1],
            random_pairs=10,
        )


# ============================================================
# 4. CROSS-SPLIT NEAREST-NEIGHBOUR SCREENING
# ============================================================

def test_nearest_neighbour_finds_closest_image(
    synthetic_manifest,
    synthetic_hashes,
    tmp_path,
):
    result = audit.compare_cross_split_hashes(
        manifest=synthetic_manifest,
        phash_values=synthetic_hashes,
        query_split="validation",
        reference_split="train",
        screening_threshold=8,
        output_directory=tmp_path,
    )

    nearest = result["nearest"]

    assert len(nearest) == 2

    first_query = nearest[
        nearest["query_image_id"] == "img_005"
    ].iloc[0]

    assert first_query["nearest_image_id"] in {
        "img_001",
        "img_002",
    }

    assert first_query["hamming_distance"] == 0


def test_candidate_pairs_are_within_threshold(
    synthetic_manifest,
    synthetic_hashes,
    tmp_path,
):
    threshold = 1

    result = audit.compare_cross_split_hashes(
        manifest=synthetic_manifest,
        phash_values=synthetic_hashes,
        query_split="validation",
        reference_split="train",
        screening_threshold=threshold,
        output_directory=tmp_path,
    )

    candidates = pd.read_csv(
        result["candidate_path"]
    )

    assert (
        candidates["hamming_distance"] <= threshold
    ).all()


def test_candidate_file_is_created(
    synthetic_manifest,
    synthetic_hashes,
    tmp_path,
):
    result = audit.compare_cross_split_hashes(
        manifest=synthetic_manifest,
        phash_values=synthetic_hashes,
        query_split="test",
        reference_split="train",
        screening_threshold=8,
        output_directory=tmp_path,
    )

    assert result["candidate_count"] >= 0

    assert (
        tmp_path / "phash_candidates_test_vs_train.csv"
    ).exists()


def test_nearest_neighbour_count_matches_query_count(
    synthetic_manifest,
    synthetic_hashes,
    tmp_path,
):
    result = audit.compare_cross_split_hashes(
        manifest=synthetic_manifest,
        phash_values=synthetic_hashes,
        query_split="test",
        reference_split="train",
        screening_threshold=8,
        output_directory=tmp_path,
    )

    assert len(result["nearest"]) == 2


# ============================================================
# 5. FULL AUDIT INTEGRATION
# ============================================================

def test_full_audit_detects_cross_split_exact_duplicate(
    synthetic_manifest,
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "images"
    data_dir.mkdir()

    # Create exactly one intentional cross-split duplicate.
    duplicate_image = Image.new(
        "RGB",
        (20, 20),
        color=(100, 100, 100),
    )

    duplicate_image.save(data_dir / "img_001.jpg")
    duplicate_image.save(data_dir / "img_005.jpg")

    # Create distinct images for all remaining IDs.
    remaining_ids = [
        "img_002",
        "img_003",
        "img_004",
        "img_006",
        "img_007",
        "img_008",
    ]

    for index, image_id in enumerate(
        remaining_ids,
        start=1,
    ):
        image = Image.new(
            "RGB",
            (20, 20),
            color=(
                index * 30,
                index * 20,
                index * 10,
            ),
        )

        image.save(data_dir / f"{image_id}.jpg")

    cache_path = tmp_path / "cache.npy"
    cache_index_path = tmp_path / "cache_index.csv"

    cache = np.zeros(
        (len(synthetic_manifest), 224, 224, 3),
        dtype=np.uint8,
    )

    np.save(cache_path, cache)

    cache_index = pd.DataFrame({
        "row": range(len(synthetic_manifest)),
        "image_id": synthetic_manifest["image_id"],
        "orig_width": 600,
        "orig_height": 450,
    })

    cache_index.to_csv(
        cache_index_path,
        index=False,
    )

    # Mock pHash calculation to keep the test deterministic.
    monkeypatch.setattr(
        audit,
        "calculate_phashes",
        lambda path: [0, 1, 2, 3, 4, 5, 6, 7],
    )

    # Mock calibration to avoid unnecessary random sampling.
    monkeypatch.setattr(
        audit,
        "calibrate_phash_threshold",
        lambda manifest, hashes: {
            "threshold": 36,
            "positive_pair_count": 1,
            "negative_pair_count": 20,
            "calibration_sample_count_per_class": 1,
            "positive_distance_min": 0,
            "positive_distance_median": 0.0,
            "positive_distance_max": 0,
            "negative_distance_min": 12,
            "negative_distance_median": 30.0,
            "negative_distance_max": 44,
            "best_f1": 0.5,
            "threshold_metrics": [
                {"threshold": 36, "f1": 0.5}
            ],
        },
    )

    manifest_path = tmp_path / "manifest.csv"

    synthetic_manifest.to_csv(
        manifest_path,
        index=False,
    )

    output_directory = tmp_path / "audit"

    result = audit.run_leakage_audit(
        manifest_path=manifest_path,
        cache_path=cache_path,
        cache_index_path=cache_index_path,
        image_directories=[data_dir],
        output_directory=output_directory,
    )

    assert result["manifest_rows"] == 8

    # Exactly one intentional cross-split duplicate group.
    assert result["exact_duplicate_groups"] == 1
    assert result["exact_cross_split_duplicate_groups"] == 1

    # Lesion isolation remains intact.
    assert result["lesion_overlap"]["train_validation"] == 0
    assert result["lesion_overlap"]["train_test"] == 0
    assert result["lesion_overlap"]["validation_test"] == 0

    assert (
        output_directory / "exact_duplicate_groups.csv"
    ).exists()

    assert (
        output_directory / "phash_nearest_neighbours.csv"
    ).exists()
        # All three pairwise split comparisons must be generated.
    expected_candidate_files = [
        "phash_candidates_validation_vs_train.csv",
        "phash_candidates_test_vs_train.csv",
        "phash_candidates_test_vs_validation.csv",
    ]

    for filename in expected_candidate_files:
        assert (output_directory / filename).exists()

    # Verify all comparisons are recorded in the summary.
    assert set(result["near_duplicate_pairs_by_comparison"]) == {
        "validation_vs_train",
        "test_vs_train",
        "test_vs_validation",
    }
    summary_path = (
        output_directory / "leakage_audit_summary.json"
    )

    assert summary_path.exists()

    saved_summary = json.loads(
        summary_path.read_text(encoding="utf-8")
    )

    assert saved_summary[
        "exact_cross_split_duplicate_groups"
    ] == 1


# ============================================================
# 6. EMPTY CANDIDATE RESULT
# ============================================================

def test_screening_creates_empty_candidate_file_when_no_match(
    synthetic_manifest,
    tmp_path,
):
    hashes = [
        0,
        0,
        0,
        0,
        (1 << 64) - 1,
        (1 << 64) - 1,
        (1 << 64) - 1,
        (1 << 64) - 1,
    ]

    result = audit.compare_cross_split_hashes(
        manifest=synthetic_manifest,
        phash_values=hashes,
        query_split="validation",
        reference_split="train",
        screening_threshold=0,
        output_directory=tmp_path,
    )

    candidates = pd.read_csv(
        result["candidate_path"]
    )

    assert candidates.empty
    assert result["candidate_count"] == 0

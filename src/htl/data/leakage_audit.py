
"""Exact and perceptual image leakage audits for HAM10000."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from htl.data.cache_builder import build_image_lookup
from htl.utils.hashing import sha256_file


RANDOM_SEED = 42
RANDOM_NEGATIVE_PAIRS = 20000

# Conservative candidate-screening threshold.
# This is not a scientifically validated duplicate threshold.
PHASH_SCREENING_THRESHOLD = 8

PROGRESS_INTERVAL = 100

# Lookup table for fast Hamming-distance calculation.
_POPCOUNT = np.array(
    [bin(i).count("1") for i in range(256)],
    dtype=np.uint8,
)


# ============================================================
# 1. HASH UTILITIES
# ============================================================

def hamming_distance(hash_a, hash_b):
    """Calculate Hamming distance between two integer hashes."""

    return (int(hash_a) ^ int(hash_b)).bit_count()


def vectorized_hamming(query_hash, reference_hashes):
    """Calculate Hamming distances from one hash to many hashes."""

    xor_values = np.bitwise_xor(
        reference_hashes,
        np.uint64(query_hash),
    )

    bytes_view = xor_values.view(
        np.uint8
    ).reshape(-1, 8)

    return _POPCOUNT[bytes_view].sum(
        axis=1
    ).astype(np.uint8)


def calculate_phashes(cache_path):
    """Calculate pHash for every image in the NumPy cache."""

    cache = np.load(
        cache_path,
        mmap_mode="r",
    )

    hashes = []

    for index in range(len(cache)):
        image = Image.fromarray(
            np.asarray(cache[index], dtype=np.uint8)
        )

        hash_value = imagehash.phash(image)

        hashes.append(
            int(str(hash_value), 16)
        )

        if (index + 1) % 1000 == 0:
            print(
                f"Calculated pHash: {index + 1}/{len(cache)}"
            )

    return hashes


# ============================================================
# 2. PHASH THRESHOLD CALIBRATION
# ============================================================

def calibrate_phash_threshold(
    manifest,
    phash_values,
    random_pairs=RANDOM_NEGATIVE_PAIRS,
    seed=RANDOM_SEED,
):
    """
    Compare same-lesion positive pairs against random
    different-lesion negative pairs.

    Select the threshold maximizing F1 for calibration reporting.

    This selected threshold is NOT automatically used for
    candidate screening.
    """

    rng = np.random.default_rng(seed)

    image_to_hash = dict(
        zip(manifest["image_id"], phash_values)
    )

    lesion_images = defaultdict(list)

    for row in manifest.itertuples(index=False):
        lesion_images[row.lesion_id].append(row.image_id)

    # Same-lesion positive pairs.
    positive_distances = []

    for image_ids in lesion_images.values():
        if len(image_ids) < 2:
            continue

        for image_a, image_b in combinations(image_ids, 2):
            positive_distances.append(
                hamming_distance(
                    image_to_hash[image_a],
                    image_to_hash[image_b],
                )
            )

    if not positive_distances:
        raise ValueError(
            "No same-lesion image pairs available for calibration."
        )

    # Random different-lesion negative pairs.
    image_ids = manifest["image_id"].to_numpy()
    lesion_ids = manifest["lesion_id"].to_numpy()

    negative_distances = []

    attempts = 0
    max_attempts = random_pairs * 20

    while (
        len(negative_distances) < random_pairs
        and attempts < max_attempts
    ):
        attempts += 1

        index_a, index_b = rng.integers(
            0,
            len(manifest),
            size=2,
        )

        if index_a == index_b:
            continue

        if lesion_ids[index_a] == lesion_ids[index_b]:
            continue

        negative_distances.append(
            hamming_distance(
                image_to_hash[image_ids[index_a]],
                image_to_hash[image_ids[index_b]],
            )
        )

    if not negative_distances:
        raise ValueError(
            "Unable to generate different-lesion negative pairs."
        )

    # Balanced calibration sample.
    sample_count = min(
        len(positive_distances),
        len(negative_distances),
    )

    positive = rng.choice(
        np.asarray(positive_distances),
        size=sample_count,
        replace=False,
    )

    negative = rng.choice(
        np.asarray(negative_distances),
        size=sample_count,
        replace=False,
    )

    best_threshold = None
    best_f1 = -1.0

    calibration_rows = []

    for threshold in range(65):

        true_positive = int(
            np.sum(positive <= threshold)
        )

        false_negative = sample_count - true_positive

        false_positive = int(
            np.sum(negative <= threshold)
        )

        true_negative = sample_count - false_positive

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        calibration_rows.append({
            "threshold": threshold,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "true_negative": true_negative,
            "false_negative": false_negative,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold

    return {
        "threshold": int(best_threshold),
        "positive_pair_count": len(positive_distances),
        "negative_pair_count": len(negative_distances),
        "calibration_sample_count_per_class": sample_count,
        "positive_distance_min": int(positive.min()),
        "positive_distance_median": float(np.median(positive)),
        "positive_distance_max": int(positive.max()),
        "negative_distance_min": int(negative.min()),
        "negative_distance_median": float(np.median(negative)),
        "negative_distance_max": int(negative.max()),
        "best_f1": float(best_f1),
        "threshold_metrics": calibration_rows,
    }


# ============================================================
# 3. NEAREST-NEIGHBOUR AND CANDIDATE SCREENING
# ============================================================

def compare_cross_split_hashes(
    manifest,
    phash_values,
    query_split,
    reference_split,
    screening_threshold,
    output_directory,
):
    """
    Compare query images against reference images.

    Nearest-neighbour results are retained for every query image.

    Candidate pairs are written incrementally to CSV to avoid
    storing a potentially large result set in memory.
    """

    output_directory = Path(output_directory)

    hash_lookup = dict(
        zip(manifest["image_id"], phash_values)
    )

    reference = manifest[
        manifest["split"] == reference_split
    ].reset_index(drop=True)

    query = manifest[
        manifest["split"] == query_split
    ].reset_index(drop=True)

    reference_ids = reference["image_id"].to_numpy()
    reference_lesions = reference["lesion_id"].to_numpy()

    reference_hashes = np.asarray(
        [
            hash_lookup[image_id]
            for image_id in reference_ids
        ],
        dtype=np.uint64,
    )

    nearest_rows = []

    candidate_path = (
        output_directory
        / f"phash_candidates_{query_split}_vs_{reference_split}.csv"
    )

    # Start with a fresh candidate file.
    candidate_path.unlink(missing_ok=True)

    candidate_count = 0
    candidate_header_written = False

    for position, row in enumerate(
        query.itertuples(index=False),
        start=1,
    ):

        query_hash = hash_lookup[row.image_id]

        distances = vectorized_hamming(
            query_hash,
            reference_hashes,
        )

        nearest_index = int(
            np.argmin(distances)
        )

        nearest_distance = int(
            distances[nearest_index]
        )

        nearest_rows.append({
            "query_image_id": row.image_id,
            "query_lesion_id": row.lesion_id,
            "query_split": query_split,
            "nearest_image_id": reference_ids[nearest_index],
            "nearest_lesion_id": reference_lesions[nearest_index],
            "reference_split": reference_split,
            "hamming_distance": nearest_distance,
        })

        # Find candidates below the screening threshold.
        candidate_indices = np.flatnonzero(
            distances <= screening_threshold
        )

        if len(candidate_indices) > 0:

            batch = pd.DataFrame({
                "query_image_id": row.image_id,
                "query_lesion_id": row.lesion_id,
                "query_split": query_split,
                "reference_image_id": reference_ids[candidate_indices],
                "reference_lesion_id": reference_lesions[candidate_indices],
                "reference_split": reference_split,
                "hamming_distance": distances[candidate_indices].astype(int),
            })

            batch.to_csv(
                candidate_path,
                mode="a",
                header=not candidate_header_written,
                index=False,
            )

            candidate_header_written = True
            candidate_count += len(batch)

        if position % PROGRESS_INTERVAL == 0:
            print(
                f"{query_split} vs {reference_split}: "
                f"{position}/{len(query)} images processed; "
                f"{candidate_count} candidates found"
            )

    nearest_frame = pd.DataFrame(nearest_rows)

    # Create an empty candidate CSV with headers if no pairs found.
    if not candidate_header_written:
        pd.DataFrame(
            columns=[
                "query_image_id",
                "query_lesion_id",
                "query_split",
                "reference_image_id",
                "reference_lesion_id",
                "reference_split",
                "hamming_distance",
            ]
        ).to_csv(candidate_path, index=False)

    return {
        "nearest": nearest_frame,
        "candidate_path": str(candidate_path),
        "candidate_count": candidate_count,
    }


# ============================================================
# 4. MAIN LEAKAGE AUDIT
# ============================================================

def run_leakage_audit(
    manifest_path,
    cache_path,
    cache_index_path,
    image_directories,
    output_directory,
):
    """Run exact-hash, pHash, lesion-overlap and class audits."""

    manifest = pd.read_csv(manifest_path)
    cache_index = pd.read_csv(cache_index_path)

    # Validate the generated image cache before any expensive audit work.
    cache = np.load(cache_path, mmap_mode="r")

    expected_shape = (len(manifest), 224, 224, 3)
    if cache.shape != expected_shape:
        raise ValueError(
            f"Unexpected cache shape: {cache.shape}; expected {expected_shape}"
        )

    if cache.dtype != np.uint8:
        raise ValueError(
            f"Unexpected cache dtype: {cache.dtype}; expected uint8"
        )

    required = {
        "image_id",
        "lesion_id",
        "group_id",
        "dx",
        "label",
        "split",
    }

    missing = required - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Split manifest missing columns: {sorted(missing)}"
        )

    if manifest.empty:
        raise ValueError("Split manifest is empty.")

    if manifest["image_id"].isnull().any():
        raise ValueError("Missing image IDs in split manifest.")

    if manifest["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in split manifest.")

    if set(manifest["split"].unique()) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError(
            "Manifest must contain train, validation and test."
        )

    required_index_columns = {"row", "image_id", "orig_width", "orig_height"}
    missing_index_columns = required_index_columns - set(cache_index.columns)
    if missing_index_columns:
        raise ValueError(
            f"Cache index missing columns: {sorted(missing_index_columns)}"
        )

    if len(cache_index) != len(manifest):
        raise ValueError("Cache index row count does not match manifest.")

    if cache_index["row"].tolist() != list(range(len(manifest))):
        raise ValueError("Cache index row sequence is invalid.")

    if cache_index["image_id"].tolist() != manifest[
        "image_id"
    ].tolist():
        raise ValueError(
            "Cache index order does not match split manifest."
        )

    output_directory = Path(output_directory)
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 1. Exact SHA-256 audit
    # --------------------------------------------------

    print("\n[1/5] Running exact SHA-256 audit...")

    image_lookup = build_image_lookup(image_directories)

    exact_hashes = {}

    for position, image_id in enumerate(
        manifest["image_id"],
        start=1,
    ):

        image_path = image_lookup.get(image_id)

        if image_path is None:
            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        exact_hashes[image_id] = sha256_file(image_path)

        if position % 1000 == 0:
            print(
                f"Exact hashes: {position}/{len(manifest)}"
            )

    hash_groups = defaultdict(list)

    for row in manifest.itertuples(index=False):
        hash_groups[exact_hashes[row.image_id]].append({
            "image_id": row.image_id,
            "lesion_id": row.lesion_id,
            "group_id": row.group_id,
            "split": row.split,
        })

    exact_duplicate_rows = []

    for content_hash, records in hash_groups.items():

        if len(records) < 2:
            continue

        splits = sorted({
            record["split"]
            for record in records
        })

        exact_duplicate_rows.append({
            "sha256": content_hash,
            "image_count": len(records),
            "split_count": len(splits),
            "splits": "|".join(splits),
            "cross_split": len(splits) > 1,
            "images": "|".join(
                record["image_id"]
                for record in records
            ),
        })

    exact_duplicates = pd.DataFrame(
        exact_duplicate_rows
    )

    if exact_duplicates.empty:
        exact_cross_split_count = 0
    else:
        exact_cross_split_count = int(
            exact_duplicates["cross_split"].sum()
        )

    exact_duplicates.to_csv(
        output_directory / "exact_duplicate_groups.csv",
        index=False,
    )

    # --------------------------------------------------
    # 2. Lesion overlap audit
    # --------------------------------------------------

    print("\n[2/5] Checking lesion-level overlap...")

    split_names = [
        "train",
        "validation",
        "test",
    ]

    lesion_sets = {
        split_name: set(
            manifest.loc[
                manifest["split"] == split_name,
                "lesion_id",
            ]
        )
        for split_name in split_names
    }

    lesion_overlap = {}

    for split_a, split_b in combinations(
        split_names,
        2,
    ):
        lesion_overlap[f"{split_a}_{split_b}"] = len(
            lesion_sets[split_a] & lesion_sets[split_b]
        )

    # --------------------------------------------------
    # 3. Per-class proportions
    # --------------------------------------------------

    print("\n[3/5] Calculating class proportions...")

    class_proportions = []

    for split_name in split_names:

        split_data = manifest[
            manifest["split"] == split_name
        ]

        proportions = split_data["dx"].value_counts(
            normalize=True
        )

        for class_name in sorted(
            manifest["dx"].unique()
        ):
            class_proportions.append({
                "split": split_name,
                "dx": class_name,
                "proportion": float(
                    proportions.get(class_name, 0.0)
                ),
            })

    class_proportions = pd.DataFrame(
        class_proportions
    )

    class_proportions.to_csv(
        output_directory / "class_proportions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 4. Calculate pHash
    # --------------------------------------------------

    print("\n[4/5] Calculating perceptual hashes...")

    phash_values = calculate_phashes(cache_path)

    if len(phash_values) != len(manifest):
        raise RuntimeError(
            "pHash count does not match manifest row count."
        )

    # --------------------------------------------------
    # 5. Calibration
    # --------------------------------------------------

    print("\nCalibrating pHash thresholds...")

    calibration = calibrate_phash_threshold(
        manifest,
        phash_values,
    )

    pd.DataFrame(
        calibration["threshold_metrics"]
    ).to_csv(
        output_directory / "phash_threshold_calibration.csv",
        index=False,
    )

    # --------------------------------------------------
    # 6. Cross-split nearest neighbours and candidates
    # --------------------------------------------------

    print("\n[5/5] Running cross-split pHash comparisons...")

    nearest_frames = []
    comparison_results = {}

    comparisons = (
        ("validation", "train"),
        ("test", "train"),
        ("test", "validation"),
    )

    for query_split, reference_split in comparisons:

        print(
            f"\nComparing {query_split} against {reference_split}..."
        )

        result = compare_cross_split_hashes(
            manifest=manifest,
            phash_values=phash_values,
            query_split=query_split,
            reference_split=reference_split,
            screening_threshold=PHASH_SCREENING_THRESHOLD,
            output_directory=output_directory,
        )

        nearest_frames.append(result["nearest"])

        comparison_key = f"{query_split}_vs_{reference_split}"
        comparison_results[comparison_key] = {
            "candidate_path": result["candidate_path"],
            "candidate_count": result["candidate_count"],
        }

    nearest_results = pd.concat(
        nearest_frames,
        ignore_index=True,
    )

    nearest_results.to_csv(
        output_directory / "phash_nearest_neighbours.csv",
        index=False,
    )

    total_candidates = sum(
        result["candidate_count"]
        for result in comparison_results.values()
    )

    # --------------------------------------------------
    # 7. Save summary
    # --------------------------------------------------

    summary = {
        "manifest_rows": len(manifest),
        "cache_rows": len(cache_index),

        "exact_duplicate_groups": len(exact_duplicates),
        "exact_cross_split_duplicate_groups": exact_cross_split_count,

        "lesion_overlap": lesion_overlap,

        "phash_calibration": {
            key: value
            for key, value in calibration.items()
            if key != "threshold_metrics"
        },

        "phash_calibration_best_threshold": calibration["threshold"],
        "phash_screening_threshold": PHASH_SCREENING_THRESHOLD,

        "phash_threshold_note": (
            "Screening threshold is a conservative operational choice, "
            "not a validated duplicate definition. Candidate pairs "
            "require visual review."
        ),

        "near_duplicate_candidate_pairs": total_candidates,

        "near_duplicate_pairs_by_comparison": {
            comparison: result["candidate_count"]
            for comparison, result in comparison_results.items()
        },

        "candidate_files": {
            comparison: result["candidate_path"]
            for comparison, result in comparison_results.items()
        },

        "nearest_neighbour_file": (
            "phash_nearest_neighbours.csv"
        ),

        "class_proportions_file": (
            "class_proportions.csv"
        ),

        "exact_duplicate_file": (
            "exact_duplicate_groups.csv"
        ),

        "threshold_calibration_file": (
            "phash_threshold_calibration.csv"
        ),
    }

    summary_path = (
        output_directory / "leakage_audit_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    return summary

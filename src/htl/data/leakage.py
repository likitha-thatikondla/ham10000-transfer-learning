
"""Exact and perceptual image leakage audits for HAM10000."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import random

import imagehash
import numpy as np
import pandas as pd
from PIL import Image

from htl.utils.hashing import sha256_file


CANDIDATE_THRESHOLDS = (8, 12, 16, 20, 24, 28, 32, 36)


# ============================================================
# 1. IMAGE LOOKUP
# ============================================================

def build_image_lookup(image_directories):
    """Map image IDs to their source image paths."""

    lookup = {}

    for directory in map(Path, image_directories):

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory does not exist: {directory}"
            )

        for path in directory.glob("*.jpg"):

            if path.stem in lookup:
                raise ValueError(
                    f"Duplicate image ID found: {path.stem}"
                )

            lookup[path.stem] = path

    return lookup


# ============================================================
# 2. PERCEPTUAL HASH GENERATION
# ============================================================

def calculate_phashes(image_ids, image_lookup):
    """Calculate perceptual hashes for supplied images."""

    hashes = {}

    for position, image_id in enumerate(image_ids, start=1):

        path = image_lookup.get(image_id)

        if path is None:
            raise FileNotFoundError(
                f"Image not found: {image_id}"
            )

        with Image.open(path) as image:
            hashes[image_id] = imagehash.phash(
                image.convert("RGB")
            )

        if position % 500 == 0 or position == len(image_ids):
            print(
                f"Calculated pHash: {position}/{len(image_ids)}"
            )

    return hashes


def calculate_hamming_distance(hash_a, hash_b):
    """Return Hamming distance between two perceptual hashes."""

    return int(hash_a - hash_b)


# ============================================================
# 3. pHASH CALIBRATION
# ============================================================

def calibrate_phash_threshold(
    manifest,
    hashes,
    random_pair_count=20000,
    seed=42,
):
    """
    Compare same-lesion pairs against different-lesion pairs.

    Positive pairs:
        Images belonging to the same lesion.

    Negative/reference pairs:
        Randomly sampled images belonging to different lesions.

    The proposed threshold is exploratory and is NOT
    automatically accepted.
    """

    rng = random.Random(seed)

    # --------------------------------------------------------
    # A. Group images by lesion
    # --------------------------------------------------------

    lesion_groups = defaultdict(list)

    for row in manifest.itertuples(index=False):
        lesion_groups[str(row.lesion_id)].append(
            str(row.image_id)
        )

    image_to_lesion = {}

    for lesion_id, image_ids in lesion_groups.items():
        for image_id in image_ids:
            image_to_lesion[image_id] = lesion_id

    if len(lesion_groups) < 2:
        raise ValueError(
            "At least two distinct lesions are required."
        )

    # --------------------------------------------------------
    # B. Same-lesion pair distances
    # --------------------------------------------------------

    same_lesion_distances = []

    for image_ids in lesion_groups.values():

        if len(image_ids) < 2:
            continue

        for first, second in combinations(image_ids, 2):

            distance = calculate_hamming_distance(
                hashes[first],
                hashes[second],
            )

            same_lesion_distances.append(distance)

    if not same_lesion_distances:
        raise ValueError(
            "No same-lesion pairs available for calibration."
        )

    # --------------------------------------------------------
    # C. Different-lesion random pair distances
    # --------------------------------------------------------

    all_image_ids = list(image_to_lesion)

    # Count all possible pairs belonging to different lesions.
    total_pairs = (
        len(all_image_ids) * (len(all_image_ids) - 1) // 2
    )

    same_lesion_pair_total = sum(
        len(ids) * (len(ids) - 1) // 2
        for ids in lesion_groups.values()
    )

    max_possible_pairs = (
        total_pairs - same_lesion_pair_total
    )

    if max_possible_pairs <= 0:
        raise ValueError(
            "No different-lesion pairs available."
        )

    target = min(
        random_pair_count,
        max_possible_pairs,
    )

    random_distances = []
    seen_pairs = set()

    while len(random_distances) < target:

        first, second = rng.sample(all_image_ids, 2)

        # Exclude pairs belonging to the same lesion.
        if image_to_lesion[first] == image_to_lesion[second]:
            continue

        pair = tuple(sorted((first, second)))

        if pair in seen_pairs:
            continue

        seen_pairs.add(pair)

        distance = calculate_hamming_distance(
            hashes[first],
            hashes[second],
        )

        random_distances.append(distance)

    if not random_distances:
        raise ValueError(
            "No different-lesion random pairs generated."
        )

    # --------------------------------------------------------
    # D. Distance summaries
    # --------------------------------------------------------

    same_series = pd.Series(same_lesion_distances)
    random_series = pd.Series(random_distances)

    proposed_threshold = int(
        same_series.quantile(
            0.95,
            interpolation="higher",
        )
    )

    # --------------------------------------------------------
    # E. Candidate threshold analysis
    # --------------------------------------------------------

    same_array = np.asarray(
        same_lesion_distances,
        dtype=np.int16,
    )

    random_array = np.asarray(
        random_distances,
        dtype=np.int16,
    )

    candidate_results = []

    for threshold in CANDIDATE_THRESHOLDS:

        same_detected = int(
            np.count_nonzero(same_array <= threshold)
        )

        random_detected = int(
            np.count_nonzero(random_array <= threshold)
        )

        candidate_results.append({
            "threshold": threshold,

            "same_lesion_pairs_detected": same_detected,

            "same_lesion_detection_rate": (
                same_detected / len(same_array)
            ),

            "different_lesion_pairs_below_threshold": (
                random_detected
            ),

            "different_lesion_pair_rate_below_threshold": (
                random_detected / len(random_array)
            ),
        })

    # --------------------------------------------------------
    # F. Calibration report
    # --------------------------------------------------------

    return {
        "same_lesion_pair_count": len(
            same_lesion_distances
        ),

        "different_lesion_random_pair_count": len(
            random_distances
        ),

        "same_lesion_distance": {
            "min": int(same_series.min()),
            "median": float(same_series.median()),
            "p90": float(same_series.quantile(0.90)),
            "p95": float(same_series.quantile(0.95)),
            "max": int(same_series.max()),
        },

        "different_lesion_random_distance": {
            "min": int(random_series.min()),
            "median": float(random_series.median()),
            "p05": float(random_series.quantile(0.05)),
            "p10": float(random_series.quantile(0.10)),
        },

        "candidate_threshold_analysis": candidate_results,

        "proposed_threshold": proposed_threshold,

        "threshold_accepted": False,

        # Retain individual distances for further analysis.
        "same_lesion_distances": same_lesion_distances,

        "different_lesion_random_distances": random_distances,
    }


# ============================================================
# 4. CROSS-SPLIT NEAR-DUPLICATE SEARCH
# ============================================================

def find_cross_split_phash_pairs(
    manifest,
    hashes,
    threshold,
):
    """
    Find pHash pairs across train-validation and train-test.

    Uses vectorized NumPy comparisons.

    Reports pairs with Hamming distance <= threshold.
    """

    if not 0 <= threshold <= 64:
        raise ValueError(
            "pHash threshold must be between 0 and 64."
        )

    split_ids = {
        split: manifest.loc[
            manifest["split"] == split,
            "image_id",
        ].astype(str).tolist()
        for split in ("train", "validation", "test")
    }

    # Store each 64-bit pHash as eight uint8 values.
    packed_hashes = {
        image_id: np.frombuffer(
            phash.hash.tobytes(),
            dtype=np.uint8,
        )
        for image_id, phash in hashes.items()
    }

    results = []

    for first_split, second_split in (
        ("train", "validation"),
        ("train", "test"),
    ):

        first_ids = split_ids[first_split]
        second_ids = split_ids[second_split]

        if not first_ids or not second_ids:
            continue

        second_matrix = np.stack([
            packed_hashes[image_id]
            for image_id in second_ids
        ])

        for first_id in first_ids:

            first_hash = packed_hashes[first_id]

            xor_values = np.bitwise_xor(
                second_matrix,
                first_hash,
            )

            distances = np.unpackbits(
                xor_values,
                axis=1,
            ).sum(axis=1)

            matching_indices = np.flatnonzero(
                distances <= threshold
            )

            for index in matching_indices:

                results.append({
                    "image_id_a": first_id,
                    "split_a": first_split,
                    "image_id_b": second_ids[index],
                    "split_b": second_split,
                    "hamming_distance": int(
                        distances[index]
                    ),
                })

    return results


# ============================================================
# 5. MAIN LEAKAGE AUDIT
# ============================================================

def run_leakage_audit(
    manifest_path,
    image_directories,
    output_directory,
    phash_threshold=None,
):
    """Run exact-hash and perceptual-hash leakage audits."""

    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = pd.read_csv(manifest_path)

    required_columns = {
        "image_id",
        "lesion_id",
        "split",
    }

    missing_columns = (
        required_columns - set(manifest.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Manifest is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if manifest.empty:
        raise ValueError("Manifest is empty.")

    if manifest["image_id"].duplicated().any():
        raise ValueError(
            "Duplicate image IDs in manifest."
        )

    if manifest[
        ["image_id", "lesion_id", "split"]
    ].isna().any().any():

        raise ValueError(
            "Manifest contains missing required values."
        )

    valid_splits = {
        "train",
        "validation",
        "test",
    }

    actual_splits = set(
        manifest["split"].astype(str)
    )

    if actual_splits != valid_splits:
        raise ValueError(
            f"Expected splits {valid_splits}, "
            f"found {actual_splits}"
        )

    image_ids = manifest[
        "image_id"
    ].astype(str).tolist()

    # --------------------------------------------------------
    # A. Lesion overlap
    # --------------------------------------------------------

    lesion_overlap = {}

    for first, second in combinations(
        ("train", "validation", "test"),
        2,
    ):

        first_lesions = set(
            manifest.loc[
                manifest["split"] == first,
                "lesion_id",
            ].astype(str)
        )

        second_lesions = set(
            manifest.loc[
                manifest["split"] == second,
                "lesion_id",
            ].astype(str)
        )

        lesion_overlap[f"{first}_vs_{second}"] = sorted(
            first_lesions & second_lesions
        )

    # --------------------------------------------------------
    # B. Image lookup
    # --------------------------------------------------------

    image_lookup = build_image_lookup(
        image_directories
    )

    missing_images = [
        image_id
        for image_id in image_ids
        if image_id not in image_lookup
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} manifest images missing. "
            f"Examples: {missing_images[:10]}"
        )

    # --------------------------------------------------------
    # C. Exact SHA-256 duplicate audit
    # --------------------------------------------------------

    exact_hashes = {}

    for position, image_id in enumerate(
        image_ids,
        start=1,
    ):

        exact_hashes[image_id] = sha256_file(
            image_lookup[image_id]
        )

        if position % 500 == 0 or position == len(image_ids):
            print(
                f"Calculated SHA-256: "
                f"{position}/{len(image_ids)}"
            )

    hash_to_images = defaultdict(list)

    for image_id, digest in exact_hashes.items():
        hash_to_images[digest].append(image_id)

    image_to_split = dict(
        zip(
            manifest["image_id"].astype(str),
            manifest["split"].astype(str),
        )
    )

    exact_duplicate_groups = []

    for digest, group in hash_to_images.items():

        if len(group) < 2:
            continue

        group_splits = {
            image_to_split[image_id]
            for image_id in group
        }

        if len(group_splits) > 1:

            exact_duplicate_groups.append({
                "sha256": digest,

                "images": [
                    {
                        "image_id": image_id,
                        "split": image_to_split[image_id],
                    }
                    for image_id in group
                ],
            })

    # --------------------------------------------------------
    # D. Perceptual hashes and calibration
    # --------------------------------------------------------

    phashes = calculate_phashes(
        image_ids,
        image_lookup,
    )

    calibration = calibrate_phash_threshold(
        manifest=manifest,
        hashes=phashes,
    )

    # --------------------------------------------------------
    # E. Optional cross-split near-duplicate search
    # --------------------------------------------------------

    near_duplicate_pairs = []

    if phash_threshold is not None:

        if not isinstance(phash_threshold, int):
            raise TypeError(
                "phash_threshold must be an integer or None."
            )

        near_duplicate_pairs = (
            find_cross_split_phash_pairs(
                manifest=manifest,
                hashes=phashes,
                threshold=phash_threshold,
            )
        )

    # --------------------------------------------------------
    # F. Final report
    # --------------------------------------------------------

    report = {
        "image_count": len(manifest),

        "lesion_overlap": lesion_overlap,

        "lesion_overlap_passed": all(
            len(groups) == 0
            for groups in lesion_overlap.values()
        ),

        "exact_duplicate_cross_split_groups": (
            exact_duplicate_groups
        ),

        "exact_duplicate_cross_split_count": len(
            exact_duplicate_groups
        ),

        "exact_duplicate_check_passed": (
            len(exact_duplicate_groups) == 0
        ),

        "phash_calibration": calibration,

        "phash_threshold_used": phash_threshold,

        "near_duplicate_pairs": near_duplicate_pairs,

        "near_duplicate_pair_count": len(
            near_duplicate_pairs
        ),

        "near_duplicate_report_only": True,
    }

    report_path = (
        output_directory / "leakage_audit_report.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
        )

    print(
        f"\nLeakage report saved: {report_path}"
    )

    return report

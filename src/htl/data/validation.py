
"""
Dataset integrity validation for HAM10000.

Implements the six integrity checks specified in TRD §4.4.
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

from htl.utils.constants import CLASS_NAMES
from htl.utils.hashing import sha256_file


# Expected HAM10000 dataset properties
EXPECTED_IMAGE_COUNT = 10015

EXPECTED_CLASS_COUNTS = {
    "akiec": 327,
    "bcc": 514,
    "bkl": 1099,
    "df": 115,
    "mel": 1113,
    "nv": 6705,
    "vasc": 142,
}

EXPECTED_WIDTH = 600
EXPECTED_HEIGHT = 450


def validate_dataset(
    metadata: pd.DataFrame,
    image_dirs: list[str | Path],
) -> dict:
    """
    Validate HAM10000 metadata and image integrity.

    Checks:
        1. Metadata and image counts; missing and extra images.
        2. Seven-class distribution.
        3. Image readability, RGB mode and dimensions.
        4. Consistent diagnosis for each lesion.
        5. Exact duplicate detection using SHA-256.
        6. Unique lesion count.

    Args:
        metadata: DataFrame returned by load_metadata().
        image_dirs: Directories containing HAM10000 image files.

    Returns:
        Dictionary containing validation results and findings.

    Raises:
        FileNotFoundError: If an image directory does not exist.
        ValueError: If required metadata columns are missing or invalid.
    """

    # --------------------------------------------------
    # 0. Validate input metadata
    # --------------------------------------------------

    required_columns = {"image_id", "lesion_id", "dx"}

    missing_columns = required_columns - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Metadata is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if metadata[list(required_columns)].isnull().any().any():
        raise ValueError(
            "Missing values found in image_id, lesion_id or dx."
        )

    unknown_labels = set(metadata["dx"].unique()) - set(CLASS_NAMES)

    if unknown_labels:
        raise ValueError(
            f"Unknown diagnosis labels: {sorted(unknown_labels)}"
        )

    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found.")

    image_dirs = [Path(directory) for directory in image_dirs]

    # --------------------------------------------------
    # 1. Collect image files
    # --------------------------------------------------

    image_files = []

    for directory in image_dirs:

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory not found: {directory}"
            )

        image_files.extend(
            path
            for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".jpg", ".jpeg"}
        )

    # Map image IDs to their file paths.
    image_by_id = {
        path.stem: path
        for path in image_files
    }

    if len(image_by_id) != len(image_files):
        raise ValueError(
            "Duplicate image filenames found across image directories."
        )

    metadata_ids = set(metadata["image_id"])
    actual_ids = set(image_by_id)

    missing_images = sorted(metadata_ids - actual_ids)
    extra_images = sorted(actual_ids - metadata_ids)

    # --------------------------------------------------
    # 2. Check class distribution
    # --------------------------------------------------

    class_distribution = (
        metadata["dx"].value_counts().to_dict()
    )

    class_counts_match = (
        class_distribution == EXPECTED_CLASS_COUNTS
    )

    # --------------------------------------------------
    # 3. Inspect image readability, RGB mode and dimensions
    # --------------------------------------------------

    readable_images = 0

    corrupt_images = []
    non_rgb_images = []
    unexpected_dimensions = []

    colour_distribution = defaultdict(int)
    dimension_distribution = defaultdict(int)

    for image_id, image_path in image_by_id.items():

        try:
            with Image.open(image_path) as image:

                # Verify that the complete image can be decoded.
                image.verify()

            # Reopen because verify() invalidates the image object.
            with Image.open(image_path) as image:

                image.load()

                readable_images += 1

                colour_distribution[image.mode] += 1
                dimension_distribution[image.size] += 1

                if image.mode != "RGB":
                    non_rgb_images.append(image_id)

                if image.size != (
                    EXPECTED_WIDTH,
                    EXPECTED_HEIGHT,
                ):
                    unexpected_dimensions.append({
                        "image_id": image_id,
                        "dimensions": image.size,
                    })

        except Exception as exc:

            corrupt_images.append({
                "image_id": image_id,
                "error": str(exc),
            })

    # --------------------------------------------------
    # 4. Check one diagnosis per lesion
    # --------------------------------------------------

    diagnoses_per_lesion = (
        metadata.groupby("lesion_id")["dx"].nunique()
    )

    inconsistent_lesions = (
        diagnoses_per_lesion[
            diagnoses_per_lesion > 1
        ]
        .index.tolist()
    )

    # --------------------------------------------------
    # 5. Exact duplicate detection using SHA-256
    # --------------------------------------------------

    hashes_to_images = defaultdict(list)

    for image_id, image_path in image_by_id.items():

        # Skip corrupt images because they were not decoded.
        if image_id in {
            record["image_id"]
            for record in corrupt_images
        }:
            continue

        try:
            image_hash = sha256_file(image_path)

            hashes_to_images[image_hash].append(image_id)

        except OSError as exc:

            raise OSError(
                f"Could not hash image {image_path}: {exc}"
            ) from exc

    metadata_lookup = metadata.set_index("image_id")

    exact_duplicate_groups = []
    cross_lesion_duplicate_groups = []


    for image_hash, image_ids in hashes_to_images.items():

        if len(image_ids) < 2:
            continue

        duplicate_records = []

        for image_id in sorted(image_ids):
            if image_id in metadata_lookup.index:
                duplicate_records.append({
                    "image_id": image_id,
                    "lesion_id": metadata_lookup.loc[
                        image_id, "lesion_id"
                    ],
                    "dx": metadata_lookup.loc[
                        image_id, "dx"
                    ],
                })
            else:
                duplicate_records.append({
                    "image_id": image_id,
                    "lesion_id": None,
                    "dx": None,
                })

        lesion_ids = {
            record["lesion_id"]
            for record in duplicate_records
            if record["lesion_id"] is not None
        }

        group = {
            "sha256": image_hash,
            "images": duplicate_records,
            "different_lesions": len(lesion_ids) > 1,
        }

        exact_duplicate_groups.append(group)

        if len(lesion_ids) > 1:
            cross_lesion_duplicate_groups.append(group)

    # --------------------------------------------------
    # 6. Count unique lesions
    # --------------------------------------------------

    unique_lesions = metadata["lesion_id"].nunique()

    # --------------------------------------------------
    # 7. Build validation checks
    # --------------------------------------------------

    checks = {

        "metadata_record_count": (
            len(metadata) == EXPECTED_IMAGE_COUNT
        ),

        "image_count": (
            len(image_files) == EXPECTED_IMAGE_COUNT
        ),

        "readable_images": (
            readable_images == EXPECTED_IMAGE_COUNT
        ),

        "no_missing_images": (
            len(missing_images) == 0
        ),

        "no_extra_images": (
            len(extra_images) == 0
        ),

        "class_distribution": (
            class_counts_match
        ),

        "all_images_rgb": (
            len(non_rgb_images) == 0
        ),

        "expected_dimensions": (
            len(unexpected_dimensions) == 0
        ),

        "no_inconsistent_lesions": (
            len(inconsistent_lesions) == 0
        ),

        "no_cross_lesion_duplicates": (
            len(cross_lesion_duplicate_groups) == 0
        ),
    }

    # --------------------------------------------------
    # 8. Return complete validation report
    # --------------------------------------------------

    return {

        "passed": all(checks.values()),

        "checks": checks,

        "counts": {

            "metadata_records": len(metadata),

            "images": len(image_files),

            "readable_images": readable_images,

            "corrupt_images": len(corrupt_images),

            "unique_lesions": unique_lesions,

            "class_distribution": class_distribution,

        },

        "image_properties": {

            "colour_distribution": dict(
                colour_distribution
            ),

            "dimension_distribution": {
                f"{width}x{height}": count
                for (width, height), count
                in dimension_distribution.items()
            },

            "unexpected_dimensions": unexpected_dimensions,

            "non_rgb_images": non_rgb_images,

        },

        "missing_images": missing_images,

        "extra_images": extra_images,

        "corrupt_files": corrupt_images,

        "inconsistent_lesions": inconsistent_lesions,

        "exact_duplicate_groups": exact_duplicate_groups,

        "cross_lesion_duplicate_groups": (
            cross_lesion_duplicate_groups
        ),

        "unique_content_hashes": len(hashes_to_images),

    }

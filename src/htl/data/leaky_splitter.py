
"""Image-level stratified split for the leakage demonstration."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from htl.utils.constants import CLASS_TO_IDX
from htl.utils.hashing import sha256_file


RANDOM_SEED = 42

SPLIT_COLUMNS = [
    "image_id",
    "lesion_id",
    "dx",
    "label",
    "split",
]


def create_leaky_demo_manifest(
    metadata: pd.DataFrame,
    output_path: str | Path,
    random_seed: int = RANDOM_SEED,
) -> dict:
    """
    Create an image-level stratified 70/15/15 split.

    Unlike the primary grouped split, this function does not
    group images by lesion_id.

    Returns a summary containing split counts, proportions,
    lesion overlap and manifest SHA-256.
    """

    # 1. Validate input
    required_columns = {
        "image_id",
        "lesion_id",
        "dx",
    }

    missing_columns = required_columns - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: {sorted(missing_columns)}"
        )

    if metadata.empty:
        raise ValueError("Metadata is empty.")

    if metadata[
        ["image_id", "lesion_id", "dx"]
    ].isnull().any().any():
        raise ValueError("Missing values found in required columns.")

    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found.")

    unknown_labels = set(metadata["dx"].unique()) - set(CLASS_TO_IDX)

    if unknown_labels:
        raise ValueError(
            f"Unknown diagnosis labels: {sorted(unknown_labels)}"
        )

    if set(metadata["dx"].unique()) != set(CLASS_TO_IDX):
        raise ValueError(
            "All seven HAM10000 classes must be present."
        )

    # 2. Prepare metadata
    working = metadata[
        ["image_id", "lesion_id", "dx"]
    ].copy().reset_index(drop=True)

    working["label"] = (
        working["dx"].map(CLASS_TO_IDX).astype(int)
    )

    indices = working.index.to_numpy()
    labels = working["dx"].to_numpy()

    # 3. First split: 70% train, 30% temporary
    train_indices, temporary_indices = train_test_split(
        indices,
        test_size=0.30,
        random_state=random_seed,
        stratify=labels,
    )

    # 4. Second split: 15% validation, 15% test
    temporary_labels = working.loc[
        temporary_indices, "dx"
    ].to_numpy()

    validation_indices, test_indices = train_test_split(
        temporary_indices,
        test_size=0.50,
        random_state=random_seed,
        stratify=temporary_labels,
    )

    # 5. Assign split labels
    split_assignment = {}

    for index in train_indices:
        split_assignment[index] = "train"

    for index in validation_indices:
        split_assignment[index] = "validation"

    for index in test_indices:
        split_assignment[index] = "test"

    working["split"] = pd.Series(split_assignment)

    # 6. Construct manifest
    manifest = working[SPLIT_COLUMNS].copy()

    manifest = manifest.sort_values(
        "image_id"
    ).reset_index(drop=True)

    # 7. Verify assignment completeness
    if len(manifest) != len(metadata):
        raise RuntimeError("Manifest row count mismatch.")

    if not manifest["image_id"].is_unique:
        raise RuntimeError("Duplicate image assignments found.")

    if manifest["split"].isnull().any():
        raise RuntimeError("Some images have no split assignment.")

    if set(manifest["image_id"]) != set(metadata["image_id"]):
        raise RuntimeError("Manifest image IDs do not match metadata.")

    # 8. Verify split sizes
    split_counts = manifest["split"].value_counts().to_dict()

    expected_splits = {"train", "validation", "test"}

    if set(split_counts) != expected_splits:
        raise RuntimeError("One or more splits are missing.")

    total = len(manifest)

    split_shares = {
        name: count / total
        for name, count in split_counts.items()
    }

    # 9. Calculate per-class proportions within each split
    class_distribution = {}

    for split_name in ("train", "validation", "test"):
        split_data = manifest[
            manifest["split"] == split_name
        ]

        counts = split_data["dx"].value_counts()

        class_distribution[split_name] = {
            class_name: int(counts.get(class_name, 0))
            for class_name in CLASS_TO_IDX
        }

    # 10. Measure lesion overlap between splits
    lesion_sets = {
        name: set(
            manifest.loc[
                manifest["split"] == name,
                "lesion_id",
            ]
        )
        for name in ("train", "validation", "test")
    }

    lesion_overlap = {
        "train_validation": len(
            lesion_sets["train"] & lesion_sets["validation"]
        ),
        "train_test": len(
            lesion_sets["train"] & lesion_sets["test"]
        ),
        "validation_test": len(
            lesion_sets["validation"] & lesion_sets["test"]
        ),
    }

    # 11. Save separate manifest
    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(output_path, index=False)

    manifest_hash = sha256_file(output_path)

    # 12. Return summary
    return {
        "seed": random_seed,
        "split_counts": split_counts,
        "split_shares": split_shares,
        "class_distribution": class_distribution,
        "lesion_overlap": lesion_overlap,
        "manifest_path": str(output_path),
        "manifest_sha256": manifest_hash,
    }

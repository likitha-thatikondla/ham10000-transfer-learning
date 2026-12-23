
"""
Grouped stratified splitting for HAM10000.

P1.3 protocol:
- StratifiedGroupKFold, K=7
- Shuffle enabled
- Initial random seed: 42
- Fold 0: test
- Fold 1: validation
- Folds 2-6: training
- Validation and test class-share band: 11.8%-16.8%
- Sequential fallback seeds: 43, 44, ...
- Split-size tolerance: approximately 71.4/14.3/14.3%, +/- 2 pp
- Output: split_manifest.csv and SHA-256

Group construction:
- All images from the same lesion stay together.
- Lesions connected by exact duplicate-image groups are merged.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from htl.utils.constants import CLASS_TO_IDX
from htl.utils.hashing import sha256_file


# ==================================================
# 1. FIXED SPLITTING CONFIGURATION
# ==================================================

N_SPLITS = 7

INITIAL_SEED = 42

MIN_CLASS_SHARE = 0.118
MAX_CLASS_SHARE = 0.168

EXPECTED_SPLIT_SHARES = {
    "train": 5 / 7,
    "validation": 1 / 7,
    "test": 1 / 7,
}

SPLIT_SIZE_TOLERANCE = 0.02

FOLD_TO_SPLIT = {
    0: "test",
    1: "validation",
    2: "train",
    3: "train",
    4: "train",
    5: "train",
    6: "train",
}

MANIFEST_COLUMNS = [
    "image_id",
    "lesion_id",
    "group_id",
    "dx",
    "label",
    "fold",
    "split",
]


# ==================================================
# 2. GROUP CONSTRUCTION
# ==================================================

def build_group_ids(
    metadata: pd.DataFrame,
    exact_duplicate_groups: list | None = None,
) -> pd.Series:
    """
    Build group IDs that prevent lesion and duplicate leakage.

    Images belonging to the same lesion receive the same group ID.

    If an exact duplicate group connects images from different
    lesions, those lesions are merged into one group.

    Args:
        metadata:
            DataFrame containing image_id and lesion_id.

        exact_duplicate_groups:
            Optional duplicate groups from the integrity validator.

            Expected structure:
            [
                {
                    "images": [
                        {"image_id": "...", "lesion_id": "..."},
                        {"image_id": "...", "lesion_id": "..."}
                    ]
                }
            ]

    Returns:
        Pandas Series of group IDs aligned with metadata rows.
    """

    lesion_ids = metadata["lesion_id"].astype(str).tolist()

    # Union-Find data structure.
    parent = {
        lesion_id: lesion_id
        for lesion_id in lesion_ids
    }

    def find(item):
        """Find the representative of a lesion group."""

        if parent[item] != item:
            parent[item] = find(parent[item])

        return parent[item]

    def union(first, second):
        """Merge two lesion groups."""

        root_first = find(first)
        root_second = find(second)

        if root_first == root_second:
            return

        # Lexicographically smaller root provides stable IDs.
        smaller, larger = sorted(
            [root_first, root_second]
        )

        parent[larger] = smaller

    # Map image IDs to their lesion IDs.
    image_to_lesion = dict(
        zip(
            metadata["image_id"].astype(str),
            lesion_ids,
        )
    )

    # Merge lesions connected by exact duplicate groups.
    for duplicate_group in exact_duplicate_groups or []:

        duplicate_images = duplicate_group.get("images", [])

        connected_lesions = set()

        for image_record in duplicate_images:

            image_id = str(image_record["image_id"])

            # Prefer the metadata mapping to avoid trusting
            # an externally supplied lesion ID.
            lesion_id = image_to_lesion.get(image_id)

            if lesion_id is None:
                continue

            connected_lesions.add(lesion_id)

        connected_lesions = sorted(connected_lesions)

        if len(connected_lesions) > 1:

            first_lesion = connected_lesions[0]

            for other_lesion in connected_lesions[1:]:
                union(first_lesion, other_lesion)

    # Resolve all connected components.
    group_ids = [
        find(lesion_id)
        for lesion_id in lesion_ids
    ]

    return pd.Series(
        group_ids,
        index=metadata.index,
        name="group_id",
    )


# ==================================================
# 3. CLASS-SHARE CALCULATION
# ==================================================

def calculate_class_shares(
    metadata: pd.DataFrame,
    selected_indices,
) -> dict:
    """
    Calculate each class's share assigned to a selected fold.

    Denominator:
        Total number of images belonging to that class
        in the complete dataset.
    """

    selected = metadata.iloc[selected_indices]

    total_counts = metadata["dx"].value_counts()
    selected_counts = selected["dx"].value_counts()

    shares = {}

    for class_name in CLASS_TO_IDX:

        total = int(total_counts.get(class_name, 0))

        selected_count = int(
            selected_counts.get(class_name, 0)
        )

        shares[class_name] = (
            selected_count / total
            if total > 0
            else 0.0
        )

    return shares


# ==================================================
# 4. CLASS-SHARE ACCEPTANCE CHECK
# ==================================================

def check_class_share_band(shares: dict) -> bool:
    """Check the 11.8%-16.8% class-share acceptance band."""

    return all(
        MIN_CLASS_SHARE <= share <= MAX_CLASS_SHARE
        for share in shares.values()
    )


# ==================================================
# 5. SPLIT-SIZE ACCEPTANCE CHECK
# ==================================================

def check_split_sizes(
    fold_indices: list,
    total_samples: int,
) -> tuple[bool, dict, dict]:
    """
    Check approximate 71.4/14.3/14.3 split sizes.

    Tolerance: +/- 2 percentage points.
    """

    counts = {
        "test": len(fold_indices[0]),
        "validation": len(fold_indices[1]),
        "train": sum(
            len(fold_indices[index])
            for index in range(2, N_SPLITS)
        ),
    }

    shares = {
        split_name: count / total_samples
        for split_name, count in counts.items()
    }

    accepted = all(
        abs(
            shares[split_name] - expected_share
        ) <= SPLIT_SIZE_TOLERANCE

        for split_name, expected_share
        in EXPECTED_SPLIT_SHARES.items()
    )

    return accepted, counts, shares


# ==================================================
# 6. PER-SPLIT CLASS DISTRIBUTION
# ==================================================

def calculate_split_class_shares(
    manifest: pd.DataFrame,
) -> dict:
    """Calculate per-class proportions within each split."""

    results = {}

    for split_name in ("train", "validation", "test"):

        split_data = manifest[
            manifest["split"] == split_name
        ]

        class_counts = (
            split_data["dx"].value_counts()
        )

        total = len(split_data)

        results[split_name] = {
            class_name: (
                int(class_counts.get(class_name, 0)) / total
                if total > 0
                else 0.0
            )
            for class_name in CLASS_TO_IDX
        }

    return results


# ==================================================
# 7. MAIN SPLITTER
# ==================================================

def create_split_manifest(
    metadata: pd.DataFrame,
    output_path: str | Path,
    initial_seed: int = INITIAL_SEED,
    max_attempts: int | None = None,
    exact_duplicate_groups: list | None = None,
) -> dict:
    """
    Create the grouped stratified seven-fold split manifest.

    Args:
        metadata:
            Validated HAM10000 metadata DataFrame.

        output_path:
            Destination for split_manifest.csv.

        initial_seed:
            Initial random seed. Defaults to 42.

        max_attempts:
            Maximum number of seeds to try.
            None means sequentially continue until accepted.

        exact_duplicate_groups:
            Duplicate groups returned by validate_dataset().
            Used to merge lesions connected by exact duplicates.

    Returns:
        Dictionary containing:
            accepted seed
            attempt log
            split counts
            fold counts
            class shares
            manifest path
            manifest SHA-256

    Raises:
        ValueError:
            If metadata or configuration is invalid.

        RuntimeError:
            If no acceptable split is found within max_attempts.
    """

    # --------------------------------------------------
    # 7.1 Validate input metadata
    # --------------------------------------------------

    required_columns = {
        "image_id",
        "lesion_id",
        "dx",
    }

    missing_columns = (
        required_columns - set(metadata.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing metadata columns: "
            f"{sorted(missing_columns)}"
        )

    if metadata.empty:
        raise ValueError("Metadata is empty.")

    if metadata[
        ["image_id", "lesion_id", "dx"]
    ].isnull().any().any():

        raise ValueError(
            "Missing values found in image_id, lesion_id or dx."
        )

    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found.")

    unknown_labels = (
        set(metadata["dx"].unique())
        - set(CLASS_TO_IDX)
    )

    if unknown_labels:
        raise ValueError(
            f"Unknown diagnosis labels: "
            f"{sorted(unknown_labels)}"
        )

    if set(metadata["dx"].unique()) != set(CLASS_TO_IDX):
        raise ValueError(
            "All seven HAM10000 classes must be present."
        )

    if max_attempts is not None and max_attempts < 1:
        raise ValueError(
            "max_attempts must be at least 1 or None."
        )

    # --------------------------------------------------
    # 7.2 Prepare metadata and labels
    # --------------------------------------------------

    working = metadata.copy().reset_index(drop=True)

    working["label"] = (
        working["dx"]
        .map(CLASS_TO_IDX)
        .astype(int)
    )

    working["group_id"] = build_group_ids(
        working,
        exact_duplicate_groups=exact_duplicate_groups,
    ).to_numpy()

    X = working["image_id"].to_numpy()
    y = working["label"].to_numpy()
    groups = working["group_id"].to_numpy()

    # Every class must have enough distinct groups for K folds.
    groups_per_class = (
        working.groupby("dx")["group_id"].nunique()
    )

    insufficient_classes = groups_per_class[
        groups_per_class < N_SPLITS
    ]

    if not insufficient_classes.empty:
        raise ValueError(
            "Insufficient distinct groups for seven-fold "
            f"splitting: {insufficient_classes.to_dict()}"
        )

    # --------------------------------------------------
    # 7.3 Sequential seed attempts
    # --------------------------------------------------

    attempt_log = []

    accepted_assignment = None
    accepted_seed = None

    accepted_shares = None
    accepted_size_counts = None
    accepted_size_shares = None

    attempt_number = 0

    while (
        max_attempts is None
        or attempt_number < max_attempts
    ):

        seed = initial_seed + attempt_number

        splitter = StratifiedGroupKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=seed,
        )

        fold_assignment = [-1] * len(working)

        fold_indices = []

        for fold_number, (_, validation_indices) in enumerate(
            splitter.split(X, y, groups)
        ):

            fold_indices.append(validation_indices)

            for index in validation_indices:
                fold_assignment[index] = fold_number

        if len(fold_indices) != N_SPLITS:
            raise RuntimeError(
                "The splitter did not generate seven folds."
            )

        if -1 in fold_assignment:
            raise RuntimeError(
                "Some images were not assigned to a fold."
            )

        # --------------------------------------------------
        # 7.4 Class-share acceptance
        # --------------------------------------------------

        test_shares = calculate_class_shares(
            working,
            fold_indices[0],
        )

        validation_shares = calculate_class_shares(
            working,
            fold_indices[1],
        )

        test_accepted = check_class_share_band(
            test_shares
        )

        validation_accepted = check_class_share_band(
            validation_shares
        )

        # --------------------------------------------------
        # 7.5 Split-size acceptance
        # --------------------------------------------------

        size_accepted, split_counts, split_shares = (
            check_split_sizes(
                fold_indices,
                len(working),
            )
        )

        accepted = (
            test_accepted
            and validation_accepted
            and size_accepted
        )

        # Record every attempted seed.
        attempt_log.append({

            "attempt": attempt_number + 1,

            "seed": seed,

            "test_class_shares": test_shares,

            "validation_class_shares": validation_shares,

            "test_accepted": test_accepted,

            "validation_accepted": validation_accepted,

            "split_size_accepted": size_accepted,

            "split_counts": split_counts,

            "split_shares": split_shares,

            "accepted": accepted,

        })

        print(
            f"Attempt {attempt_number + 1}: "
            f"seed={seed}, "
            f"test={test_accepted}, "
            f"validation={validation_accepted}, "
            f"split_size={size_accepted}"
        )

        if accepted:

            accepted_assignment = fold_assignment
            accepted_seed = seed

            accepted_shares = {
                "test": test_shares,
                "validation": validation_shares,
            }

            accepted_size_counts = split_counts
            accepted_size_shares = split_shares

            break

        attempt_number += 1

    # --------------------------------------------------
    # 7.6 Reject if no acceptable seed was found
    # --------------------------------------------------

    if accepted_assignment is None:

        last_seed = initial_seed + attempt_number - 1

        raise RuntimeError(
            f"No acceptable split found after "
            f"{attempt_number} attempts "
            f"(seeds {initial_seed} to {last_seed}). "
            "Review the split protocol. "
            "Do not silently widen acceptance limits."
        )

    # --------------------------------------------------
    # 7.7 Construct the split manifest
    # --------------------------------------------------

    manifest = working[
        [
            "image_id",
            "lesion_id",
            "group_id",
            "dx",
            "label",
        ]
    ].copy()

    manifest["fold"] = accepted_assignment

    manifest["split"] = (
        manifest["fold"].map(FOLD_TO_SPLIT)
    )

    manifest = manifest[MANIFEST_COLUMNS]

    # --------------------------------------------------
    # 7.8 Assignment completeness checks
    # --------------------------------------------------

    if len(manifest) != len(working):
        raise RuntimeError(
            "Manifest row count does not match metadata."
        )

    if manifest["image_id"].nunique() != len(working):
        raise RuntimeError(
            "An image was assigned more than once."
        )

    if manifest["fold"].isnull().any():
        raise RuntimeError(
            "Missing fold assignments found."
        )

    if manifest["split"].isnull().any():
        raise RuntimeError(
            "Missing split assignments found."
        )

    if set(manifest["fold"].unique()) != set(range(N_SPLITS)):
        raise RuntimeError(
            "The manifest does not contain all seven folds."
        )

    # --------------------------------------------------
    # 7.9 Group leakage checks across every split pair
    # --------------------------------------------------

    split_names = [
        "train",
        "validation",
        "test",
    ]

    group_sets = {
        split_name: set(
            manifest.loc[
                manifest["split"] == split_name,
                "group_id",
            ]
        )
        for split_name in split_names
    }

    for index, first_split in enumerate(split_names):

        for second_split in split_names[index + 1:]:

            overlap = (
                group_sets[first_split]
                & group_sets[second_split]
            )

            if overlap:
                raise RuntimeError(
                    f"Group leakage between {first_split} "
                    f"and {second_split}: "
                    f"{sorted(overlap)[:10]}"
                )

    # --------------------------------------------------
    # 7.10 Recheck accepted split sizes
    # --------------------------------------------------

    actual_counts = (
        manifest["split"].value_counts().to_dict()
    )

    if actual_counts != accepted_size_counts:
        raise RuntimeError(
            "Final manifest split counts differ from "
            "the accepted fold counts."
        )

    # --------------------------------------------------
    # 7.11 Calculate class shares within each split
    # --------------------------------------------------

    per_split_class_shares = (
        calculate_split_class_shares(manifest)
    )

    # --------------------------------------------------
    # 7.12 Save manifest and calculate SHA-256
    # --------------------------------------------------

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        output_path,
        index=False,
    )

    manifest_hash = sha256_file(output_path)

    # --------------------------------------------------
    # 7.13 Build summary
    # --------------------------------------------------

    fold_counts = (
        manifest["fold"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    return {

        "accepted": True,

        "seed": accepted_seed,

        "attempts": attempt_log,

        "class_shares": accepted_shares,

        "per_split_class_shares": per_split_class_shares,

        "split_counts": actual_counts,

        "split_shares": accepted_size_shares,

        "fold_counts": fold_counts,

        "group_count": int(
            manifest["group_id"].nunique()
        ),

        "manifest_path": str(output_path),

        "manifest_sha256": manifest_hash,

    }


"""
Metadata loading and basic schema validation for HAM10000.
"""

from pathlib import Path

import pandas as pd

from htl.utils.constants import CLASS_NAMES


REQUIRED_COLUMNS = (
    "lesion_id",
    "image_id",
    "dx",
    "dx_type",
    "age",
    "sex",
    "localization",
)


def load_metadata(csv_path: str | Path) -> pd.DataFrame:
    """
    Load HAM10000 metadata and validate its basic structure.

    Args:
        csv_path: Path to HAM10000_metadata.csv.

    Returns:
        Validated metadata DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns or metadata values are invalid.
    """
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {csv_path}")

    metadata = pd.read_csv(csv_path)

    # Check that all required columns are present.
    missing_columns = set(REQUIRED_COLUMNS) - set(metadata.columns)

    if missing_columns:
        raise ValueError(
            f"Metadata is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    # Retain only the columns specified by the project.
    metadata = metadata.loc[:, REQUIRED_COLUMNS].copy()

    # Check required identifiers and labels.
    required_values = ("lesion_id", "image_id", "dx")

    if metadata[list(required_values)].isnull().any().any():
        raise ValueError(
            "Missing values found in lesion_id, image_id or dx."
        )

    # Check for duplicate image identifiers.
    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image_id values found in metadata.")

    # Check that all diagnosis labels are recognised.
    unknown_labels = set(metadata["dx"].unique()) - set(CLASS_NAMES)

    if unknown_labels:
        raise ValueError(
            f"Unknown diagnosis labels found: {sorted(unknown_labels)}"
        )

    return metadata

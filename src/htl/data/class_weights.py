
"""Training-only inverse-square-root class weights for HAM10000."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from htl.utils.constants import CLASS_NAMES, CLASS_TO_IDX, NUM_CLASSES


DEFAULT_EXPONENT = 0.5


def calculate_class_weights(
    manifest,
    exponent=DEFAULT_EXPONENT,
    output_path=None,
):
    """
    Calculate normalized class weights using training records only.

    Raw weight:
        n_c ** (-exponent)

    Normalization:
        Expected weight under the training distribution = 1.

    Args:
        manifest: DataFrame or path to split_manifest.csv.
        exponent: Frequency exponent. Default is 0.5.
        output_path: Optional JSON output path.

    Returns:
        Dictionary containing counts, raw weights,
        normalized weights and metadata.
    """

    if not 0.0 <= exponent <= 1.0:
        raise ValueError(
            "exponent must be between 0.0 and 1.0."
        )

    # --------------------------------------------------------
    # 1. Load manifest
    # --------------------------------------------------------

    if isinstance(manifest, (str, Path)):
        manifest = pd.read_csv(manifest)

    if not isinstance(manifest, pd.DataFrame):
        raise TypeError(
            "manifest must be a pandas DataFrame or file path."
        )

    required_columns = {"dx", "split"}

    if not required_columns.issubset(manifest.columns):
        raise ValueError(
            f"Manifest must contain columns: "
            f"{sorted(required_columns)}"
        )

    # --------------------------------------------------------
    # 2. Select training records only
    # --------------------------------------------------------

    train_records = manifest.loc[
        manifest["split"] == "train"
    ].copy()

    if train_records.empty:
        raise ValueError(
            "No training records found in manifest."
        )

    if train_records["dx"].isna().any():
        raise ValueError(
            "Training records contain missing class labels."
        )

    unknown_classes = (
        set(train_records["dx"].astype(str))
        - set(CLASS_TO_IDX)
    )

    if unknown_classes:
        raise ValueError(
            f"Unknown training classes: "
            f"{sorted(unknown_classes)}"
        )

    # --------------------------------------------------------
    # 3. Calculate class counts
    # --------------------------------------------------------

    counts = (
        train_records["dx"]
        .value_counts()
        .reindex(CLASS_NAMES, fill_value=0)
        .astype(int)
    )

    if (counts <= 0).any():
        missing = counts[counts <= 0].index.tolist()

        raise ValueError(
            f"Training split has zero samples for: {missing}"
        )

    total_samples = int(counts.sum())

    # --------------------------------------------------------
    # 4. Calculate raw inverse-frequency weights
    # --------------------------------------------------------

    count_array = counts.to_numpy(dtype=np.float64)

    raw_weights = np.power(
        count_array,
        -exponent,
    )

    # --------------------------------------------------------
    # 5. Normalize expected training weight to 1
    # --------------------------------------------------------

    expected_raw_weight = float(
        np.sum(
            count_array * raw_weights
        ) / total_samples
    )

    normalized_weights = (
        raw_weights / expected_raw_weight
    )

    expected_normalized_weight = float(
        np.sum(
            count_array * normalized_weights
        ) / total_samples
    )

    # --------------------------------------------------------
    # 6. Build result
    # --------------------------------------------------------

    weights_by_class = {
        class_name: float(weight)
        for class_name, weight in zip(
            CLASS_NAMES,
            normalized_weights,
        )
    }

    raw_weights_by_class = {
        class_name: float(weight)
        for class_name, weight in zip(
            CLASS_NAMES,
            raw_weights,
        )
    }

    result = {
        "method": "inverse_sqrt_frequency",

        "exponent": float(exponent),

        "split_used": "train",

        "total_training_samples": total_samples,

        "class_order": list(CLASS_NAMES),

        "class_counts": {
            class_name: int(count)
            for class_name, count in counts.items()
        },

        "raw_weights": raw_weights_by_class,

        "normalized_weights": weights_by_class,

        "weights_list": [
            float(weight)
            for weight in normalized_weights
        ],

        "normalization": {
            "method": "training_distribution_expected_weight_equals_1",
            "expected_weight": expected_normalized_weight,
        },
    }

    # --------------------------------------------------------
    # 7. Optional JSON output
    # --------------------------------------------------------

    if output_path is not None:

        output_path = Path(output_path)

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                result,
                file,
                indent=2,
            )

        result["output_path"] = str(output_path)

    return result


def get_class_weights_tensor(
    weights_result,
    device=None,
):
    """
    Convert normalized weights into a PyTorch float32 tensor.

    The tensor follows CLASS_NAMES order.
    """

    weights = weights_result["weights_list"]

    if len(weights) != NUM_CLASSES:
        raise ValueError(
            f"Expected {NUM_CLASSES} weights, "
            f"received {len(weights)}."
        )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )

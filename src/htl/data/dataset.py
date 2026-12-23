
"""PyTorch Dataset for cached HAM10000 images."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset

from htl.data.test_access import require_test_permit
from htl.data.transforms import (
    DEFAULT_AUGMENTATION,
    get_train_transform,
    get_eval_transform,
)

from htl.utils.constants import (
    CLASS_TO_IDX,
    NUM_CLASSES,
)


VALID_SPLITS = {"train", "validation", "test"}

IMAGE_SIZE = 224


class HAM10000Dataset(Dataset):
    """
    Dataset for HAM10000 images stored in a NumPy cache.

    Returns:
        image: uint8 tensor (3, 224, 224), values 0-255.
        label: Integer class index.

    Normalization is intentionally performed separately
    after the batch is transferred to the GPU.
    """

    def __init__(
        self,
        cache_path: str | Path,
        index_path: str | Path,
        manifest_path: str | Path,
        split: str,
        transform=None,
        *,
        test_permit=None,
        resolution=IMAGE_SIZE,
        augmentation=None,
    ):

        self.cache_path = Path(cache_path)
        self.index_path = Path(index_path)
        self.manifest_path = Path(manifest_path)

        if split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split '{split}'. "
                f"Choose from {sorted(VALID_SPLITS)}."
            )
        if split == "test":
            require_test_permit(test_permit, self.manifest_path, self.index_path, self.cache_path)
            if transform is not None:
                raise ValueError("Test data requires the canonical evaluation transform.")

        self.split = split
        self.resolution = resolution
        self.augmentation = dict(DEFAULT_AUGMENTATION if augmentation is None else augmentation)

        # -------------------------------------------------
        # 1. Validate input files
        # -------------------------------------------------

        for path in (
            self.cache_path,
            self.index_path,
            self.manifest_path,
        ):
            if not path.is_file():
                raise FileNotFoundError(path)

        # -------------------------------------------------
        # 2. Load index and manifest
        # -------------------------------------------------

        index = pd.read_csv(self.index_path)
        manifest = pd.read_csv(self.manifest_path)

        required_index_columns = {
            "row",
            "image_id",
        }

        required_manifest_columns = {
            "image_id",
            "dx",
            "label",
            "split",
        }

        if not required_index_columns.issubset(index.columns):
            raise ValueError(
                "Cache index is missing required columns."
            )

        if not required_manifest_columns.issubset(
            manifest.columns
        ):
            raise ValueError(
                "Split manifest is missing required columns."
            )

        if index.empty:
            raise ValueError("Cache index is empty.")

        if manifest.empty:
            raise ValueError("Split manifest is empty.")

        # -------------------------------------------------
        # 3. Validate image IDs
        # -------------------------------------------------

        if index["image_id"].isna().any():
            raise ValueError(
                "Cache index contains missing image IDs."
            )

        if manifest["image_id"].isna().any():
            raise ValueError(
                "Manifest contains missing image IDs."
            )

        if index["image_id"].duplicated().any():
            raise ValueError(
                "Duplicate image IDs in cache index."
            )

        if manifest["image_id"].duplicated().any():
            raise ValueError(
                "Duplicate image IDs in manifest."
            )

        # -------------------------------------------------
        # 4. Validate cache row indices
        # -------------------------------------------------

        index_rows = pd.to_numeric(
            index["row"],
            errors="raise",
        )

        if not np.isfinite(index_rows.to_numpy(dtype=float)).all():
            raise ValueError(
                "Cache index contains non-finite row values."
            )

        if not np.equal(
            index_rows.to_numpy(dtype=float),
            np.floor(index_rows.to_numpy(dtype=float)),
        ).all():
            raise ValueError(
                "Cache row indices must be integers."
            )

        index_rows = index_rows.astype(np.int64)

        if (index_rows < 0).any():
            raise ValueError(
                "Cache index contains negative row indices."
            )

        if index_rows.duplicated().any():
            raise ValueError(
                "Multiple image IDs point to the same cache row."
            )

        expected_rows = np.arange(
            len(index),
            dtype=np.int64,
        )

        if not np.array_equal(
            np.sort(index_rows.to_numpy()),
            expected_rows,
        ):
            raise ValueError(
                "Cache row indices must cover the contiguous "
                "range 0 to N-1."
            )

        index = index.copy()
        index["row"] = index_rows

        # -------------------------------------------------
        # 5. Validate split values
        # -------------------------------------------------

        unknown_splits = (
            set(manifest["split"].dropna().astype(str))
            - VALID_SPLITS
        )

        if unknown_splits:
            raise ValueError(
                f"Unknown split values: {sorted(unknown_splits)}"
            )

        if manifest["split"].isna().any():
            raise ValueError(
                "Manifest contains missing split values."
            )

        # -------------------------------------------------
        # 6. Match manifest with cache index
        # -------------------------------------------------

        merged = manifest.merge(
            index[["image_id", "row"]],
            on="image_id",
            how="left",
            validate="one_to_one",
            indicator=True,
        )

        if not (merged["_merge"] == "both").all():
            missing = merged.loc[
                merged["_merge"] != "both",
                "image_id",
            ].tolist()

            raise ValueError(
                f"{len(missing)} manifest images missing "
                f"from cache index. Examples: {missing[:10]}"
            )

        if len(manifest) != len(index):
            raise ValueError(
                "Manifest and cache index have different "
                "numbers of records."
            )

        merged = merged.drop(columns="_merge")

        # -------------------------------------------------
        # 7. Select requested split
        # -------------------------------------------------

        self.records = (
            merged.loc[merged["split"] == split]
            .copy()
            .reset_index(drop=True)
        )

        if self.records.empty:
            raise ValueError(
                f"No records found for split '{split}'."
            )

        # -------------------------------------------------
        # 8. Validate class labels
        # -------------------------------------------------

        unknown_classes = (
            set(self.records["dx"].astype(str))
            - set(CLASS_TO_IDX)
        )

        if unknown_classes:
            raise ValueError(
                f"Unknown classes: {sorted(unknown_classes)}"
            )

        expected_labels = self.records["dx"].map(
            CLASS_TO_IDX
        )

        actual_labels = pd.to_numeric(
            self.records["label"],
            errors="raise",
        )

        if not np.isfinite(
            actual_labels.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                "Manifest contains non-finite labels."
            )

        if not np.equal(
            actual_labels.to_numpy(dtype=float),
            np.floor(actual_labels.to_numpy(dtype=float)),
        ).all():
            raise ValueError(
                "Manifest labels must be integers."
            )

        actual_labels = actual_labels.astype(int)

        if not np.array_equal(
            expected_labels.to_numpy(),
            actual_labels.to_numpy(),
        ):
            raise ValueError(
                "Class labels do not match CLASS_TO_IDX."
            )

        if not actual_labels.between(
            0,
            NUM_CLASSES - 1,
        ).all():
            raise ValueError(
                "Class labels fall outside the valid range."
            )

        self.labels = actual_labels.to_numpy(
            dtype=np.int64
        )

        self.rows = self.records["row"].to_numpy(
            dtype=np.int64
        )

        # -------------------------------------------------
        # 9. Load cache using memory mapping
        # -------------------------------------------------

        self.cache = np.load(
            self.cache_path,
            mmap_mode="r",
        )

        expected_shape = (
            len(index),
            self.resolution,
            self.resolution,
            3,
        )

        if self.cache.shape != expected_shape:
            raise ValueError(
                f"Unexpected cache shape: {self.cache.shape}; "
                f"expected {expected_shape}."
            )

        if self.cache.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 cache, got {self.cache.dtype}."
            )

        if self.rows.max() >= self.cache.shape[0]:
            raise ValueError(
                "Cache index references an invalid row."
            )

        # -------------------------------------------------
        # 10. Select transform
        # -------------------------------------------------

        self.uses_default_transform = transform is None
        if transform is not None:
            self.transform = transform

        elif split == "train":
            self.transform = get_train_transform(self.resolution, recipe=self.augmentation)

        else:
            self.transform = get_eval_transform()

    def __getstate__(self):
        # Spawned workers reopen the read-only mapping instead of pickling
        # the cache contents into every worker.
        state = self.__dict__.copy()
        del state["cache"]
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.cache = np.load(self.cache_path, mmap_mode="r")

    def __len__(self):
        return len(self.records)

    def sample_identity(self, index):
        """Return metadata from the same selected row used by __getitem__."""
        row = self.records.iloc[index]
        return row["image_id"], row["lesion_id"]

    def __getitem__(self, index):

        if index < 0 or index >= len(self):
            raise IndexError(
                f"Dataset index {index} is out of range."
            )

        cache_row = int(self.rows[index])

        # Copy read-only memory-mapped data.
        image_array = np.array(
            self.cache[cache_row],
            copy=True,
        )

        image = Image.fromarray(image_array)

        image_tensor = self.transform(image)

        if not isinstance(image_tensor, torch.Tensor):
            raise TypeError(
                "Transform must return a PyTorch tensor."
            )

        if image_tensor.shape != (
            3,
            self.resolution,
            self.resolution,
        ):
            raise ValueError(
                f"Unexpected transformed image shape: "
                f"{tuple(image_tensor.shape)}"
            )

        if image_tensor.dtype != torch.uint8:
            raise TypeError(
                "Dataset transform must return torch.uint8. "
                "Normalization must happen separately."
            )

        label = torch.tensor(
            int(self.labels[index]),
            dtype=torch.long,
        )

        return image_tensor, label

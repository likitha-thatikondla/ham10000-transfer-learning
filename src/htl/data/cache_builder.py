
"""Deterministic image cache builder for HAM10000."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from htl.utils.hashing import sha256_file


DEFAULT_RESOLUTION = 224
EXPECTED_ORIGINAL_SIZE = (600, 450)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def build_image_lookup(image_directories):
    """
    Build a lookup from image_id (filename without extension)
    to its actual image path.

    Raises an error if duplicate image IDs are found.
    """

    lookup = {}

    for directory in image_directories:
        directory = Path(directory)

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory does not exist: {directory}"
            )

        for path in sorted(directory.iterdir()):
            if not path.is_file():
                continue

            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image_id = path.stem

            if image_id in lookup:
                raise ValueError(
                    f"Duplicate image ID found: {image_id}"
                )

            lookup[image_id] = path

    return lookup


def build_image_cache(
    manifest_path,
    image_directories,
    output_path,
    index_output_path,
    resolution=DEFAULT_RESOLUTION,
):
    """
    Build a deterministic uint8 image cache.

    The input manifest row order is preserved.

    Processing:
        1. Read the input manifest.
        2. Locate images using image_id.
        3. Verify original dimensions.
        4. Convert images to RGB.
        5. Resize to the requested resolution using Lanczos.
        6. Store images in a preallocated NumPy array.
        7. Generate an index CSV.
        8. Calculate SHA-256 hashes.

    Returns cache shape, dtype, index path and SHA-256.
    """

    manifest_path = Path(manifest_path)
    output_path = Path(output_path)
    index_output_path = Path(index_output_path)

    # --------------------------------------------------
    # 1. Validate manifest path
    # --------------------------------------------------

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    if resolution <= 0:
        raise ValueError("Resolution must be positive.")

    manifest = pd.read_csv(manifest_path)

    required_columns = {"image_id"}

    missing_columns = required_columns - set(manifest.columns)

    if missing_columns:
        raise ValueError(
            f"Manifest missing columns: {sorted(missing_columns)}"
        )

    if manifest.empty:
        raise ValueError("Manifest is empty.")

    if manifest["image_id"].isnull().any():
        raise ValueError("Manifest contains missing image IDs.")

    if manifest["image_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate image IDs.")

    # --------------------------------------------------
    # 2. Build image lookup
    # --------------------------------------------------

    image_lookup = build_image_lookup(image_directories)

    missing_images = [
        image_id
        for image_id in manifest["image_id"]
        if image_id not in image_lookup
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} manifest images are missing. "
            f"Examples: {missing_images[:10]}"
        )

    # --------------------------------------------------
    # 3. Create output directories
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    index_output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # 4. Preallocate NumPy cache
    # --------------------------------------------------

    image_count = len(manifest)

    cache_shape = (
        image_count,
        resolution,
        resolution,
        3,
    )

    cache = np.lib.format.open_memmap(
        output_path,
        mode="w+",
        dtype=np.uint8,
        shape=cache_shape,
    )

    index_rows = []

    # --------------------------------------------------
    # 5. Process images in manifest order
    # --------------------------------------------------

    try:
        for position, row in enumerate(
            manifest.itertuples(index=False)
        ):
            image_id = row.image_id
            image_path = image_lookup[image_id]

            with Image.open(image_path) as image:

                original_size = image.size

                # Verify original dimensions.
                if original_size != EXPECTED_ORIGINAL_SIZE:
                    raise ValueError(
                        f"Unexpected dimensions for {image_id}: "
                        f"{original_size}; expected "
                        f"{EXPECTED_ORIGINAL_SIZE}"
                    )

                # Convert to RGB.
                image = image.convert("RGB")

                # Resize using Lanczos.
                image = image.resize(
                    (resolution, resolution),
                    resample=Image.Resampling.LANCZOS,
                )

                # Convert to uint8 NumPy array.
                image_array = np.asarray(
                    image,
                    dtype=np.uint8,
                )

                expected_shape = (
                    resolution,
                    resolution,
                    3,
                )

                if image_array.shape != expected_shape:
                    raise RuntimeError(
                        f"Unexpected array shape for {image_id}: "
                        f"{image_array.shape}"
                    )

                # Write directly into the preallocated cache.
                cache[position] = image_array

            # Record index using the TRD-defined schema.
            index_rows.append({
                "row": position,
                "image_id": image_id,
                "orig_width": original_size[0],
                "orig_height": original_size[1],
            })

            if (position + 1) % 500 == 0:
                print(
                    f"Processed {position + 1}/{image_count} images"
                )

        cache.flush()

    finally:
        del cache

    # --------------------------------------------------
    # 6. Save index CSV
    # --------------------------------------------------

    index = pd.DataFrame(
        index_rows,
        columns=[
            "row",
            "image_id",
            "orig_width",
            "orig_height",
        ],
    )

    index.to_csv(
        index_output_path,
        index=False,
    )

    # --------------------------------------------------
    # 7. Calculate SHA-256 hashes
    # --------------------------------------------------

    cache_hash = sha256_file(output_path)

    index_hash = sha256_file(index_output_path)

    # --------------------------------------------------
    # 8. Return build summary
    # --------------------------------------------------

    return {
        "image_count": image_count,
        "shape": cache_shape,
        "dtype": "uint8",
        "resolution": resolution,
        "cache_path": str(output_path),
        "index_path": str(index_output_path),
        "cache_sha256": cache_hash,
        "index_sha256": index_hash,
    }

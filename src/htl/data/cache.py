
"""Build a deterministic 224x224 uint8 image cache for HAM10000."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from htl.utils.hashing import sha256_file


IMAGE_SIZE = (224, 224)
EXPECTED_ORIGINAL_SIZE = (600, 450)


def build_image_cache(
    manifest_path: str | Path,
    image_directories: list[str | Path],
    output_directory: str | Path,
) -> dict:
    """
    Build a manifest-ordered RGB image cache.

    Outputs:
        cache_224.npy
        cache_224_index.csv
        cache_224.sha256
    """

    manifest_path = Path(manifest_path)
    output_directory = Path(output_directory)

    image_directories = [
        Path(directory) for directory in image_directories
    ]

    output_directory.mkdir(parents=True, exist_ok=True)

    # 1. Load and validate the split manifest.
    manifest = pd.read_csv(manifest_path)

    required_columns = {
        "image_id",
        "lesion_id",
        "group_id",
        "dx",
        "label",
        "fold",
        "split",
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    if manifest.empty:
        raise ValueError("Manifest is empty.")

    if manifest["image_id"].isna().any():
        raise ValueError("Manifest contains missing image IDs.")

    if manifest["image_id"].duplicated().any():
        raise ValueError("Manifest contains duplicate image IDs.")

    # 2. Build an image-ID to file-path lookup.
    image_lookup = {}

    for directory in image_directories:
        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory does not exist: {directory}"
            )

        for image_path in directory.glob("*.jpg"):
            if image_path.stem in image_lookup:
                raise ValueError(
                    f"Duplicate image file found: {image_path.stem}"
                )

            image_lookup[image_path.stem] = image_path

    # 3. Verify every manifest image exists.
    image_ids = manifest["image_id"].astype(str).tolist()

    missing_images = [
        image_id
        for image_id in image_ids
        if image_id not in image_lookup
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} manifest images are missing. "
            f"Examples: {missing_images[:10]}"
        )

    # 4. Preallocate a temporary NumPy array on disk.
    count = len(manifest)

    cache_path = output_directory / "cache_224.npy"
    temporary_cache_path = output_directory / "cache_224.tmp.npy"

    cache = np.lib.format.open_memmap(
        temporary_cache_path,
        mode="w+",
        dtype=np.uint8,
        shape=(count, 224, 224, 3),
    )

    index_records = []

    # 5. Process images in exact manifest order.
    try:
        for row, image_id in enumerate(image_ids):

            image_path = image_lookup[image_id]

            with Image.open(image_path) as image:

                original_width, original_height = image.size

                if image.size != EXPECTED_ORIGINAL_SIZE:
                    raise ValueError(
                        f"Unexpected dimensions for {image_id}: "
                        f"{image.size}; expected "
                        f"{EXPECTED_ORIGINAL_SIZE}"
                    )

                image = image.convert("RGB")

                image = image.resize(
                    IMAGE_SIZE,
                    resample=Image.Resampling.LANCZOS,
                )

                cache[row] = np.asarray(
                    image,
                    dtype=np.uint8,
                )

            index_records.append({
                "row": row,
                "image_id": image_id,
                "orig_width": original_width,
                "orig_height": original_height,
            })

            if (row + 1) % 500 == 0 or row + 1 == count:
                print(f"Processed {row + 1}/{count} images")

        cache.flush()

    finally:
        del cache

    # 6. Move the completed cache into its final location.
    temporary_cache_path.replace(cache_path)

    # 7. Save the cache index.
    index = pd.DataFrame(index_records)

    index_path = output_directory / "cache_224_index.csv"
    index.to_csv(index_path, index=False)

    # 8. Calculate and save the cache SHA-256.
    cache_hash = sha256_file(cache_path)

    checksum_path = output_directory / "cache_224.sha256"

    checksum_path.write_text(
        f"{cache_hash}  {cache_path.name}\n",
        encoding="utf-8",
    )

    return {
        "image_count": count,
        "cache_shape": [count, 224, 224, 3],
        "cache_dtype": "uint8",
        "cache_path": str(cache_path),
        "index_path": str(index_path),
        "checksum_path": str(checksum_path),
        "sha256": cache_hash,
    }

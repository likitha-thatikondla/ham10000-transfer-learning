
from pathlib import Path

import json

from htl.data.cache_builder import build_image_cache


DATASET_DIR = Path(
    r"C:\Users\likit\HAM10000_Dataset"
)

MANIFEST_PATH = Path(
    "reports/splits/split_manifest.csv"
)

IMAGE_DIRECTORIES = [
    DATASET_DIR / "HAM10000_images_part_1",
    DATASET_DIR / "HAM10000_images_part_2",
]

CACHE_PATH = Path(
    "cache/cache_224.npy"
)

INDEX_PATH = Path(
    "cache/cache_224_index.csv"
)


print("\nStarting HAM10000 image cache generation...")
print("Resolution: 224 × 224")
print("Color space: RGB")
print("Resampling: Lanczos")
print("Storage: uint8")
print("Manifest: grouped primary split")

result = build_image_cache(
    manifest_path=MANIFEST_PATH,
    image_directories=IMAGE_DIRECTORIES,
    output_path=CACHE_PATH,
    index_output_path=INDEX_PATH,
    resolution=224,
)

print("\n========== CACHE BUILD SUMMARY ==========")

print("Images:", result["image_count"])
print("Shape:", result["shape"])
print("Dtype:", result["dtype"])
print("Resolution:", result["resolution"])

print("\nCache:")
print("Path:", result["cache_path"])
print("SHA-256:", result["cache_sha256"])

print("\nIndex:")
print("Path:", result["index_path"])
print("SHA-256:", result["index_sha256"])

print("\n=========================================")

# Save a record of the cache build.
record_path = Path("reports/cache/cache_build_224.json")
record_path.parent.mkdir(parents=True, exist_ok=True)

record_path.write_text(
    json.dumps(result, indent=2),
    encoding="utf-8",
)

print("\nBuild record saved:", record_path)

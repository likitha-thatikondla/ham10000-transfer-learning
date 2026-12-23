
from pathlib import Path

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

# Original corrected cache
FIRST_CACHE = Path("cache/cache_224.npy")
FIRST_INDEX = Path("cache/cache_224_index.csv")

# Independent second build
SECOND_CACHE = Path("cache/cache_224_rebuild.npy")
SECOND_INDEX = Path("cache/cache_224_rebuild_index.csv")


print("\nStarting independent second cache build...")

second_result = build_image_cache(
    manifest_path=MANIFEST_PATH,
    image_directories=IMAGE_DIRECTORIES,
    output_path=SECOND_CACHE,
    index_output_path=SECOND_INDEX,
    resolution=224,
)


# --------------------------------------------------
# Compare hashes
# --------------------------------------------------

from htl.utils.hashing import sha256_file

first_cache_hash = sha256_file(FIRST_CACHE)
second_cache_hash = sha256_file(SECOND_CACHE)

first_index_hash = sha256_file(FIRST_INDEX)
second_index_hash = sha256_file(SECOND_INDEX)

cache_match = first_cache_hash == second_cache_hash
index_match = first_index_hash == second_index_hash


print("\n========== REPRODUCIBILITY RESULTS ==========")

print("\nCache SHA-256:")
print("First build: ", first_cache_hash)
print("Second build:", second_cache_hash)
print("Cache hashes match:", cache_match)

print("\nIndex SHA-256:")
print("First build: ", first_index_hash)
print("Second build:", second_index_hash)
print("Index hashes match:", index_match)

print("\nOverall reproducibility:", cache_match and index_match)

print("\n=============================================")

if not cache_match or not index_match:
    raise AssertionError(
        "Cache reproducibility verification failed."
    )

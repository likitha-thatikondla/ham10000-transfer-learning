
from pathlib import Path

from htl.data.leakage_audit import run_leakage_audit


DATASET_DIR = Path(
    r"C:\Users\likit\HAM10000_Dataset"
)

MANIFEST_PATH = Path(
    "reports/splits/split_manifest.csv"
)

CACHE_PATH = Path(
    "cache/cache_224.npy"
)

CACHE_INDEX_PATH = Path(
    "cache/cache_224_index.csv"
)

IMAGE_DIRECTORIES = [
    DATASET_DIR / "HAM10000_images_part_1",
    DATASET_DIR / "HAM10000_images_part_2",
]

OUTPUT_DIRECTORY = Path(
    "reports/leakage_audit"
)


print("\nStarting HAM10000 leakage audit...")

result = run_leakage_audit(
    manifest_path=MANIFEST_PATH,
    cache_path=CACHE_PATH,
    cache_index_path=CACHE_INDEX_PATH,
    image_directories=IMAGE_DIRECTORIES,
    output_directory=OUTPUT_DIRECTORY,
)

print("\n========== LEAKAGE AUDIT SUMMARY ==========")

print("Manifest rows:", result["manifest_rows"])
print("Cache rows:", result["cache_rows"])

print("\nExact duplicate groups:")
print(result["exact_duplicate_groups"])

print(
    "Exact cross-split duplicate groups:",
    result["exact_cross_split_duplicate_groups"],
)

print("\nLesion overlap:")

for pair, count in result["lesion_overlap"].items():
    print(f"  {pair}: {count}")

print("\npHash calibration best threshold:")
print(result["phash_calibration_best_threshold"])

print("\npHash screening threshold:")
print(result["phash_screening_threshold"])

print("\nCalibration F1:")
print(result["phash_calibration"]["best_f1"])

print(
    "\nNear-duplicate candidate pairs:",
    result["near_duplicate_candidate_pairs"],
)

print("\nCandidate pairs by comparison:")

for pair, count in result[
    "near_duplicate_pairs_by_comparison"
].items():
    print(f"  {pair}: {count}")

print("\nCandidate files:")

for pair, path in result["candidate_files"].items():
    print(f"  {pair}: {path}")

print(
    "\nNearest-neighbour report:",
    result["nearest_neighbour_file"],
)

print("\nReports saved to:", OUTPUT_DIRECTORY)

print("\n===========================================")

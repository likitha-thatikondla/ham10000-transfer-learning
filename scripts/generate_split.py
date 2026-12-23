
import json
from pathlib import Path

import pandas as pd

from htl.data.splitter import create_split_manifest


# --------------------------------------------------
# Paths
# --------------------------------------------------

DATASET_DIR = Path(
    r"C:\Users\likit\HAM10000_Dataset"
)

METADATA_PATH = DATASET_DIR / "HAM10000_metadata.csv"

DUPLICATE_REPORT_PATH = (
    DATASET_DIR / "lesion_duplicate_validation.json"
)

OUTPUT_PATH = Path(
    "reports/splits/split_manifest.csv"
)


# --------------------------------------------------
# Load metadata
# --------------------------------------------------

print("\nLoading HAM10000 metadata...")

metadata = pd.read_csv(METADATA_PATH)

print(f"Metadata records: {len(metadata)}")


# --------------------------------------------------
# Load duplicate-validation report
# --------------------------------------------------

print("\nLoading duplicate-validation report...")

with open(DUPLICATE_REPORT_PATH, "r", encoding="utf-8") as file:
    duplicate_report = json.load(file)

exact_duplicate_groups = duplicate_report["exact_duplicate_groups"]

cross_lesion_groups = duplicate_report["cross_lesion_duplicate_groups"]

print(f"Exact duplicate groups: {len(exact_duplicate_groups)}")
print(f"Cross-lesion duplicate groups: {len(cross_lesion_groups)}")


# --------------------------------------------------
# Generate grouped stratified split
# --------------------------------------------------

print("\nGenerating grouped stratified 7-fold split...")
print("Initial seed: 42")
print("Maximum attempts: 10")

result = create_split_manifest(
    metadata=metadata,
    output_path=OUTPUT_PATH,
    initial_seed=42,
    max_attempts=10,
    exact_duplicate_groups=exact_duplicate_groups,
)


# --------------------------------------------------
# Display results
# --------------------------------------------------

print("\n========== SPLIT GENERATION SUMMARY ==========")

print(f"Accepted: {result['accepted']}")
print(f"Accepted seed: {result['seed']}")
print(f"Attempts: {len(result['attempts'])}")

print(f"\nTotal groups: {result['group_count']}")

print("\nSplit counts:")
for split_name, count in result["split_counts"].items():
    print(f"  {split_name}: {count}")

print("\nSplit proportions:")
for split_name, share in result["split_shares"].items():
    print(f"  {split_name}: {share:.4%}")

print("\nPer-class acceptance shares:")

for split_name, class_shares in result["class_shares"].items():
    print(f"\n{split_name.upper()}:")

    for class_name, share in class_shares.items():
        print(f"  {class_name}: {share:.4%}")

print("\nManifest:")
print(f"  Path: {result['manifest_path']}")
print(f"  SHA-256: {result['manifest_sha256']}")

print("\n==============================================")

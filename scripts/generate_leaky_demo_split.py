
from pathlib import Path

import pandas as pd

from htl.data.leaky_splitter import create_leaky_demo_manifest


DATASET_DIR = Path(
    r"C:\Users\likit\HAM10000_Dataset"
)

METADATA_PATH = DATASET_DIR / "HAM10000_metadata.csv"

OUTPUT_PATH = Path(
    "reports/splits/split_leaky_demo.csv"
)


print("\nLoading HAM10000 metadata...")

metadata = pd.read_csv(METADATA_PATH)

print(f"Metadata records: {len(metadata)}")

print("\nGenerating image-level stratified split...")
print("Random seed: 42")
print("Target proportions: 70% / 15% / 15%")

result = create_leaky_demo_manifest(
    metadata=metadata,
    output_path=OUTPUT_PATH,
    random_seed=42,
)

print("\n========== LEAKY-DEMO SPLIT SUMMARY ==========")

print(f"Seed: {result['seed']}")

print("\nSplit counts:")
for name, count in result["split_counts"].items():
    print(f"  {name}: {count}")

print("\nSplit proportions:")
for name, share in result["split_shares"].items():
    print(f"  {name}: {share:.4%}")

print("\nLesion overlap between splits:")
for name, count in result["lesion_overlap"].items():
    print(f"  {name}: {count}")

print("\nManifest:")
print(f"  Path: {result['manifest_path']}")
print(f"  SHA-256: {result['manifest_sha256']}")

print("\n==============================================")

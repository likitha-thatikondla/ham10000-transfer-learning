
import csv
import hashlib
import json
from collections import defaultdict, Counter
from pathlib import Path

BASE_DIR = Path.home() / "HAM10000_Dataset"
METADATA_PATH = BASE_DIR / "HAM10000_metadata.csv"

IMAGE_DIRS = [
    BASE_DIR / "HAM10000_images_part_1",
    BASE_DIR / "HAM10000_images_part_2",
]

# 1. Read metadata
with open(METADATA_PATH, newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print("Metadata records:", len(rows))

# 2. Check whether each lesion has exactly one diagnosis
lesion_diagnoses = defaultdict(set)
lesion_images = defaultdict(list)

for row in rows:
    lesion_diagnoses[row["lesion_id"]].add(row["dx"])
    lesion_images[row["lesion_id"]].append(row["image_id"])

inconsistent_lesions = {
    lesion: sorted(diagnoses)
    for lesion, diagnoses in lesion_diagnoses.items()
    if len(diagnoses) != 1
}

print("Unique lesions:", len(lesion_diagnoses))
print("Lesions with multiple diagnoses:", len(inconsistent_lesions))

# 3. Check dx_type distribution and missing ages
dx_type_counts = Counter(row["dx_type"] for row in rows)
missing_age = sum(not row["age"].strip() for row in rows)

print("dx_type distribution:", dict(dx_type_counts))
print("Missing age values:", missing_age)

# 4. Compute exact SHA-256 hashes of all images
metadata_by_id = {row["image_id"]: row for row in rows}

hash_to_images = defaultdict(list)
processed = 0

for directory in IMAGE_DIRS:
    for image_path in sorted(directory.glob("*.jpg")):
        digest = hashlib.sha256()

        with open(image_path, "rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)

        image_id = image_path.stem
        row = metadata_by_id.get(image_id)

        hash_to_images[digest.hexdigest()].append({
            "image_id": image_id,
            "lesion_id": row["lesion_id"] if row else None,
            "dx": row["dx"] if row else None,
        })

        processed += 1

        if processed % 500 == 0:
            print(f"Hashed {processed} images")

# 5. Identify exact duplicate groups
duplicate_groups = [
    {
        "sha256": digest,
        "images": images,
        "different_lesions": len({
            item["lesion_id"] for item in images
        }) > 1,
    }
    for digest, images in hash_to_images.items()
    if len(images) > 1
]

cross_lesion_duplicates = [
    group for group in duplicate_groups
    if group["different_lesions"]
]

# 6. Save report
report = {
    "metadata_records": len(rows),
    "unique_lesions": len(lesion_diagnoses),
    "lesions_with_multiple_diagnoses": inconsistent_lesions,
    "dx_type_distribution": dict(dx_type_counts),
    "missing_age_values": missing_age,
    "images_hashed": processed,
    "unique_content_hashes": len(hash_to_images),
    "exact_duplicate_groups": duplicate_groups,
    "cross_lesion_duplicate_groups": cross_lesion_duplicates,
}

output = BASE_DIR / "lesion_duplicate_validation.json"

with open(output, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=4)

print("\n========== FINAL VALIDATION ==========")
print("Unique lesions:", len(lesion_diagnoses))
print("Inconsistent lesions:", len(inconsistent_lesions))
print("Images hashed:", processed)
print("Unique content hashes:", len(hash_to_images))
print("Exact duplicate groups:", len(duplicate_groups))
print("Cross-lesion duplicate groups:", len(cross_lesion_duplicates))
print("Report saved:", output)

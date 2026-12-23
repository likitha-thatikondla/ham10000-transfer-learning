
import csv
import hashlib
import json
from collections import Counter
from datetime import date
from pathlib import Path

# --------------------------------------------------
# PATHS AND PROVENANCE
# --------------------------------------------------

BASE_DIR = Path.home() / "HAM10000_Dataset"

ARCHIVE_PATH = Path.home() / "Downloads" / "archive (3).zip"

OUTPUT_PATH = BASE_DIR / "data_manifest.json"

KAGGLE_URL = (
    "https://www.kaggle.com/datasets/"
    "kmader/skin-cancer-mnist-ham10000"
)

ORIGINAL_DOI = "10.7910/DVN/DBW86T"

RETRIEVAL_DATE = "2026-12-08"

# SHA-256 obtained from your PowerShell verification
ARCHIVE_SHA256 = (
    "9C3FFFBA9A8522470472D13216CF2D4DF"
    "7F3634880E5FF4BA6F0BA52DAF5EBAD"
)

# Licence is deliberately not asserted until verified.
LICENSE_STATUS = "PENDING_VERIFICATION"

LABEL_ORDER = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}

IMAGE_DIRS = [
    BASE_DIR / "HAM10000_images_part_1",
    BASE_DIR / "HAM10000_images_part_2",
]

METADATA_PATH = BASE_DIR / "HAM10000_metadata.csv"

# --------------------------------------------------
# HASH FUNCTION
# --------------------------------------------------

def calculate_sha256(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# --------------------------------------------------
# LOAD AND VALIDATE METADATA
# --------------------------------------------------

with open(
    METADATA_PATH,
    newline="",
    encoding="utf-8"
) as file:
    metadata = list(csv.DictReader(file))

class_counts = Counter(row["dx"] for row in metadata)

lesion_diagnoses = {}

for row in metadata:
    lesion_id = row["lesion_id"]
    lesion_diagnoses.setdefault(lesion_id, set()).add(row["dx"])

inconsistent_lesions = [
    lesion_id
    for lesion_id, diagnoses in lesion_diagnoses.items()
    if len(diagnoses) != 1
]

# --------------------------------------------------
# FILE RECORDS
# --------------------------------------------------

file_records = []

# Original downloaded archive
file_records.append({
    "name": ARCHIVE_PATH.name,
    "bytes": ARCHIVE_PATH.stat().st_size,
    "sha256": ARCHIVE_SHA256,
    "source_url": KAGGLE_URL,
    "source_doi": ORIGINAL_DOI,
    "retrieval_date": RETRIEVAL_DATE,
    "licence": LICENSE_STATUS,
})

# Metadata CSV
file_records.append({
    "name": METADATA_PATH.name,
    "bytes": METADATA_PATH.stat().st_size,
    "sha256": calculate_sha256(METADATA_PATH),
    "source_url": KAGGLE_URL,
    "source_doi": ORIGINAL_DOI,
    "retrieval_date": RETRIEVAL_DATE,
    "licence": LICENSE_STATUS,
})

# Individual original JPEG images
image_hashes = {}

image_count = 0

for directory in IMAGE_DIRS:
    images = sorted(directory.glob("*.jpg"))

    print(f"\nHashing {directory.name}: {len(images)} images")

    for index, image_path in enumerate(images, start=1):
        image_hash = calculate_sha256(image_path)

        image_hashes[image_path.stem] = image_hash

        file_records.append({
            "name": image_path.name,
            "bytes": image_path.stat().st_size,
            "sha256": image_hash,
            "source_url": KAGGLE_URL,
            "source_doi": ORIGINAL_DOI,
            "retrieval_date": RETRIEVAL_DATE,
            "licence": LICENSE_STATUS,
        })

        image_count += 1

        if index % 500 == 0:
            print(f"Processed {index} images")

# --------------------------------------------------
# DUPLICATE SUMMARY
# --------------------------------------------------

hash_counts = Counter(image_hashes.values())

duplicate_groups = sum(
    count > 1 for count in hash_counts.values()
)

# --------------------------------------------------
# VALIDATION REPORT REFERENCES
# --------------------------------------------------

validation_report = BASE_DIR / "image_validation_report.json"
lesion_report = BASE_DIR / "lesion_duplicate_validation.json"

# --------------------------------------------------
# FINAL MANIFEST
# --------------------------------------------------

manifest = {
    "dataset": {
        "name": "HAM10000",
        "description": (
            "A collection of dermatoscopic images "
            "of pigmented skin lesions."
        ),
        "source": "Kaggle mirror",
        "source_url": KAGGLE_URL,
        "original_source": "Harvard Dataverse",
        "original_doi": ORIGINAL_DOI,
        "retrieval_date": RETRIEVAL_DATE,
        "licence_status": LICENSE_STATUS,
    },

    "label_order": LABEL_ORDER,

    "counts": {
        "metadata_records": len(metadata),
        "images": image_count,
        "unique_lesions": len(lesion_diagnoses),
        "classes": len(class_counts),
        "class_distribution": dict(class_counts),
        "unique_content_hashes": len(hash_counts),
        "exact_duplicate_groups": duplicate_groups,
        "inconsistent_lesions": len(inconsistent_lesions),
    },

    "validation": {
        "readable_images": 10015,
        "corrupt_images": 0,
        "image_dimensions": "600x450",
        "color_mode": "RGB",
        "missing_images": 0,
        "unreferenced_images": 0,
        "cross_lesion_duplicate_groups": 0,
        "image_validation_report": validation_report.name,
        "lesion_validation_report": lesion_report.name,
    },

    "files": file_records,
}

# --------------------------------------------------
# SAVE
# --------------------------------------------------

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(manifest, file, indent=4)

print("\n========== MANIFEST GENERATED ==========")
print("Metadata records:", len(metadata))
print("Images:", image_count)
print("Unique lesions:", len(lesion_diagnoses))
print("Classes:", len(class_counts))
print("Unique hashes:", len(hash_counts))
print("Duplicate groups:", duplicate_groups)
print("Inconsistent lesions:", len(inconsistent_lesions))
print("Files recorded:", len(file_records))
print("Manifest:", OUTPUT_PATH)

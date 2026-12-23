
from pathlib import Path
from collections import Counter
from PIL import Image
import json

BASE_DIR = Path.home() / "HAM10000_Dataset"

IMAGE_DIRS = [
    BASE_DIR / "HAM10000_images_part_1",
    BASE_DIR / "HAM10000_images_part_2",
]

total = 0
readable = 0
corrupt = []
dimension_counts = Counter()
mode_counts = Counter()
unexpected_dimensions = []

for directory in IMAGE_DIRS:
    images = sorted(directory.glob("*.jpg"))

    print(f"\nChecking: {directory.name}")
    print(f"Images found: {len(images)}")

    for image_path in images:
        total += 1

        try:
            # Verify the JPEG structure
            with Image.open(image_path) as img:
                img.verify()

            # Reopen and inspect decoded image
            with Image.open(image_path) as img:
                img.load()

                dimensions = img.size
                mode = img.mode

                readable += 1
                dimension_counts[str(dimensions)] += 1
                mode_counts[mode] += 1

                if dimensions != (600, 450):
                    unexpected_dimensions.append({
                        "image": image_path.name,
                        "dimensions": dimensions
                    })

        except Exception as error:
            corrupt.append({
                "image": image_path.name,
                "error": str(error)
            })

        if total % 500 == 0:
            print(f"Processed {total} images")

report = {
    "total_images": total,
    "readable_images": readable,
    "corrupt_images": len(corrupt),
    "dimension_distribution": dict(dimension_counts),
    "color_mode_distribution": dict(mode_counts),
    "unexpected_dimensions": unexpected_dimensions,
    "corrupt_files": corrupt
}

output = BASE_DIR / "image_validation_report.json"

with open(output, "w") as f:
    json.dump(report, f, indent=4)

print("\n========== VALIDATION SUMMARY ==========")
print("Total images:", total)
print("Readable images:", readable)
print("Corrupt images:", len(corrupt))
print("Dimensions:", dict(dimension_counts))
print("Color modes:", dict(mode_counts))
print("Unexpected dimensions:", len(unexpected_dimensions))
print("Report saved:", output)


from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

# Project paths
DATA_DIRS = [
    Path(r"C:\Users\likit\HAM10000_Dataset\HAM10000_images_part_1"),
    Path(r"C:\Users\likit\HAM10000_Dataset\HAM10000_images_part_2"),
]

AUDIT_DIR = Path(
    r"C:\Users\likit\HAM10000_Dataset\reports\leakage_audit"
)

CSV_PATH = AUDIT_DIR / "phash_candidates_test_vs_validation.csv"
OUTPUT_PATH = AUDIT_DIR / "distance2_test_vs_validation_review.png"

# Load the highest-priority candidate pairs
df = pd.read_csv(CSV_PATH)
df = df[df["hamming_distance"] == 2].drop_duplicates(
    subset=["query_image_id", "reference_image_id"]
)

# Build image lookup
image_lookup = {}

for directory in DATA_DIRS:
    for path in directory.glob("*"):
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            image_lookup[path.stem] = path

# Contact sheet dimensions
image_width = 220
image_height = 165
label_height = 65
row_height = image_height + label_height
sheet_width = image_width * 2 + 30
sheet_height = row_height * len(df) + 20

sheet = Image.new("RGB", (sheet_width, sheet_height), "white")
draw = ImageDraw.Draw(sheet)

for i, row in enumerate(df.itertuples(index=False)):
    y = 10 + i * row_height

    query_id = row.query_image_id
    reference_id = row.reference_image_id

    query_path = image_lookup.get(query_id)
    reference_path = image_lookup.get(reference_id)

    if query_path is None or reference_path is None:
        raise FileNotFoundError(
            f"Image not found: {query_id} or {reference_id}"
        )

    query_image = Image.open(query_path).convert("RGB")
    reference_image = Image.open(reference_path).convert("RGB")

    query_image.thumbnail((image_width, image_height))
    reference_image.thumbnail((image_width, image_height))

    sheet.paste(query_image, (10, y))
    sheet.paste(reference_image, (image_width + 20, y))

    draw.text(
        (10, y + image_height + 5),
        f"QUERY: {query_id}\nLesion: {row.query_lesion_id}",
        fill="black",
    )

    draw.text(
        (image_width + 20, y + image_height + 5),
        f"REFERENCE: {reference_id}\nLesion: {row.reference_lesion_id}",
        fill="black",
    )

    draw.text(
        (sheet_width - 25, y + 5),
        f"D={row.hamming_distance}",
        fill="red",
    )

sheet.save(OUTPUT_PATH)

print("Unique candidate pairs:", len(df))
print("Contact sheet saved to:", OUTPUT_PATH)

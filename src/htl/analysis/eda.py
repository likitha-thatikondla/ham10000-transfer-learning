
"""Descriptive exploratory data analysis for HAM10000."""
import matplotlib.pyplot as plt
import math
from PIL import Image
from pathlib import Path
from collections import Counter
import pandas as pd
from htl.utils.constants import CLASS_NAMES

SPLITS = ("train", "validation", "test")


def load_eda_data(metadata_path, manifest_path):
    """Load validated metadata and join it to the split manifest."""

    metadata = pd.read_csv(metadata_path)
    manifest = pd.read_csv(manifest_path)

    required_metadata = {
        "lesion_id",
        "image_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
    }

    required_manifest = {
        "image_id",
        "split",
    }

    if not required_metadata.issubset(metadata.columns):
        raise ValueError(
            "Metadata is missing required columns."
        )

    if not required_manifest.issubset(manifest.columns):
        raise ValueError(
            "Split manifest is missing required columns."
        )

    if metadata["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in metadata.")

    if manifest["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in manifest.")

    merged = metadata.merge(
        manifest[["image_id", "split"]],
        on="image_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError(
            "Some metadata records are missing from the split manifest."
        )

    merged = merged.drop(columns="_merge")

    if merged["split"].isna().any():
        raise ValueError("Missing split assignments.")

    if set(merged["split"]) != set(SPLITS):
        raise ValueError(
            f"Unexpected split values: {set(merged['split'])}"
        )

    return merged


def generate_eda_1(data, output_dir):
    """
    EDA-1: Class counts and proportions,
    overall and separately for each split.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []

    for split_name in ("overall", *SPLITS):

        if split_name == "overall":
            subset = data
        else:
            subset = data.loc[data["split"] == split_name]

        counts = subset["dx"].value_counts()

        for class_name in sorted(data["dx"].unique()):

            count = int(counts.get(class_name, 0))

            rows.append({
                "split": split_name,
                "class": class_name,
                "count": count,
                "share": (
                    count / len(subset)
                    if len(subset) else 0.0
                ),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        output_dir / "EDA-1_class_distribution.csv",
        index=False,
    )

    return result


def generate_eda_2(data, output_dir):
    """
    EDA-2: Missing-value counts and proportions,
    overall and separately for each split.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_columns = [
        "lesion_id",
        "image_id",
        "dx",
        "dx_type",
        "age",
        "sex",
        "localization",
    ]

    rows = []

    for split_name in ("overall", *SPLITS):

        if split_name == "overall":
            subset = data
        else:
            subset = data.loc[data["split"] == split_name]

        total = len(subset)

        for column in metadata_columns:

            missing_count = int(
                subset[column].isna().sum()
            )

            rows.append({
                "split": split_name,
                "column": column,
                "total_records": total,
                "missing_count": missing_count,
                "missing_share": (
                    missing_count / total
                    if total else 0.0
                ),
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        output_dir / "EDA-2_missing_values.csv",
        index=False,
    )

    return result


def run_basic_eda(metadata_path, manifest_path, output_dir):
    """Generate EDA-1 and EDA-2."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = load_eda_data(
        metadata_path,
        manifest_path,
    )

    class_distribution = generate_eda_1(
        data,
        output_dir,
    )

    missing_values = generate_eda_2(
        data,
        output_dir,
    )

    print("\n========== EDA-1: CLASS DISTRIBUTION ==========")
    print(
        class_distribution[
            class_distribution["split"] == "overall"
        ].to_string(index=False)
    )

    print("\n========== EDA-2: MISSING VALUES ==========")
    print(
        missing_values[
            missing_values["split"] == "overall"
        ].to_string(index=False)
    )

    print("\nGenerated:")
    print(output_dir / "EDA-1_class_distribution.csv")
    print(output_dir / "EDA-2_missing_values.csv")

    return {
        "records": len(data),
        "class_distribution": class_distribution,
        "missing_values": missing_values,
    }

# ============================================================
# EDA-3: AGE, SEX AND LOCALIZATION DISTRIBUTIONS
# ============================================================

def generate_eda_3(data, output_dir):
    """
    EDA-3:
    1. Age summary statistics and histogram.
    2. Sex distribution overall and by diagnosis.
    3. Localization distribution overall and by diagnosis.

    Uses descriptive metadata only.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # A. AGE SUMMARY
    # --------------------------------------------------------

    age = pd.to_numeric(
        data["age"],
        errors="coerce",
    )

    age_summary = pd.DataFrame([{
        "total_records": len(age),
        "available_values": int(age.notna().sum()),
        "missing_values": int(age.isna().sum()),
        "mean": float(age.mean()),
        "median": float(age.median()),
        "std": float(age.std()),
        "min": float(age.min()),
        "q25": float(age.quantile(0.25)),
        "q75": float(age.quantile(0.75)),
        "max": float(age.max()),
    }])

    age_summary.to_csv(
        output_dir / "EDA-3_age_summary.csv",
        index=False,
    )

    # Age histogram.
    plt.figure(figsize=(9, 5))

    plt.hist(
        age.dropna(),
        bins=20,
        edgecolor="black",
    )

    plt.title("HAM10000 Age Distribution")
    plt.xlabel("Age (years)")
    plt.ylabel("Number of images")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output_dir / "EDA-3_age_distribution.png",
        dpi=150,
    )

    plt.close()

    # --------------------------------------------------------
    # B. SEX DISTRIBUTION
    # --------------------------------------------------------

    sex_overall = (
        data["sex"]
        .fillna("Missing")
        .value_counts()
        .rename_axis("sex")
        .reset_index(name="count")
    )

    sex_overall["share"] = (
        sex_overall["count"] / len(data)
    )

    sex_by_diagnosis = (
        data.assign(
            sex=data["sex"].fillna("Missing")
        )
        .groupby(["dx", "sex"], observed=True)
        .size()
        .reset_index(name="count")
    )

    sex_by_diagnosis["share_within_class"] = (
        sex_by_diagnosis["count"]
        / sex_by_diagnosis.groupby("dx")["count"].transform("sum")
    )

    sex_overall.to_csv(
        output_dir / "EDA-3_sex_distribution.csv",
        index=False,
    )

    sex_by_diagnosis.to_csv(
        output_dir / "EDA-3_sex_by_diagnosis.csv",
        index=False,
    )

    # --------------------------------------------------------
    # C. LOCALIZATION DISTRIBUTION
    # --------------------------------------------------------

    localization_overall = (
        data["localization"]
        .fillna("Missing")
        .value_counts()
        .rename_axis("localization")
        .reset_index(name="count")
    )

    localization_overall["share"] = (
        localization_overall["count"] / len(data)
    )

    localization_by_diagnosis = (
        data.assign(
            localization=data["localization"].fillna("Missing")
        )
        .groupby(
            ["dx", "localization"],
            observed=True,
        )
        .size()
        .reset_index(name="count")
    )

    localization_by_diagnosis["share_within_class"] = (
        localization_by_diagnosis["count"]
        / localization_by_diagnosis.groupby("dx")["count"].transform("sum")
    )

    localization_overall.to_csv(
        output_dir / "EDA-3_localization_distribution.csv",
        index=False,
    )

    localization_by_diagnosis.to_csv(
        output_dir / "EDA-3_localization_by_diagnosis.csv",
        index=False,
    )

    # --------------------------------------------------------
    # D. DISPLAY SUMMARY
    # --------------------------------------------------------

    print("\n========== EDA-3: AGE SUMMARY ==========")
    print(age_summary.to_string(index=False))

    print("\n========== EDA-3: SEX DISTRIBUTION ==========")
    print(sex_overall.to_string(index=False))

    print("\n========== EDA-3: LOCALIZATION DISTRIBUTION ==========")
    print(localization_overall.to_string(index=False))

    print("\nEDA-3 outputs generated successfully.")

    return {
        "age_summary": age_summary,
        "sex_overall": sex_overall,
        "sex_by_diagnosis": sex_by_diagnosis,
        "localization_overall": localization_overall,
        "localization_by_diagnosis": localization_by_diagnosis,
    }

# ============================================================
# EDA-4: REPRESENTATIVE TRAINING IMAGES
# ============================================================

def generate_eda_4(
    manifest_path,
    image_directories,
    output_dir,
    samples_per_class=8,
    seed=42,
):
    """
    Generate a representative image grid using training images only.

    Selects a fixed number of images per class using a fixed seed.

    Output:
        EDA-4_representative_training_images.png

    Validation and test images are never selected.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_path)

    required_columns = {
        "image_id",
        "dx",
        "split",
    }

    if not required_columns.issubset(manifest.columns):
        raise ValueError(
            "Manifest is missing required columns."
        )

    if manifest["image_id"].duplicated().any():
        raise ValueError("Duplicate image IDs in manifest.")

    # --------------------------------------------------------
    # 1. Select training records only
    # --------------------------------------------------------

    train_data = manifest.loc[
        manifest["split"] == "train"
    ].copy()

    if train_data.empty:
        raise ValueError("Training split is empty.")

    # --------------------------------------------------------
    # 2. Build image ID -> file path lookup
    # --------------------------------------------------------

    image_lookup = {}

    for directory in map(Path, image_directories):

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory does not exist: {directory}"
            )

        for path in directory.glob("*.jpg"):

            if path.stem in image_lookup:
                raise ValueError(
                    f"Duplicate image ID: {path.stem}"
                )

            image_lookup[path.stem] = path

    # --------------------------------------------------------
    # 3. Select fixed number of images per class
    # --------------------------------------------------------

    selected_records = []

    for class_name in CLASS_NAMES:

        class_data = train_data.loc[
            train_data["dx"] == class_name
        ]

        if len(class_data) < samples_per_class:
            raise ValueError(
                f"Class {class_name} has only "
                f"{len(class_data)} training images."
            )

        selected = class_data.sample(
            n=samples_per_class,
            random_state=seed,
        )

        selected_records.extend(
            selected.to_dict(orient="records")
        )

    # --------------------------------------------------------
    # 4. Verify all selected images belong to training
    # --------------------------------------------------------

    selected_ids = {
        record["image_id"]
        for record in selected_records
    }

    train_ids = set(
        train_data["image_id"].astype(str)
    )

    selected_ids = set(
        map(str, selected_ids)
    )

    if not selected_ids.issubset(train_ids):
        raise AssertionError(
            "Non-training image selected."
        )

    if len(selected_records) != (
        len(CLASS_NAMES) * samples_per_class
    ):
        raise AssertionError(
            "Unexpected number of selected images."
        )

    # --------------------------------------------------------
    # 5. Generate image grid
    # --------------------------------------------------------

    rows = len(CLASS_NAMES)
    columns = samples_per_class

    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(16, 13),
    )

    for row_index, class_name in enumerate(CLASS_NAMES):

        class_records = [
            record
            for record in selected_records
            if record["dx"] == class_name
        ]

        for col_index, record in enumerate(class_records):

            image_id = str(record["image_id"])

            image_path = image_lookup.get(image_id)

            if image_path is None:
                raise FileNotFoundError(
                    f"Image not found: {image_id}"
                )

            with Image.open(image_path) as image:
                image = image.convert("RGB")

                ax = axes[row_index, col_index]

                ax.imshow(image)

                ax.set_title(
                    image_id,
                    fontsize=7,
                )

                ax.axis("off")

        # Class label on the first column.
        axes[row_index, 0].set_ylabel(
            class_name,
            fontsize=11,
            rotation=0,
            labelpad=35,
        )

    fig.suptitle(
        "HAM10000: Representative Training Images",
        fontsize=15,
    )

    plt.tight_layout(rect=(0, 0, 1, 0.97))

    output_path = (
        output_dir
        / "EDA-4_representative_training_images.png"
    )

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(fig)

    # --------------------------------------------------------
    # 6. Save selected image IDs for reproducibility
    # --------------------------------------------------------

    selection_path = (
        output_dir
        / "EDA-4_selected_image_ids.csv"
    )

    pd.DataFrame([
        {
            "image_id": record["image_id"],
            "class": record["dx"],
            "split": record["split"],
        }
        for record in selected_records
    ]).to_csv(
        selection_path,
        index=False,
    )

    print("\n========== EDA-4 VERIFICATION ==========")

    print("Training records:", len(train_data))
    print("Classes:", rows)
    print("Images per class:", samples_per_class)
    print("Total selected images:", len(selected_records))
    print("Selection seed:", seed)
    print("All selected images from training split: PASS")

    print("\nImage grid saved:", output_path)
    print("Selection manifest saved:", selection_path)

    return {
        "selected_count": len(selected_records),
        "samples_per_class": samples_per_class,
        "seed": seed,
        "output_path": str(output_path),
        "selection_path": str(selection_path),
    }

# ============================================================
# EDA-5: IMAGE DIMENSIONS AND COLOUR MODES
# ============================================================

def generate_eda_5(image_directories, output_dir):
    """
    Analyze dimensions and colour modes of all HAM10000 images.

    Does not modify images.

    Generates:
        EDA-5_image_dimensions.csv
        EDA-5_color_modes.csv
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dimension_counts = Counter()
    mode_counts = Counter()
    total_images = 0
    unreadable_images = []

    for directory in map(Path, image_directories):

        if not directory.is_dir():
            raise FileNotFoundError(
                f"Image directory does not exist: {directory}"
            )

        for image_path in sorted(directory.glob("*.jpg")):

            try:
                with Image.open(image_path) as image:

                    width, height = image.size
                    mode = image.mode

                    dimension_counts[
                        (width, height)
                    ] += 1

                    mode_counts[mode] += 1

                    total_images += 1

            except Exception as error:

                unreadable_images.append({
                    "image_id": image_path.stem,
                    "error": str(error),
                })

    if total_images == 0:
        raise ValueError("No readable images were found.")

    # --------------------------------------------------------
    # A. Dimension frequency
    # --------------------------------------------------------

    dimension_rows = []

    for (width, height), count in sorted(
        dimension_counts.items()
    ):

        dimension_rows.append({
            "width": width,
            "height": height,
            "dimensions": f"{width}x{height}",
            "count": count,
            "share": count / total_images,
        })

    dimension_df = pd.DataFrame(dimension_rows)

    dimension_df.to_csv(
        output_dir / "EDA-5_image_dimensions.csv",
        index=False,
    )

    # --------------------------------------------------------
    # B. Colour-mode frequency
    # --------------------------------------------------------

    mode_rows = []

    for mode, count in sorted(mode_counts.items()):

        mode_rows.append({
            "color_mode": mode,
            "count": count,
            "share": count / total_images,
        })

    mode_df = pd.DataFrame(mode_rows)

    mode_df.to_csv(
        output_dir / "EDA-5_color_modes.csv",
        index=False,
    )

    # --------------------------------------------------------
    # C. Verification and summary
    # --------------------------------------------------------

    expected_dimensions = (600, 450)

    expected_dimension_count = dimension_counts.get(
        expected_dimensions,
        0,
    )

    rgb_count = mode_counts.get("RGB", 0)

    print("\n========== EDA-5 RESULTS ==========")

    print("Total readable images:", total_images)
    print("Unreadable images:", len(unreadable_images))

    print("\nDimension frequency:")
    print(dimension_df.to_string(index=False))

    print("\nColour-mode frequency:")
    print(mode_df.to_string(index=False))

    print("\n========== EDA-5 VERIFICATION ==========")

    print(
        "All images 600x450:",
        expected_dimension_count == total_images,
    )

    print(
        "All images RGB:",
        rgb_count == total_images,
    )

    print(
        "No unreadable images:",
        len(unreadable_images) == 0,
    )

    if unreadable_images:
        pd.DataFrame(unreadable_images).to_csv(
            output_dir / "EDA-5_unreadable_images.csv",
            index=False,
        )

    return {
        "total_images": total_images,
        "unreadable_count": len(unreadable_images),
        "dimension_distribution": dimension_df,
        "color_mode_distribution": mode_df,
        "all_600x450": expected_dimension_count == total_images,
        "all_rgb": rgb_count == total_images,
    }

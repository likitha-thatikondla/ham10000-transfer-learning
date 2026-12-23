
from pathlib import Path
import json

import pandas as pd


MANIFEST_PATH = Path(
    "reports/splits/split_manifest.csv"
)

OUTPUT_PATH = Path(
    "reports/leakage_audit/class_proportions.csv"
)

SUMMARY_PATH = Path(
    "reports/leakage_audit/leakage_audit_summary.json"
)

LOWER_BOUND = 0.118
UPPER_BOUND = 0.168

manifest = pd.read_csv(MANIFEST_PATH)

required_columns = {"image_id", "dx", "split"}

if not required_columns.issubset(manifest.columns):
    raise ValueError("Split manifest is missing required columns.")

if manifest.empty:
    raise ValueError("Split manifest is empty.")

if manifest["image_id"].duplicated().any():
    raise ValueError("Duplicate image IDs found.")

expected_splits = {"train", "validation", "test"}

if set(manifest["split"].unique()) != expected_splits:
    raise ValueError("Unexpected split names.")

overall_counts = manifest["dx"].value_counts()

split_counts = (
    manifest.groupby(["dx", "split"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=["train", "validation", "test"], fill_value=0)
)

rows = []

for class_name, total_count in overall_counts.items():

    for split_name in ["train", "validation", "test"]:

        count = int(
            split_counts.loc[class_name, split_name]
        )

        share = count / int(total_count)

        if split_name in {"validation", "test"}:
            accepted = LOWER_BOUND <= share <= UPPER_BOUND
        else:
            accepted = None

        rows.append({
            "dx": class_name,
            "split": split_name,
            "class_total": int(total_count),
            "split_count": count,
            "class_share_in_split": share,
            "acceptance_check": accepted,
        })

report = pd.DataFrame(rows)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(OUTPUT_PATH, index=False)

validation_test = report[
    report["split"].isin(["validation", "test"])
]

all_accepted = bool(
    validation_test["acceptance_check"].all()
)

summary = json.loads(
    SUMMARY_PATH.read_text(encoding="utf-8")
)

summary["class_proportion_audit"] = {
    "metric": "split_count / total_count_for_each_class",
    "lower_bound": LOWER_BOUND,
    "upper_bound": UPPER_BOUND,
    "validation_test_all_accepted": all_accepted,
    "failed_rows": int(
        validation_test["acceptance_check"].eq(False).sum()
    ),
    "report_file": "class_proportions.csv",
}

SUMMARY_PATH.write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8",
)

print("\n========== T-19.4 RESULTS ==========")
print(report.to_string(index=False))
print("\nValidation/test class shares accepted:", all_accepted)
print("Failed class/split checks:", summary[
    "class_proportion_audit"
]["failed_rows"])
print("\nReport:", OUTPUT_PATH)
print("===================================")

if not all_accepted:
    raise AssertionError(
        "Some validation/test class shares are outside 11.8%-16.8%."
    )

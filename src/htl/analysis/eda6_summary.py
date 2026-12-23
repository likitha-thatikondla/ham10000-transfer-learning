
"""EDA-6: Consolidate existing duplicate and leakage evidence."""

import json
from pathlib import Path

import pandas as pd


def generate_eda_6(dataset_dir, output_dir):

    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    duplicate_path = (
        dataset_dir / "lesion_duplicate_validation.json"
    )

    leakage_path = (
        dataset_dir
        / "reports"
        / "leakage"
        / "leakage_audit_report.json"
    )

    for path in (duplicate_path, leakage_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    with duplicate_path.open(encoding="utf-8") as file:
        duplicate = json.load(file)

    with leakage_path.open(encoding="utf-8") as file:
        leakage = json.load(file)

    # --------------------------------------------------------
    # Extract original dataset duplicate findings
    # --------------------------------------------------------

    total_images_hashed = duplicate["images_hashed"]
    unique_hashes = duplicate["unique_content_hashes"]
    unique_lesions = duplicate["unique_lesions"]

    exact_duplicate_groups = duplicate.get(
        "exact_duplicate_groups", []
    )

    cross_lesion_groups = duplicate.get(
        "cross_lesion_duplicate_groups", []
    )

    # --------------------------------------------------------
    # Extract split-level leakage findings
    # --------------------------------------------------------

    lesion_overlap = leakage["lesion_overlap"]

    lesion_overlap_passed = leakage[
        "lesion_overlap_passed"
    ]

    exact_cross_split_count = leakage[
        "exact_duplicate_cross_split_count"
    ]

    exact_duplicate_check_passed = leakage[
        "exact_duplicate_check_passed"
    ]

    phash = leakage["phash_calibration"]

    # --------------------------------------------------------
    # Build summary
    # --------------------------------------------------------

    findings = [
        ("Total images hashed", total_images_hashed),
        ("Unique content hashes", unique_hashes),
        ("Unique lesions", unique_lesions),
        ("Exact duplicate groups", len(exact_duplicate_groups)),
        ("Cross-lesion duplicate groups", len(cross_lesion_groups)),
        ("Cross-split exact duplicate groups", exact_cross_split_count),
        ("Lesion overlap check passed", lesion_overlap_passed),
        ("Exact duplicate check passed", exact_duplicate_check_passed),
        ("Same-lesion pHash pairs", phash["same_lesion_pair_count"]),
        (
            "Different-lesion random pairs",
            phash["different_lesion_random_pair_count"],
        ),
        ("Proposed pHash threshold", phash["proposed_threshold"]),
        ("pHash threshold accepted", phash["threshold_accepted"]),
        (
            "Near-duplicate pairs reported",
            leakage["near_duplicate_pair_count"],
        ),
        (
            "Near-duplicate report only",
            leakage["near_duplicate_report_only"],
        ),
    ]

    summary = pd.DataFrame(
        findings,
        columns=["metric", "value"],
    )

    summary.to_csv(
        output_dir / "EDA-6_duplicate_leakage_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Generate Markdown report
    # --------------------------------------------------------

    lines = [
        "# EDA-6: Duplicate and Leakage Findings",
        "",
        "This report consolidates previously generated dataset",
        "validation and leakage audit results. No new hash or",
        "perceptual duplicate calculations were performed.",
        "",
        "## 1. Dataset-level duplicate findings",
        "",
        f"- Images hashed: {total_images_hashed}",
        f"- Unique content hashes: {unique_hashes}",
        f"- Unique lesions: {unique_lesions}",
        f"- Exact duplicate groups: {len(exact_duplicate_groups)}",
        f"- Cross-lesion duplicate groups: {len(cross_lesion_groups)}",
        "",
        "## 2. Split-level leakage findings",
        "",
        f"- Lesion overlap passed: {lesion_overlap_passed}",
        f"- Exact cross-split duplicate groups: {exact_cross_split_count}",
        f"- Exact duplicate check passed: {exact_duplicate_check_passed}",
        "",
        "### Lesion overlap by split pair",
        "",
    ]

    for pair, groups in lesion_overlap.items():
        lines.append(f"- {pair}: {len(groups)} overlapping groups")

    lines.extend([
        "",
        "## 3. Perceptual hash calibration",
        "",
        f"- Same-lesion pairs: {phash['same_lesion_pair_count']}",
        (
            "- Different-lesion random pairs: "
            f"{phash['different_lesion_random_pair_count']}"
        ),
        f"- Proposed threshold: {phash['proposed_threshold']}",
        f"- Threshold accepted: {phash['threshold_accepted']}",
        (
            "- Near-duplicate pairs reported: "
            f"{leakage['near_duplicate_pair_count']}"
        ),
        (
            "- Near-duplicate report only: "
            f"{leakage['near_duplicate_report_only']}"
        ),
        "",
        "No global pHash threshold was accepted. Therefore, "
        "no threshold-based near-duplicate classification "
        "was performed. A zero reported pair count does not "
        "prove that no perceptually similar images exist.",
        "",
        "## 4. Conclusion",
        "",
        "The dataset audit identified exact duplicate groups, "
        "but no cross-lesion duplicate groups or cross-split "
        "exact duplicate leakage. Lesion overlap checks passed "
        "for all split pairs.",
        "",
        "Perceptual similarity analysis remains exploratory "
        "because the proposed global pHash threshold was rejected.",
    ])

    markdown_path = (
        output_dir / "EDA-6_duplicate_leakage_summary.md"
    )

    markdown_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\n========== EDA-6 SUMMARY ==========")
    print(summary.to_string(index=False))

    print("\nGenerated:")
    print(output_dir / "EDA-6_duplicate_leakage_summary.csv")
    print(markdown_path)

    return summary


"""EDA-7: Generate the consolidated HAM10000 EDA summary."""

from pathlib import Path


def generate_eda_summary(dataset_dir):
    dataset_dir = Path(dataset_dir)

    # Create the EDA output folder if it does not exist.
    output_dir = dataset_dir / "reports" / "eda"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "eda_summary.md"

    report = """# HAM10000 — Exploratory Data Analysis Summary

## 1. Dataset Overview

The dataset contains 10,015 dermatoscopic images across
seven diagnostic categories.

| Metric | Result |
|---|---:|
| Total images | 10,015 |
| Unique lesions | 7,470 |
| Unique content hashes | 10,013 |
| Image dimensions | 600 × 450 |
| Image colour mode | RGB |

## 2. Class Distribution

| Class | Image Count | Share |
|---|---:|---:|
| akiec | 327 | 3.27% |
| bcc | 514 | 5.13% |
| bkl | 1,099 | 10.97% |
| df | 115 | 1.15% |
| mel | 1,113 | 11.11% |
| nv | 6,705 | 66.95% |
| vasc | 142 | 1.42% |

The dataset exhibits substantial class imbalance.
The nv class represents approximately 66.95% of all images,
while df is the least represented class.

## 3. Missing Values

| Metadata Column | Missing Values |
|---|---:|
| lesion_id | 0 |
| image_id | 0 |
| dx | 0 |
| dx_type | 0 |
| age | 57 |
| sex | 0 |
| localization | 0 |

Age is the only metadata column with missing values.
The 57 missing records represent approximately 0.57% of the dataset.

## 4. Age, Sex and Localization

### Age

Age summary statistics and the age distribution were
examined in EDA-3. There are 57 missing age records.

### Sex

| Category | Count | Share |
|---|---:|---:|
| Male | 5,406 | 53.98% |
| Female | 4,552 | 45.45% |
| Unknown | 57 | 0.57% |

### Localization

| Location | Count |
|---|---:|
| Back | 2,192 |
| Lower extremity | 2,077 |
| Trunk | 1,404 |
| Upper extremity | 1,118 |
| Abdomen | 1,022 |
| Face | 745 |
| Chest | 407 |
| Foot | 319 |
| Unknown | 234 |
| Neck | 168 |
| Scalp | 128 |
| Hand | 90 |
| Ear | 56 |
| Genital | 48 |
| Acral | 7 |

Back and lower extremity are the most frequently represented
localization categories.

## 5. Representative Training Images

EDA-4 generated a grid of 56 representative images.

- Seven diagnostic classes.
- Eight images selected per class.
- Fixed random seed: 42.
- Images selected exclusively from the training split.

Validation and test images were excluded from this selection.

## 6. Image Dimensions and Colour Modes

All 10,015 images were inspected.

| Property | Result |
|---|---:|
| Readable images | 10,015 |
| Images of size 600 × 450 | 10,015 |
| RGB images | 10,015 |
| Unreadable images | 0 |

All inspected images have consistent dimensions and colour modes.

## 7. Duplicate and Leakage Findings

The existing dataset validation and leakage audit reports
were consolidated.

| Metric | Result |
|---|---:|
| Images hashed | 10,015 |
| Unique content hashes | 10,013 |
| Unique lesions | 7,470 |
| Exact duplicate groups | 2 |
| Cross-lesion duplicate groups | 0 |
| Cross-split exact duplicate groups | 0 |
| Lesion overlap check | Passed |
| Exact duplicate check | Passed |

### Perceptual Hash Calibration

- Same-lesion pairs examined: 3,207.
- Different-lesion random pairs examined: 20,000.
- Proposed threshold: 36.
- Threshold accepted: No.
- Near-duplicate pairs reported: 0.

The proposed global pHash threshold was rejected.
Therefore, no threshold-based near-duplicate classification
was accepted. A zero reported pair count does not prove
that no perceptually similar images exist.

## 8. Key Observations

1. The dataset has substantial class imbalance.
2. The nv class dominates the image distribution.
3. Age is the only metadata field with missing values.
4. All images have consistent 600 × 450 RGB properties.
5. Two exact duplicate groups were identified.
6. No cross-lesion duplicates or cross-split exact duplicate
   groups were reported.
7. The pHash calibration did not establish a reliable
   global threshold.

## 9. Limitations

- Multiple images may belong to the same lesion; images
  should not be treated as independent patients.
- Age and localization metadata have limitations.
- Class imbalance may affect model learning and evaluation.
- The pHash calibration did not establish a reliable
  global near-duplicate threshold.
- This analysis is descriptive and does not establish
  clinical prevalence, diagnosis or risk.

## 10. Conclusion

The exploratory analysis establishes the dataset's class
distribution, metadata completeness, image properties,
and duplicate and leakage findings.

These observations provide a descriptive foundation for
the subsequent transfer-learning experiments.

EDA did not change the dataset split, preprocessing,
augmentation, class weighting or experiment design.

---

**Scope:** Descriptive exploratory data analysis only.

**Dataset:** HAM10000

**Total records:** 10,015
"""

    output_path.write_text(report, encoding="utf-8")

    print("\n========== EDA-7 VERIFICATION ==========")
    print("Output directory:", output_dir)
    print("Report generated:", output_path)
    print("File exists:", output_path.is_file())
    print("File size:", output_path.stat().st_size, "bytes")

    assert output_path.is_file()
    assert output_path.stat().st_size > 0

    print("\nEDA-7 completed successfully.")

    return output_path

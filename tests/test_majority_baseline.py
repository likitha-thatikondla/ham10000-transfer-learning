import csv
import json

import numpy as np
import pytest
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from htl.eval.baseline import score_majority, write_majority_baseline
from htl.utils.constants import CLASS_NAMES
from htl.utils.hashing import sha256_file


def test_t08_14_analytic_ham_imbalance_agrees_with_sklearn():
    counts = np.array([234, 366, 785, 82, 795, 4789, 102])
    labels = np.repeat(np.arange(7), [46, 72, 158, 16, 159, 960, 20])
    report = score_majority(counts, labels)
    majority = report["majority_label"]
    assert majority == 5 and report["majority_class"] == "nv"
    p = np.mean(labels == majority)
    always = np.full(len(labels), majority)
    assert report["scores"]["accuracy"] == pytest.approx(p)
    assert report["scores"]["majority_precision"] == pytest.approx(p)
    assert report["scores"]["majority_recall"] == 1
    assert report["scores"]["majority_f1"] == pytest.approx(2 * p / (1 + p))
    assert report["scores"]["macro_f1"] == pytest.approx(2 * p / (7 * (1 + p)))
    assert report["scores"]["macro_f1"] == pytest.approx(f1_score(labels, always, average="macro"))
    assert report["scores"]["balanced_accuracy"] == pytest.approx(balanced_accuracy_score(labels, always))
    np.testing.assert_array_equal(report["confusion_matrix"], confusion_matrix(labels, always, labels=range(7)))


def test_majority_is_train_only_with_ties_and_missing_classes():
    report = score_majority([0, 9, 9, 2, 0, 0, 0], [5, 5, 5, 2])
    assert report["majority_class"] == "bcc"
    assert report["scores"]["accuracy"] == report["scores"]["majority_recall"] == 0
    assert report["scores"]["balanced_accuracy"] == report["scores"]["macro_f1"] == 0
    assert report["normalized_confusion_matrix"][1] == [0] * 7
    supported = score_majority([0, 9, 9, 2, 0, 0, 0], [1, 1, 2])
    assert supported["scores"]["balanced_accuracy"] == 0.5


@pytest.mark.parametrize("counts", [[0] * 7, [1] * 6, [1] * 6 + [-1], [1.] * 7])
def test_rejects_invalid_training_counts(counts):
    with pytest.raises(ValueError, match="training counts"):
        score_majority(counts, [0])


def test_baseline_reporting_manifest_provenance_and_unavailable_probabilities(tmp_path):
    manifest = tmp_path / "split.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image_id", "lesion_id", "label", "split"))
        writer.writerows([
            ("ti1", "tl1", 1, "train"), ("ti2", "tl2", 1, "train"),
            ("vi1", "vl1", 5, "validation"), ("vi2", "vl2", 5, "validation"),
            ("vi3", "vl3", 1, "validation"),
            ("unused", "", "invalid", "test"),
        ])
    report = write_majority_baseline(manifest, tmp_path)
    output = tmp_path / "majority_baseline.json"
    before = output.read_bytes()
    assert report == json.loads(before)
    assert report["split"] == "validation" and report["sample_count"] == 3
    assert report["majority_class"] == "bcc"
    assert sum(report["training_class_counts"].values()) == 2
    assert report["split_manifest_sha256"] == sha256_file(manifest)
    assert all(report["scores"][key] is None for key in ("nll", "macro_auroc", "macro_average_precision"))
    write_majority_baseline(manifest, tmp_path)
    assert output.read_bytes() == before

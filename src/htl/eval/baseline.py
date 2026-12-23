"""Analytic majority-class report on the validation split."""

import math
from pathlib import Path

import numpy as np

from htl.eval.artifacts import json_metrics, manifest_members, write_json
from htl.eval.metrics import compute_label_metrics
from htl.utils.constants import CLASS_NAMES, NUM_CLASSES
from htl.utils.hashing import sha256_file


def score_majority(training_counts, validation_labels):
    counts = np.asarray(training_counts)
    if (counts.shape != (NUM_CLASSES,) or counts.dtype.kind not in "iu"
            or np.any(counts < 0) or not np.any(counts)):
        raise ValueError("Expected seven nonnegative training counts with a positive total.")
    majority = int(counts.argmax())
    labels = np.asarray(validation_labels)
    result = compute_label_metrics(labels, np.full(labels.shape, majority, dtype=int))
    p = float(np.mean(labels == majority))
    f1 = 2 * p / (1 + p)
    analytic = {
        "accuracy": p, "majority_precision": p, "majority_recall": float(p > 0),
        "majority_f1": f1, "macro_f1": f1 / NUM_CLASSES,
        "balanced_accuracy": float(p > 0) / np.unique(labels).size,
    }
    per_class = result.per_class[CLASS_NAMES[majority]]
    measured = result.scores | {f"majority_{key}": per_class[key] for key in ("precision", "recall", "f1")}
    if any(not math.isclose(value, measured[key], abs_tol=1e-12) for key, value in analytic.items()):
        raise RuntimeError("Analytic majority scores disagree with hard-label metrics.")
    return json_metrics({
        "baseline": "training_majority", "split": "validation", "sample_count": int(labels.size),
        "majority_class": CLASS_NAMES[majority], "majority_label": majority,
        "training_class_counts": dict(zip(CLASS_NAMES, map(int, counts), strict=True)),
        "scores": measured | {"nll": None, "macro_auroc": None, "macro_average_precision": None},
        "per_class": result.per_class, "confusion_matrix": result.confusion_matrix.tolist(),
        "normalized_confusion_matrix": result.normalized_confusion_matrix.tolist(),
        "probability_policy": "unavailable_for_hard_predictions",
    })


def write_majority_baseline(manifest, output_dir):
    """Derive counts from train only, then write majority_baseline.json."""
    train = manifest_members(manifest, "train")
    validation = manifest_members(manifest, "validation")
    counts = np.bincount([label for _, label in train.values()], minlength=NUM_CLASSES)
    report = score_majority(counts, [label for _, label in validation.values()])
    report["split_manifest_sha256"] = sha256_file(manifest)
    write_json(Path(output_dir) / "majority_baseline.json", report)
    return report

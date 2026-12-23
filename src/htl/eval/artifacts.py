"""Shared evaluation artifact and resolved-configuration checks."""

import csv
import json
import re
from pathlib import Path

import numpy as np

from htl.eval.metrics import Predictions, compute_metrics
from htl.train.checkpoint import _write_atomic, compute_config_hash
from htl.utils.constants import CLASS_NAMES
from htl.utils.hashing import sha256_file


def require_digest(value, name):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name} requires a lowercase SHA-256 digest.")
    return value


def parse_json(text):
    def mapping(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("Duplicate JSON key.")
        return result

    def invalid(value):
        raise ValueError(f"Invalid JSON value {value}.")

    return json.loads(text, object_pairs_hook=mapping, parse_constant=invalid)


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, record):
    payload = (json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n").encode("utf-8")
    _write_atomic(path, lambda stream: stream.write(payload))


def json_metrics(value):
    if isinstance(value, dict):
        return {key: json_metrics(item) for key, item in value.items()}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def read_resolved_config(path, expected_hash):
    """Read the full effective mapping using the JSON subset of YAML 1.2."""
    try:
        config = read_json(path)
    except ValueError as exc:
        raise ValueError("config.yaml must be the resolved JSON-compatible YAML mapping.") from exc
    if not isinstance(config, dict) or compute_config_hash(config) != expected_hash:
        raise ValueError("Resolved configuration hash mismatch.")
    return config


def verify_file(path, digest, name):
    if sha256_file(path) != require_digest(digest, name):
        raise ValueError(f"Active {name} hash mismatch.")


def manifest_members(path, split):
    """Return the authorized split's image IDs mapped to lesion and class."""
    members = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"image_id", "lesion_id", "label", "split"}.issubset(reader.fieldnames or ()):
            raise ValueError("Split manifest lacks the required identity fields.")
        seen = set()
        for row in reader:
            image = row["image_id"]
            if not image or not image.strip() or image in seen:
                raise ValueError("Split manifest image IDs must be nonempty and unique.")
            seen.add(image)
            if row["split"] != split:
                continue
            lesion = row["lesion_id"]
            label = row["label"]
            if not lesion or not lesion.strip() or label not in tuple(map(str, range(len(CLASS_NAMES)))):
                raise ValueError("Split manifest contains invalid lesion IDs or labels.")
            label = int(label)
            if "dx" in row and row["dx"] != CLASS_NAMES[label]:
                raise ValueError("Split manifest diagnosis differs from the fixed label mapping.")
            members[image] = (lesion, label)
    if not members:
        raise ValueError(f"Split manifest has no {split} examples.")
    return members


def validate_membership(predictions, members):
    actual = dict(zip(predictions.image_id.tolist(),
                      zip(predictions.lesion_id.tolist(), predictions.y_true.tolist(), strict=True),
                      strict=True))
    missing = sorted(members.keys() - actual.keys())
    unexpected = sorted(actual.keys() - members.keys())
    if missing or unexpected:
        raise ValueError(f"Prediction membership mismatch. Missing: {missing[:8]}. Unexpected: {unexpected[:8]}.")
    if actual != members:
        raise ValueError("Prediction label or lesion ID differs from the split manifest.")


def read_logits(path, best_epoch):
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != {"logits", "y_true", "image_id", "lesion_id", "best_epoch"}:
            raise ValueError("Unexpected logits artifact fields.")
        epoch = payload["best_epoch"]
        if (epoch.shape != () or epoch.dtype.kind not in "iu" or epoch.item() != best_epoch
                or payload["logits"].dtype != np.float32):
            raise ValueError("Invalid logits dtype or selected best epoch.")
        return Predictions(payload["logits"], payload["y_true"], payload["image_id"], payload["lesion_id"])


def write_logits(path, predictions, epoch):
    _write_atomic(path, lambda stream: np.savez(
        stream, image_id=predictions.image_id, lesion_id=predictions.lesion_id,
        y_true=predictions.y_true.astype(np.int64), logits=predictions.logits.astype(np.float32),
        best_epoch=np.int64(epoch),
    ))


def validate_selection(scores, best, *, cuda=False):
    # T-23.5 specifies 0.005 for F1. CUDA validation loss may differ slightly
    # from CPU re-evaluation because the selected checkpoint used autocast.
    for metric, key, tolerance in (
        ("macro_f1", "best_val_macro_f1", 0.005),
        ("nll", "best_val_loss_unweighted", 0.01 if cuda else 1e-5),
    ):
        if not np.isfinite([scores[metric], best[key]]).all() or abs(scores[metric] - best[key]) > tolerance:
            raise ValueError(f"Validation {metric} {scores[metric]} differs from selected checkpoint "
                             f"{best[key]} (tolerance {tolerance}).")


def validate_saved_validation(path, manifest, config, best):
    verify_file(manifest, config["run_config"].get("split_sha256"), "split manifest")
    predictions = read_logits(path, best["epoch"])
    validate_membership(predictions, manifest_members(manifest, "validation"))
    validate_selection(compute_metrics(predictions).scores, best, cuda=config["amp_fp16"])

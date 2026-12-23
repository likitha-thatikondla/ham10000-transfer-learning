"""Completion contract for the later evaluator and run queue."""

import csv
import json
import math
from pathlib import Path

from htl.eval.artifacts import read_resolved_config, validate_saved_validation, verify_file

from htl.train.checkpoint import (
    CHECKPOINT_VERSION,
    _write_atomic,
    best_matches_checkpoint,
    clean_checkpoint_temps,
    load_checkpoint,
    save_completion_marker,
    selected_checkpoint,
    validate_config_hash,
)
from htl.train.identity import ARTIFACT_IDENTITIES
from htl.utils.hashing import sha256_file


METRIC_COLUMNS = (
    "epoch", "train_loss_w", "train_loss_unw", "val_loss_w", "val_loss_unw",
    "val_macro_f1", "val_bal_acc", "lr_head", "lr_backbone", "epoch_time_s",
    "peak_mem_mb", "is_best",
)
REQUIRED_ARTIFACTS = ("config.yaml", "env.json", "metrics.csv", "best.pt", "val_logits.npz")
METRIC_HISTORY_KEYS = (
    "epoch", "train_loss_weighted", "train_loss_unweighted", "val_loss_weighted",
    "val_loss_unweighted", "val_macro_f1", "val_balanced_accuracy", "lr_head",
    "lr_backbone", "epoch_seconds", "peak_mem_mb", "is_best",
)


def write_metrics_csv(path, history):
    import io

    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(METRIC_COLUMNS)
    writer.writerows([row[key] for key in METRIC_HISTORY_KEYS] for row in history)
    payload = stream.getvalue().encode("utf-8")
    _write_atomic(path, lambda target: target.write(payload))


def _complete_training(checkpoint):
    epochs = checkpoint["epochs"]
    return (
        checkpoint["epoch_completed"] == epochs
        and len(checkpoint["history"]) == epochs
        and 1 <= checkpoint["best_epoch"] <= epochs
    )


def _require_matching_hash(record, expected_config_hash):
    if record.get("config_hash") != expected_config_hash:
        raise ValueError("Run configuration hash mismatch.")


def _artifact_paths(run_path):
    artifacts = {name: run_path / name for name in REQUIRED_ARTIFACTS}
    for name, path in artifacts.items():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Run completion requires a nonempty {name}.")
    return artifacts


def _validate_metrics(path, checkpoint):
    history = checkpoint["history"]
    fields = zip(METRIC_COLUMNS[1:-1], METRIC_HISTORY_KEYS[1:-1], strict=True)
    fields = tuple(fields)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(METRIC_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("metrics.csv lacks required columns.")
        rows = list(reader)
    if len(rows) != len(history):
        raise ValueError("metrics.csv must contain one row for every completed epoch.")
    for row, committed in zip(rows, history, strict=True):
        if row["epoch"] != str(committed["epoch"]) or row["is_best"].lower() not in (
            ("true", "1") if committed["is_best"] else ("false", "0")
        ):
            raise ValueError("metrics.csv does not match the committed epoch or selection.")
        for column, key in fields:
            if committed[key] is None and row[column] == "":
                continue
            try:
                value = float(row[column])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"metrics.csv contains an invalid {column}.") from exc
            if committed[key] is None or not math.isfinite(value) or value != committed[key]:
                raise ValueError(f"metrics.csv contains a non-finite or inconsistent {column}.")


def _validate_environment(path, checkpoint):
    environment = json.loads(path.read_text(encoding="utf-8"))
    effective = checkpoint["effective_config"]
    identity = effective["run_config"]
    _require_matching_hash(environment, checkpoint["config_hash"])
    if identity["kind"] == "synthetic":
        return
    required = (
        "versions", "pip_freeze", "gpu_name", "host_ram_bytes", "vcpu_count",
        "git_commit", "git_dirty", "determinism_warnings", "batch_fallback",
    )
    if any(field not in environment for field in required):
        raise ValueError("env.json is missing required environment or run fields.")
    versions = environment["versions"]
    if (
        not isinstance(versions, dict)
        or not {"python", "pytorch", "torchvision", "cuda", "cudnn", "scikit_learn",
                "numpy", "pandas", "pillow"}.issubset(versions)
        or not isinstance(environment["pip_freeze"], list) or not environment["pip_freeze"]
        or not isinstance(environment["determinism_warnings"], list)
        or not environment["git_commit"] or type(environment["git_dirty"]) is not bool
        or not environment["host_ram_bytes"] or not environment["vcpu_count"]
        or environment["gpu_name"] != effective["runtime"]["gpu"]
        or environment["batch_fallback"] is not (effective["train_loader"]["batch_size"] == 32)
    ):
        raise ValueError("env.json does not describe the committed environment or batch fallback.")
    if any(environment.get(field) != identity[field] for field in ARTIFACT_IDENTITIES):
        raise ValueError("env.json artifact identities differ from the committed training state.")
    expected_fallback = identity.get("batch_fallback_details")
    if (environment.get("batch_fallback_details") != expected_fallback
            or environment.get("bn_batch_size") != effective["train_loader"]["batch_size"]
            or (environment["batch_fallback"] and not isinstance(expected_fallback, dict))):
        raise ValueError("env.json C6 evidence differs from the effective training batch.")


def run_status(run_dir, expected_config_hash, *, cleanup=True):
    """Return new/resumable/training_complete/done and retry valid DONE cleanup."""
    run_path = Path(run_dir)
    last_path = run_path / "last.pt"
    done_path = run_path / "DONE"
    if done_path.exists():
        marker = json.loads(done_path.read_text(encoding="utf-8"))
        if marker.get("checkpoint_version") != CHECKPOINT_VERSION or marker.get("status") != "completed":
            raise ValueError("Invalid or legacy DONE marker.")
        _require_matching_hash(marker, expected_config_hash)
        paths = _artifact_paths(run_path)
        config = read_resolved_config(paths["config.yaml"], expected_config_hash)
        validated = marker.get("validation_manifest_sha256")
        if not validated or validated != config["run_config"].get("split_sha256"):
            raise ValueError("DONE lacks verified validation manifest membership.")
        manifest = {name: sha256_file(path) for name, path in paths.items()}
        if marker.get("artifacts") != manifest:
            raise ValueError("DONE artifact hashes differ from the completion record.")
        if last_path.exists():
            if sha256_file(last_path) != marker.get("last_checkpoint_sha256"):
                raise ValueError("DONE does not match the retained training checkpoint.")
            if cleanup:
                last_path.unlink(missing_ok=True)
        if cleanup:
            clean_checkpoint_temps(run_path)
        return "done"
    if not last_path.exists():
        if (run_path / "best.pt").exists():
            raise ValueError("Found best.pt without an authoritative last.pt or valid DONE.")
        return "new"
    checkpoint = load_checkpoint(last_path)
    _require_matching_hash(checkpoint, expected_config_hash)
    return "training_complete" if _complete_training(checkpoint) else "resumable"


def finalize_run(run_dir, expected_config_hash, *, manifest_path, source_check=None):
    """Record completion after the caller has written the resolved run artifacts."""
    run_path = Path(run_dir)
    last_path = run_path / "last.pt"
    done_path = run_path / "DONE"
    if done_path.exists():
        config = read_resolved_config(run_path / "config.yaml", expected_config_hash)
        verify_file(manifest_path, config["run_config"].get("split_sha256"), "split manifest")
        run_status(run_path, expected_config_hash)
        return

    checkpoint = load_checkpoint(last_path)
    _require_matching_hash(checkpoint, expected_config_hash)
    if not _complete_training(checkpoint):
        raise ValueError("Training must finish before run finalization.")

    artifacts = _artifact_paths(run_path)
    _validate_environment(artifacts["env.json"], checkpoint)
    config = read_resolved_config(artifacts["config.yaml"], expected_config_hash)
    validate_config_hash(checkpoint, checkpoint["effective_config"])
    best = load_checkpoint(artifacts["best.pt"])
    if not best_matches_checkpoint(best, selected_checkpoint(checkpoint)):
        raise ValueError("best.pt differs from the committed selection. Resume to reconcile it.")
    _validate_metrics(artifacts["metrics.csv"], checkpoint)
    validate_saved_validation(artifacts["val_logits.npz"], manifest_path, config, best)

    if source_check is not None:
        source_check()
    clean_checkpoint_temps(run_path)
    save_completion_marker({
        "checkpoint_version": CHECKPOINT_VERSION,
        "status": "completed",
        "config_hash": expected_config_hash,
        "epochs_completed": checkpoint["epoch_completed"],
        "best_epoch": checkpoint["best_epoch"],
        "last_checkpoint_sha256": sha256_file(last_path),
        "validation_manifest_sha256": config["run_config"]["split_sha256"],
        "artifacts": {name: sha256_file(path) for name, path in artifacts.items()},
    }, done_path)
    last_path.unlink(missing_ok=True)

"""Write a protocol freeze and authorize logged access to its test inputs."""

import hashlib
import json
import math
import os
import re
import warnings
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from htl.data.test_access import _issue_test_permit
from htl.eval.artifacts import parse_json, read_json, read_resolved_config, require_digest, verify_file, write_json
from htl.eval.source_tree import source_tree_identity, verify_source_tree
from htl.train.completion import run_status
from htl.utils.hashing import sha256_file
from htl.utils.paths import is_link


FREEZE_NAME = "protocol_freeze.json"
ACCESS_LOG = "test_access_log.jsonl"
COMPARISONS = [f"Cmp-P{i}" for i in range(1, 11)]
THRESHOLD_METRICS = {"macro_f1", "balanced_accuracy", "melanoma_recall", "macro_auroc", "accuracy"}


@contextmanager
def _single_writer(path):
    """Prevent overlapping writes to a freeze or its append-only access log."""
    path = path.with_name("." + path.name + ".lock")
    with path.open("x", encoding="utf-8"):
        pass
    try:
        yield
    finally:
        path.unlink()


def _run_ids(run_ids):
    if not isinstance(run_ids, (tuple, list)):
        raise ValueError("Supply an ordered list or tuple of authorized run IDs.")
    ids = list(run_ids)
    if (not ids or any(not isinstance(item, str) or re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", item) is None
                       for item in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Supply explicit, unique run directory names.")
    return ids


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1


def _validate_freeze(record):
    required = {"date", "git_commit", "source_tree", "split_hash", "cache_hash", "config_hashes",
                "run_ids", "thresholds", "comparisons", "amendments", "decisions"}
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("Incomplete protocol freeze schema.")
    date.fromisoformat(record["date"])
    if not isinstance(record["git_commit"], str) or not record["git_commit"]:
        raise ValueError("Missing freeze Git provenance.")
    ids = _run_ids(record["run_ids"])
    if (not isinstance(record["run_ids"], list) or not isinstance(record["config_hashes"], dict)
            or set(record["config_hashes"]) != set(ids)):
        raise ValueError("Freeze run list and configuration hashes differ.")
    for key in ("split_hash", "cache_hash"):
        require_digest(record[key], key)
    for digest in record["config_hashes"].values():
        require_digest(digest, "configuration")
    thresholds = record["thresholds"]
    if not isinstance(thresholds, dict) or not THRESHOLD_METRICS.issubset(thresholds):
        raise ValueError("Freeze lacks final PRD thresholds.")
    for threshold in thresholds.values():
        if _number(threshold):
            continue
        if (not isinstance(threshold, dict) or set(threshold) != {"minimum", "target", "stretch"}
                or not all(map(_number, threshold.values()))
                or not threshold["minimum"] <= threshold["target"] <= threshold["stretch"]):
            raise ValueError("Invalid freeze threshold.")
    if record["comparisons"] != COMPARISONS:
        raise ValueError("Freeze comparison family requires formal reconciliation with Cmp-P1 through Cmp-P10.")
    for field, keys in (("amendments", {f"A{i}" for i in range(1, 4)}),
                        ("decisions", {f"U{i}" for i in range(1, 12)})):
        values = record[field]
        if (not isinstance(values, dict) or set(values) != keys
                or any(value is None or value == "" for value in values.values())):
            raise ValueError(f"Freeze lacks required {field}.")


def _eligible_runs(runs_dir, ids, split_digest, cache_digest, index_digest, frozen_configs=None):
    root = Path(runs_dir)
    done = {path.name for path in root.iterdir() if path.is_dir() and (path / "DONE").exists()}
    if done != set(ids):
        raise ValueError(f"Authorized run list differs from DONE directories. "
                         f"Missing: {sorted(set(ids) - done)}. Unexpected: {sorted(done - set(ids))}.")
    hashes = {}
    for run_id in ids:
        path = root / run_id
        if is_link(path):
            raise ValueError("A frozen run directory must reside inside the selected runs directory.")
        marker = read_json(path / "DONE")
        expected = (frozen_configs[run_id] if frozen_configs is not None
                    else require_digest(marker.get("config_hash"), "DONE configuration"))
        config = read_resolved_config(path / "config.yaml", expected)
        metadata = config["run_config"]
        if (metadata["split_sha256"], metadata["cache_sha256"], metadata["index_sha256"]) != (
            split_digest, cache_digest, index_digest
        ):
            raise ValueError(f"Run {run_id} differs from the active split, cache or index.")
        if (run_status(path, expected, cleanup=False) != "done" or (path / "last.pt").exists()):
            raise ValueError(f"Run {run_id} does not satisfy the Run Definition of Done.")
        hashes[run_id] = expected
    return hashes


def write_freeze(path, *, repo_root, runs_dir, run_ids, manifest, cache, index,
                 thresholds, amendments, decisions, comparisons):
    """Freeze explicitly selected completed runs. Phase 4 owns invoking this."""
    path = Path(path)
    if path.name != FREEZE_NAME:
        raise ValueError(f"Expected {FREEZE_NAME}.")
    with _single_writer(path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        access_log = path.with_name(ACCESS_LOG)
        if access_log.exists() and access_log.stat().st_size:
            raise ValueError("The test access log must be empty before freezing.")
        ids = _run_ids(run_ids)
        if any(Path(runs_dir).glob("*/test_logits.npz")):
            raise ValueError("Premature test_logits.npz exists before freeze.")
        source = source_tree_identity(repo_root)
        split_digest, cache_digest, index_digest = (sha256_file(item) for item in (manifest, cache, index))
        hashes = _eligible_runs(runs_dir, ids, split_digest, cache_digest, index_digest)
        record = {
            "date": datetime.now(UTC).date().isoformat(), "git_commit": source["git_commit"],
            "source_tree": source, "split_hash": split_digest, "cache_hash": cache_digest,
            "config_hashes": hashes, "run_ids": ids, "thresholds": thresholds,
            "comparisons": list(comparisons), "amendments": amendments, "decisions": decisions,
        }
        _validate_freeze(record)
        write_json(path, record)
        try:
            saved = read_json(path)
            _validate_freeze(saved)
            verify_source_tree(saved["source_tree"], source_tree_identity(repo_root))
        except Exception:
            path.unlink()
            raise
    return record


def _append_access(path, freeze_digest, ids, active):
    fields = {"timestamp", "run_ids", "freeze_hash", "git_commit", "source_tree_hash", "invocation_kind"}
    with _single_writer(path):
        previous = []
        if path.exists():
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raise ValueError("Incomplete test-access log entry.")
            previous = [parse_json(line) for line in raw.splitlines()]
        for i, entry in enumerate(previous):
            if (not isinstance(entry, dict) or set(entry) != fields or entry["run_ids"] != ids
                    or entry["freeze_hash"] != freeze_digest or entry["source_tree_hash"] != active["hash"]
                    or entry["invocation_kind"] != ("first" if i == 0 else "repeat")
                    or not entry["git_commit"]
                    or datetime.fromisoformat(entry["timestamp"]).tzinfo is None):
                raise ValueError("Test access log is inconsistent with this frozen run set.")
        record = {"timestamp": datetime.now(UTC).isoformat(), "run_ids": ids, "freeze_hash": freeze_digest,
                  "git_commit": active["git_commit"], "source_tree_hash": active["hash"],
                  "invocation_kind": "repeat" if previous else "first"}
        with path.open("ab") as stream:
            stream.write((json.dumps(record, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())


def authorize_test(path, *, repo_root, runs_dir, run_ids, manifest, cache, index, dry_run=False):
    """Verify live artifacts, durably log the invocation, then issue a path-bound permit."""
    path = Path(path)
    if path.name != FREEZE_NAME or not path.is_file():
        raise PermissionError("A valid protocol_freeze.json is required for test evaluation.")
    frozen_bytes = path.read_bytes()
    record = parse_json(frozen_bytes)
    _validate_freeze(record)
    digest = hashlib.sha256(frozen_bytes).hexdigest()
    ids = _run_ids(run_ids)
    if ids != record["run_ids"]:
        raise ValueError("Requested run list differs from the protocol freeze.")
    active = source_tree_identity(repo_root)
    verify_source_tree(record["source_tree"], active)
    if record["git_commit"] != record["source_tree"]["git_commit"]:
        raise ValueError("Freeze Git provenance is internally inconsistent.")
    verify_file(manifest, record["split_hash"], "split manifest")
    verify_file(cache, record["cache_hash"], "cache")
    _eligible_runs(runs_dir, ids, record["split_hash"], record["cache_hash"], sha256_file(index),
                   record["config_hashes"])
    verify_file(path, digest, "protocol freeze")
    if active["git_commit"] != record["git_commit"]:
        warnings.warn("Git commit differs from the freeze; covered source hash matches.", UserWarning,
                      stacklevel=2)
    if dry_run:
        return None
    _append_access(path.with_name(ACCESS_LOG), digest, ids, active)
    return _issue_test_permit(manifest, index, cache)

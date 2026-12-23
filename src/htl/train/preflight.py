"""Session-local verification of run inputs and later Colab prerequisites."""

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from htl.data.class_weights import calculate_class_weights
from htl.eval.artifacts import read_json
from htl.eval.source_tree import source_tree_identity
from htl.eval.source_tree import verify_source_tree
from htl.train.configuration import check_resolved
from htl.train.provenance import validate_ham_provenance
from htl.utils.environment import capture_environment
from htl.utils.hashing import sha256_file


FROZEN = {
    "split": "55ad8f08d7d13d1434435b5c9299e5f90155ee39fba3c9b1fb4ad472ebd001d9",
    "cache": "04fc816ce4548a23e513b470a271d3bd9a2f609ef8f2f273dad9ac7495878fe8",
    "index": "d70af55477d2d29e431839b94c4cb96755a661089a6e8174a84025b890457841",
}
PROJECT_PACKAGES = {"torch", "torchvision", "numpy", "pandas", "pillow", "scikit-learn"}
_SEAL = object()


@dataclass(frozen=True)
class RunInputs:
    data_manifest: Path
    split: Path
    cache: Path
    index: Path
    weight: Path | None = None
    archive: Path | None = None
    original_metadata: Path | None = None


def _stamp(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    info = path.stat()
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@dataclass(frozen=True)
class _File:
    path: Path
    sha256: str
    stamp: tuple

    def require_current(self):
        if _stamp(self.path) != self.stamp:
            raise ValueError(f"Verified file changed during this session: {self.path}")


@dataclass(frozen=True)
class VerifiedInputs:
    data_manifest: _File
    split: _File
    cache: _File
    index: _File
    weight: _File | None
    source_hash: str
    training_counts: tuple
    weights: tuple
    original_provenance: tuple
    _seal: object

    def require_current(self):
        if self._seal is not _SEAL:
            raise ValueError("Input provenance must originate from an active verifier.")
        for item in (self.data_manifest, self.split, self.cache, self.index, self.weight,
                     *self.original_provenance[1:]):
            if item is not None:
                item.require_current()

    def identity(self):
        self.require_current()
        return {
            "data_manifest_sha256": self.data_manifest.sha256, "split_sha256": self.split.sha256,
            "cache_sha256": self.cache.sha256, "index_sha256": self.index.sha256,
            "pretrained_weight_sha256": self.weight.sha256 if self.weight else None,
            "source_tree_sha256": self.source_hash,
        }

    def verify_evaluation(self, manifest, cache, index, config):
        self.require_current()
        for supplied, item, key in (
            (manifest, self.split, "split"), (cache, self.cache, "cache"), (index, self.index, "index"),
        ):
            if Path(supplied).resolve() != item.path or config.get(f"{key}_sha256") != item.sha256:
                raise ValueError(f"Verified evaluation {key} differs from the committed run.")

    def provenance_record(self):
        if not self.original_provenance:
            return None
        licence, archive, metadata = self.original_provenance
        return {
            "manifest_licence_status": licence,
            "active_archive_verified": archive is not None,
            "active_metadata_verified": metadata is not None,
        }


class InputVerifier:
    """Retain verified file identities for one in-process queue/session."""

    def __init__(self, repository):
        self.repository = Path(repository)
        self.environment = capture_environment()
        self.files = {}
        self.source = source_tree_identity(self.repository)

    def require_source(self):
        active = source_tree_identity(self.repository)
        verify_source_tree(self.source, active)
        return active

    def _verify(self, path):
        path = Path(path).resolve()
        if path not in self.files:
            stamp = _stamp(path)
            item = _File(path, sha256_file(path), stamp)
            item.require_current()
            self.files[path] = item
        item = self.files[path]
        item.require_current()
        return item

    def verify(self, config, paths, fixture_id=None):
        self.require_source()
        check_resolved(config)
        synthetic = config["kind"] == "synthetic"
        if synthetic and (not fixture_id or any(item is not None for item in
                                                (paths.weight, paths.archive, paths.original_metadata))):
            raise ValueError("Synthetic data needs an explicit fixture ID and no pretrained weights.")
        if not synthetic and (fixture_id is not None or paths.weight is None):
            raise ValueError("Production preflight requires the verified V1 weight file.")
        data, split, cache, index = (self._verify(getattr(paths, key))
                                     for key in ("data_manifest", "split", "cache", "index"))
        weight = None if synthetic else self._verify(paths.weight)
        manifest_record = read_json(data.path)
        if not isinstance(manifest_record, dict) or not manifest_record:
            raise ValueError("Expected a dataset provenance manifest object.")
        if synthetic:
            if (manifest_record.get("kind"), manifest_record.get("fixture_id")) != ("synthetic", fixture_id):
                raise ValueError("Synthetic provenance does not identify the requested fixture.")
        elif (manifest_record.get("kind") == "synthetic"
              or {key: item.sha256 for key, item in (("split", split), ("cache", cache), ("index", index))} != FROZEN
              or weight.sha256 != config["weights"]["sha256"]):
            raise ValueError("Active production inputs differ from the frozen split/cache or recorded V1 weights.")
        rows = _verify_alignment(config, split.path, cache.path, index.path, synthetic)
        original = ()
        if not synthetic:
            archive, original_metadata, licence = validate_ham_provenance(manifest_record, rows)
            checks = []
            for item, path in ((archive, paths.archive), (original_metadata, paths.original_metadata)):
                if path is not None:
                    original_file = self._verify(path)
                    if (original_file.path.name != item["name"] or original_file.stamp[2] != item["bytes"]
                            or original_file.sha256 != item["sha256"]):
                        raise ValueError(f"Active original file differs from its manifest: {item['name']}.")
                    checks.append(original_file)
                else:
                    checks.append(None)
            original = (licence, *checks)
        weights = calculate_class_weights(pd.DataFrame(rows), exponent=config["loss"]["exponent"])
        verified = VerifiedInputs(data, split, cache, index, weight, self.source["hash"],
                                  tuple(weights["class_counts"][name] for name in config["labels"]),
                                  tuple(weights["normalized_weights"][name] for name in config["labels"]), original, _SEAL)
        verified.require_current()
        return verified


def _verify_alignment(config, split, cache, index, synthetic):
    def rows_from(path):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    rows, indexed = rows_from(split), rows_from(index)
    if not rows or len(rows) != len(indexed):
        raise ValueError("Manifest/cache index row count mismatch.")
    ids = [item.get("image_id") for item in rows]
    if (any(not image for image in ids) or len(set(ids)) != len(rows)
            or (synthetic and not all(image.startswith("synthetic-") for image in ids))):
        raise ValueError("Invalid or non-synthetic image identities.")
    owners = {}
    for i, (row, idx) in enumerate(zip(rows, indexed, strict=True)):
        if (idx.get("image_id") != ids[i] or idx.get("row") != str(i)
                or row.get("dx") not in config["labels"]
                or row.get("label") != str(config["labels"].index(row["dx"]))):
            raise ValueError("Manifest and cache row order or fixed class mapping differs.")
        expected_fold = {"test": {"0"}, "validation": {"1"}, "train": {"2", "3", "4", "5", "6"}}
        split_name = row.get("split")
        if split_name not in expected_fold or row.get("fold") not in expected_fold[split_name]:
            raise ValueError("Split assignments differ from the fixed fold protocol.")
        for key in ("lesion_id", "group_id"):
            identity = row.get(key)
            if not identity or owners.setdefault((key, identity), (split_name, row["dx"])) != (split_name, row["dx"]):
                raise ValueError("Lesion or duplicate group crosses splits or labels.")
    if not {"train", "validation"}.issubset({row["split"] for row in rows}):
        raise ValueError("Training and validation are required.")
    mapped = np.load(cache, mmap_mode="r", allow_pickle=False)
    size = config["preprocess"]["resolution"]
    if not isinstance(mapped, np.memmap) or mapped.shape != (len(rows), size, size, 3) or mapped.dtype != np.uint8:
        raise ValueError("Verified cache has incompatible shape or dtype.")
    return rows


def check_session(environment, *, device, lock_path, drive_dir, local_dir, cache_bytes, local_margin_bytes,
                  staged_cache_bytes=0):
    """Read-only Colab preflight, callable before any production run is authorized."""
    if str(device).split(":")[0] != "cuda" or not environment.get("cuda_available") or not environment.get("gpu_name"):
        raise ValueError("Production preflight requires an identified CUDA device.")
    def pins(lines):
        return {name.lower(): value for line in lines if "==" in line
                for name, value in (line.strip().split("==", 1),)}
    expected = pins(Path(lock_path).read_text(encoding="utf-8-sig").splitlines())
    installed = pins(environment["pip_freeze"])
    if not PROJECT_PACKAGES.issubset(expected) or any(installed.get(key) != expected[key] for key in PROJECT_PACKAGES):
        raise ValueError("Colab dependency lock mismatch for the project runtime packages.")
    if cache_bytes <= 0 or local_margin_bytes < 0 or not 0 <= staged_cache_bytes <= cache_bytes:
        raise ValueError("Specify a positive cache size and nonnegative local margin.")
    drive_free = shutil.disk_usage(drive_dir).free
    local_free = shutil.disk_usage(local_dir).free
    if drive_free < 3_000_000_000:
        raise ValueError("Drive free space is below the 3 GB preflight floor.")
    if local_free < cache_bytes - staged_cache_bytes + local_margin_bytes:
        raise ValueError("Local free space is below cache size plus margin.")
    return {
        "gpu_name": environment["gpu_name"], "t4_timing_comparable": "T4" in environment["gpu_name"],
        "drive_free_bytes": drive_free, "local_free_bytes": local_free, "lock_sha256": sha256_file(lock_path),
    }

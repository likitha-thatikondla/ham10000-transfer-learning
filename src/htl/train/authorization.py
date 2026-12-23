"""Operator approval and runtime readiness for the production E0 queue."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

import torch

from htl.eval.artifacts import read_json, require_digest
from htl.eval.source_tree import verify_source_tree
from htl.train.checkpoint import compute_config_hash
from htl.train.configuration import check_resolved
from htl.train.preflight import check_session
from htl.utils.hashing import sha256_file
from htl.utils.paths import is_link


_VERIFIED = object()
PROVENANCE_FIELDS = {
    "data_manifest_sha256", "split_sha256", "cache_sha256", "index_sha256",
    "pretrained_weight_sha256", "source_tree_sha256",
}


@dataclass(frozen=True)
class ProductionSession:
    """Paths and device for an authorized production invocation."""

    approval: Path
    lock: Path
    drive: Path
    local: Path
    local_margin_bytes: int
    device: str = "cuda:0"


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def read_approval(path, prepared):
    """Validate operator-supplied approval before CUDA queries or input reads."""
    approval = read_json(path)
    _validate_approval(approval, prepared)
    return approval


def _validate_approval(approval, prepared):
    fields = {"version", "approval_ref", "checkout_commit", "source_tree_sha256", "source_tree", "m1",
              "source_review_ref", "runtime_review_ref", "runtime", "runs"}
    if (not isinstance(approval, dict) or set(approval) != fields or type(approval["version"]) is not int
            or approval["version"] != 1):
        raise PermissionError("Missing or unsupported production approval record.")
    if not all(_text(approval[key]) for key in ("approval_ref", "source_review_ref", "runtime_review_ref")):
        raise PermissionError("Explicit approval, source review, and runtime review references are required.")
    if not _text(approval["checkout_commit"]) or re.fullmatch(r"[0-9a-f]{40}", approval["checkout_commit"]) is None:
        raise PermissionError("The approval must pin a full Git commit.")
    require_digest(approval["source_tree_sha256"], "approved source tree")
    tree = approval["source_tree"]
    if (not isinstance(tree, dict) or tree.get("hash") != approval["source_tree_sha256"]
            or tree.get("git_commit") != approval["checkout_commit"] or tree.get("git_dirty") is not False):
        raise PermissionError("Approved source manifest must match the clean pinned checkout identity.")
    m1 = approval["m1"]
    if (not isinstance(m1, dict) or set(m1) != {"status", "reference"}
            or m1["status"] not in {"accepted", "formal_disposition"} or not _text(m1["reference"])):
        raise PermissionError("M1 acceptance or a separately approved formal disposition is required.")
    runtime = approval["runtime"]
    if (not isinstance(runtime, dict) or set(runtime) != {"lock_sha256", "python", "cuda", "cudnn", "gpu_name"}
            or not all(_text(runtime[key]) for key in ("python", "cuda", "gpu_name"))
            or type(runtime["cudnn"]) is not int or runtime["cudnn"] <= 0):
        raise PermissionError("The approval must pin the reviewed runtime and dependency lock.")
    require_digest(runtime["lock_sha256"], "approved dependency lock")
    if not isinstance(approval["runs"], dict):
        raise PermissionError("The approval must enumerate authorized E0 runs.")
    for name, _, config, _ in prepared:
        row = approval["runs"].get(name)
        if (not isinstance(row, dict) or set(row) != PROVENANCE_FIELDS | {"config_hash"}
                or row["config_hash"] != compute_config_hash(config)
                or row["source_tree_sha256"] != approval["source_tree_sha256"]):
            raise PermissionError(f"Run {name} is absent from the approval or its configuration differs.")
        for key, value in row.items():
            require_digest(value, key)


def check_launch_paths(session, output, prepared):
    """Require the documented local cache staging and persistent runs locations."""
    drive, local = Path(session.drive).resolve(), Path(session.local).resolve()
    if Path(output).resolve() != drive / "runs":
        raise ValueError("Production outputs must use the project Drive runs directory.")
    if drive == local or local.is_relative_to(drive):
        raise ValueError("The staged cache directory must be local to the CUDA session.")
    if any(not Path(request.inputs.cache).resolve().is_relative_to(local) for _, request, _, _ in prepared):
        raise ValueError("Production caches must be staged inside the selected local directory.")
    if type(session.local_margin_bytes) is not int or session.local_margin_bytes < 0:
        raise ValueError("Specify a nonnegative local storage margin in bytes.")


def production_device(value):
    device = torch.device(value)
    if device.type != "cuda":
        raise ValueError("Production requires a CUDA device.")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in {":4096:8", ":16:8"}:
        raise ValueError("Set the deterministic cuBLAS workspace configuration before starting Python.")
    if not torch.cuda.is_available():
        raise RuntimeError("The authorized CUDA runtime is unavailable.")
    index = device.index if device.index is not None else torch.cuda.current_device()
    return torch.device("cuda", index)


def verify_checkout(approval, verifier):
    source = verifier.require_source()
    verify_source_tree(approval["source_tree"], source)
    if (source["git_dirty"] or source["git_commit"] != approval["checkout_commit"]
            or source["hash"] != approval["source_tree_sha256"]):
        raise PermissionError("Production requires the clean, explicitly approved repository snapshot.")


@dataclass(frozen=True)
class RuntimeReadiness:
    approval: dict
    verifier: object
    device: torch.device
    cache: Path
    lock: Path
    approval_hash: str
    _seal: object

    def require_current(self):
        if self._seal is not _VERIFIED or compute_config_hash(self.approval) != self.approval_hash:
            raise PermissionError("Production runtime evidence must originate from active preflight.")
        verify_checkout(self.approval, self.verifier)
        if sha256_file(self.lock) != self.approval["runtime"]["lock_sha256"]:
            raise PermissionError("Dependency lock changed after preflight.")


def runtime_preflight(approval, session, verifier, device, cache_path):
    """Capture active runtime and storage evidence for the approved CUDA device."""
    _validate_approval(approval, ())
    verify_checkout(approval, verifier)
    environment = verifier.environment
    props = torch.cuda.get_device_properties(device)
    available, total = torch.cuda.mem_get_info(device)
    environment.update(gpu_name=props.name, gpu_free_bytes=available, gpu_total_bytes=total)
    runtime = approval["runtime"]
    if (environment["versions"]["python"] != runtime["python"]
            or environment["versions"]["cuda"] != runtime["cuda"]
            or environment["versions"]["cudnn"] != runtime["cudnn"]
            or props.name != runtime["gpu_name"]
            or not environment.get("host_ram_bytes") or not environment.get("host_ram_available_bytes")
            or not 0 < available <= total):
        raise PermissionError("Active Python/CUDA/cuDNN, GPU or resource evidence differs from readiness requirements.")
    if sha256_file(session.lock) != runtime["lock_sha256"]:
        raise PermissionError("Active dependency lock differs from the approved lock.")
    size = Path(cache_path).stat().st_size
    storage = check_session(environment, device=device, lock_path=session.lock, drive_dir=session.drive,
                            local_dir=session.local, cache_bytes=size, staged_cache_bytes=size,
                            local_margin_bytes=session.local_margin_bytes)
    if storage["lock_sha256"] != runtime["lock_sha256"]:
        raise PermissionError("Dependency lock changed during preflight.")
    environment["storage_preflight"] = storage
    return RuntimeReadiness(approval, verifier, device, Path(cache_path).resolve(), Path(session.lock),
                            compute_config_hash(approval), _VERIFIED)


@dataclass(frozen=True)
class RunAuthorization:
    """In-process admission of one explicit run and effective variant."""

    run_id: str
    config_hash: str
    device: str
    receipt: object
    authority_ref: str
    readiness: RuntimeReadiness
    _seal: object

    def require(self, name, config, device, receipt):
        check_resolved(config)
        if (self._seal is not _VERIFIED or name != self.run_id or config["kind"] != "production"
                or compute_config_hash(config) != self.config_hash or str(device) != self.device
                or receipt is not self.receipt):
            raise PermissionError("Active training does not match the individually authorized CUDA run.")
        receipt.require_current()
        self.readiness.require_current()


def validate_fallback_record(journal, record):
    """Require a previously isolated, uncommitted batch-64 allocator failure."""
    state = read_json(journal)
    archived = Path(journal).parent / "batch-64"
    reason = state.get("reason", "")
    if (any(state.get(key) != value for key, value in record.items())
            or state.get("status") != "fallback_ready" or state.get("failed_batch") != 64
            or state.get("committed_progress") is not False or state.get("archive") != "batch-64"
            or not isinstance(reason, str)
            or not any(text in reason.lower() for text in ("cuda out of memory", "cuda error: out of memory"))
            or not archived.is_dir() or is_link(archived)
            or (archived / "last.pt").exists() or is_link(archived / "last.pt")):
        raise RuntimeError("Prior failed attempt requires explicit disposition.")


def admit_run(readiness, name, base_config, effective, receipt, *, fallback_journal=None):
    """Bind an approved batch-64 request to its verified inputs and validated variant."""
    if type(readiness) is not RuntimeReadiness:
        raise PermissionError("Production admission requires a verified runtime preflight.")
    readiness.require_current()
    approval = readiness.approval
    device = readiness.device
    check_resolved(base_config)
    check_resolved(effective)
    row = approval["runs"][name]
    if (row != {"config_hash": compute_config_hash(base_config), **receipt.identity()}
            or base_config["kind"] != "production" or device.type != "cuda"
            or receipt.cache.path.resolve() != readiness.cache):
        raise PermissionError("Active run provenance differs from the explicit approval.")
    if effective != base_config:
        from htl.train.configuration import _with_batch_fallback

        if effective != _with_batch_fallback(base_config) or fallback_journal is None:
            raise PermissionError("Effective settings exceed the authorized C6 fallback.")
        validate_fallback_record(fallback_journal, {
            "base_config_hash": compute_config_hash(base_config), "inputs": receipt.identity(),
            "approval_ref": approval["approval_ref"],
        })
    return RunAuthorization(name, compute_config_hash(effective), str(device), receipt,
                            approval["approval_ref"], readiness, _VERIFIED)

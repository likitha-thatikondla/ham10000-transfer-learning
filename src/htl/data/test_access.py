"""Internal permit shared by the logged protocol gate and dataset constructor."""

from dataclasses import dataclass
from pathlib import Path


_SEAL = object()


@dataclass(frozen=True)
class _TestPermit:
    paths: tuple[Path, ...]
    seal: object


def _issue_test_permit(manifest, index, cache):
    return _TestPermit(tuple(Path(path).resolve() for path in (manifest, index, cache)), _SEAL)


def require_test_permit(permit, manifest, index, cache):
    paths = tuple(Path(path).resolve() for path in (manifest, index, cache))
    if type(permit) is not _TestPermit or permit.seal is not _SEAL or permit.paths != paths:
        raise PermissionError("Test dataset construction requires a logged protocol permit.")

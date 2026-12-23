"""Implementation Plan §3.3.2 source-tree fingerprint."""

import hashlib
import subprocess
from pathlib import Path, PurePosixPath

from htl.eval.artifacts import require_digest
from htl.utils.paths import is_link


ALGORITHM = "htl-srctree-v1"
COVERED = tuple(f"src/htl/{name}" for name in ("data", "models", "train", "eval"))
EXCLUDED = {"__pycache__", ".ipynb_checkpoints", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
OS_FILES = {".DS_Store", "Thumbs.db"}


def _git_info(root):
    def git(*args):
        return subprocess.run(
            ["git", "--no-optional-locks", "-C", str(root), *args], check=True,
            text=True, capture_output=True, timeout=15,
        ).stdout.strip()
    return git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))


def _entries(folder):
    for path in folder.iterdir():
        if is_link(path):
            raise ValueError(f"Source-tree symbolic link: {path}")
        if path.name in EXCLUDED:
            continue
        if path.is_dir():
            yield from _entries(path)
        elif path.is_file() and path.name not in OS_FILES and path.suffix not in {".pyc", ".pyo"}:
            yield path


def _manifest_hash(files):
    content = "".join(f"{item['sha256']}  {item['path']}\n" for item in files)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def source_tree_identity(root):
    root = Path(root).absolute()
    files = []
    for package in COVERED:
        folder = root
        for component in PurePosixPath(package).parts:
            folder = folder / component
            if is_link(folder):
                raise ValueError(f"Source-tree symbolic link: {folder}")
        if not folder.is_dir():
            raise ValueError(f"Missing covered source directory: {package}")
        selected = list(_entries(folder))
        if not selected:
            raise ValueError(f"Covered source directory is empty: {package}")
        files.extend({
            "path": path.relative_to(root).as_posix(),
            "sha256": hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        } for path in selected)
    files.sort(key=lambda item: item["path"].encode("utf-8"))
    commit, dirty = _git_info(root)
    return {"algorithm": ALGORITHM, "hash": _manifest_hash(files), "file_count": len(files),
            "files": files, "git_commit": commit, "git_dirty": dirty}


def verify_source_tree(record, active):
    if not isinstance(record, dict) or record.get("algorithm") != ALGORITHM:
        raise ValueError("Missing or unsupported source_tree algorithm.")
    files = record.get("files")
    if (not isinstance(files, list) or type(record.get("file_count")) is not int
            or len(files) != record["file_count"] or not files
            or not isinstance(record.get("git_commit"), str) or not record["git_commit"]
            or type(record.get("git_dirty")) is not bool):
        raise ValueError("Incomplete source_tree record.")
    paths = []
    packages = set()
    for item in files:
        if not isinstance(item, dict) or set(item) != {"path", "sha256"} or not isinstance(item["path"], str):
            raise ValueError("Malformed source_tree manifest entry.")
        path = item["path"]
        package = next((name for name in COVERED if path.startswith(name + "/")), None)
        parts = path.split("/")
        if (package is None or set(parts) & (EXCLUDED | {"", ".", ".."})
                or any(char in path for char in "\\\r\n") or parts[-1] in OS_FILES
                or PurePosixPath(path).suffix in {".pyc", ".pyo"}):
            raise ValueError("Noncanonical source_tree path.")
        require_digest(item["sha256"], "source file")
        packages.add(package)
        paths.append(path)
    if (paths != sorted(set(paths), key=lambda path: path.encode("utf-8"))
            or packages != set(COVERED) or record.get("hash") != _manifest_hash(files)):
        raise ValueError("Source_tree manifest does not reproduce its recorded hash.")
    if record["hash"] != active["hash"]:
        before = {item["path"]: item["sha256"] for item in files}
        after = {item["path"]: item["sha256"] for item in active["files"]}
        modified = sorted(path for path in before.keys() & after.keys() if before[path] != after[path])
        raise ValueError(f"Source tree mismatch. Added: {sorted(after.keys() - before.keys())}. "
                         f"Removed: {sorted(before.keys() - after.keys())}. Modified: {modified}.")

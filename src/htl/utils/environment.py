
"""
Environment information capture for experiment reproducibility.
"""

import importlib.metadata
import os
import platform
import subprocess
import sys
from typing import Any

import torch


def _get_package_version(package_name: str) -> str | None:
    """Return an installed package version, or None if unavailable."""
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _get_git_info() -> dict[str, Any]:
    """Capture the current Git commit and working-tree status."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()

        return {
            "git_commit": commit,
            "git_dirty": bool(status),
        }

    except (subprocess.SubprocessError, FileNotFoundError):
        return {
            "git_commit": None,
            "git_dirty": None,
        }


def capture_environment() -> dict[str, Any]:
    """
    Capture software and hardware details of the current environment.

    Returns:
        Dictionary containing environment information.
    """

    # GPU information
    gpu_name = None

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)

    # Host RAM (requires optional psutil package)
    host_ram_bytes = None
    host_ram_available_bytes = None

    try:
        import psutil
        memory = psutil.virtual_memory()
        host_ram_bytes = memory.total
        host_ram_available_bytes = memory.available
    except ImportError:
        pass

    # Installed package versions
    package_versions = {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "torchvision": _get_package_version("torchvision"),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "scikit_learn": _get_package_version("scikit-learn"),
        "numpy": _get_package_version("numpy"),
        "pandas": _get_package_version("pandas"),
        "pillow": _get_package_version("Pillow"),
    }

    # Installed Python packages
    pip_freeze = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )

    return {
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "versions": package_versions,
        "pip_freeze": pip_freeze.stdout.splitlines(),
        "gpu_name": gpu_name,
        "cuda_available": torch.cuda.is_available(),
        "host_ram_bytes": host_ram_bytes,
        "host_ram_available_bytes": host_ram_available_bytes,
        "vcpu_count": os.cpu_count(),
        **_get_git_info(),
    }


"""
SHA-256 hashing utilities for file integrity verification.
"""

import hashlib
from pathlib import Path


def sha256_file(
    file_path: str | Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate the SHA-256 hash of a file.

    Reads the file in chunks to avoid loading the entire file
    into memory.

    Args:
        file_path: Path to the file.
        chunk_size: Number of bytes read per iteration (default: 1 MB).

    Returns:
        Hexadecimal SHA-256 hash as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If chunk_size is not positive.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")

    sha256 = hashlib.sha256()

    with Path(file_path).open("rb") as file:
        while chunk := file.read(chunk_size):
            sha256.update(chunk)

    return sha256.hexdigest()

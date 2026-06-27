"""Security helpers for artifact integrity checks and env flags."""

import hashlib
import os
import re


def env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.getenv(name, str(default))).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def verify_sha256_file(file_path: str, *, required: bool, label: str) -> None:
    """Verify file hash using sidecar .sha256 file."""
    hash_path = f"{file_path}.sha256"
    if not os.path.exists(hash_path):
        if required:
            raise ValueError(
                f"Missing signature for {label}: {os.path.basename(file_path)}.sha256 required."
            )
        return

    with open(hash_path, "r", encoding="utf-8") as f:
        expected_hash = f.read().strip().split()[0].lower()
    if not re.fullmatch(r"[a-f0-9]{64}", expected_hash):
        raise ValueError(f"Invalid sha256 format in {os.path.basename(hash_path)}")

    hasher = hashlib.sha256()
    with open(file_path, "rb") as af:
        for chunk in iter(lambda: af.read(1024 * 1024), b""):
            hasher.update(chunk)
    actual_hash = hasher.hexdigest()
    if actual_hash != expected_hash:
        raise ValueError(f"Hash mismatch for {label}: {os.path.basename(file_path)}")

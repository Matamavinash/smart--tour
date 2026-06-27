import hashlib

import pytest

from smarttour.security import verify_sha256_file


def _write_file(path, content: bytes) -> None:
    path.write_bytes(content)


def _write_hash_sidecar(path, digest_text: str) -> None:
    path.with_name(path.name + ".sha256").write_text(digest_text + "\n", encoding="utf-8")


def test_verify_sha256_file_missing_required_signature(tmp_path):
    f = tmp_path / "artifact.bin"
    _write_file(f, b"hello")
    with pytest.raises(ValueError, match="Missing signature"):
        verify_sha256_file(str(f), required=True, label="test artifact")


def test_verify_sha256_file_invalid_hash_format(tmp_path):
    f = tmp_path / "artifact.bin"
    _write_file(f, b"hello")
    _write_hash_sidecar(f, "not-a-sha256")
    with pytest.raises(ValueError, match="Invalid sha256 format"):
        verify_sha256_file(str(f), required=True, label="test artifact")


def test_verify_sha256_file_hash_mismatch(tmp_path):
    f = tmp_path / "artifact.bin"
    _write_file(f, b"hello")
    bad_digest = hashlib.sha256(b"other").hexdigest()
    _write_hash_sidecar(f, bad_digest)
    with pytest.raises(ValueError, match="Hash mismatch"):
        verify_sha256_file(str(f), required=True, label="test artifact")


def test_verify_sha256_file_success(tmp_path):
    f = tmp_path / "artifact.bin"
    payload = b"hello"
    _write_file(f, payload)
    digest = hashlib.sha256(payload).hexdigest()
    _write_hash_sidecar(f, digest)
    verify_sha256_file(str(f), required=True, label="test artifact")

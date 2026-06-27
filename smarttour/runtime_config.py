"""Runtime configuration helpers."""

import os


def get_artifact_dir(default: str = "./smarttour_artifacts") -> str:
    """Resolve artifact directory from environment with a safe default."""
    return str(os.getenv("SMARTTOUR_ARTIFACTS_DIR", default)).strip() or default

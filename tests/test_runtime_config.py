from smarttour.runtime_config import get_artifact_dir


def test_get_artifact_dir_default(monkeypatch):
    monkeypatch.delenv("SMARTTOUR_ARTIFACTS_DIR", raising=False)
    assert get_artifact_dir("./smarttour_artifacts") == "./smarttour_artifacts"


def test_get_artifact_dir_env_override(monkeypatch):
    monkeypatch.setenv("SMARTTOUR_ARTIFACTS_DIR", "./custom_artifacts")
    assert get_artifact_dir("./smarttour_artifacts") == "./custom_artifacts"

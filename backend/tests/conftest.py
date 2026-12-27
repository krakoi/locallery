import pytest


@pytest.fixture(autouse=True)
def isolated_global_config(tmp_path_factory, monkeypatch):
    """Keep tests independent of the developer's ~/.locallery."""
    monkeypatch.setenv("LOCALLERY_HOME", str(tmp_path_factory.mktemp("global-config")))

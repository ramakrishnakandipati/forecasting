import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import train_predict  # noqa: E402


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """One small ("fast") training run shared by the integration tests."""
    path = tmp_path_factory.mktemp("artifacts")
    result = train_predict.run(n_days=1200, artifact_dir=path, fast=True)
    return path, result

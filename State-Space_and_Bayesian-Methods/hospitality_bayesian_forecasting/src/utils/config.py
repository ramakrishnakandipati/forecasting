"""Settings loader. HBF_CONFIG selects the YAML file, HBF_ARTIFACTS the output folder."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parents[2]


def load_settings(path: str | None = None) -> dict[str, Any]:
    """Read settings and resolve the artifact directory to an absolute path."""
    file = Path(path or os.environ.get("HBF_CONFIG") or ROOT / "config" / "settings.yaml")
    settings: dict[str, Any] = yaml.safe_load(file.read_text(encoding="utf-8"))
    artifacts = Path(os.environ.get("HBF_ARTIFACTS") or settings["paths"]["artifacts"])
    settings["paths"]["artifacts"] = str(artifacts if artifacts.is_absolute() else ROOT / artifacts)
    return settings

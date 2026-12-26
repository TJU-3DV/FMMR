"""Resolve model and data paths relative to the FMMR repository."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path

"""Project path helpers."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Union


PathLike = Union[str, Path]


def _to_path(path: PathLike) -> Path:
    if isinstance(path, Path):
        return path
    return Path(path)


def _prepend_sys_path(path: Path) -> None:
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _is_absolute_path(path: Path) -> bool:
    return path.is_absolute()


def _resolve_from_root(path: Path, root: Path) -> Path:
    if _is_absolute_path(path):
        return path
    return root / path


def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).resolve().parents[1]


def ensure_project_root() -> Path:
    """Ensure project root is on sys.path and return it."""
    root = project_root()
    _prepend_sys_path(root)
    return root


def resolve_path(path: PathLike) -> Path:
    """Resolve a path relative to the project root if needed."""
    return _resolve_from_root(_to_path(path), project_root())

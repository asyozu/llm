"""Explicit, confirmed removal of local models and compiled GPU caches."""
from __future__ import annotations

import os
import shutil
import stat
import time
from pathlib import Path

from .models import CACHE_DIR, MODELS_DIR, Model


class CleanupError(RuntimeError):
    pass


def _linked(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _validate(path: Path, root: Path) -> None:
    # Never traverse a symlink/junction or remove a storage root itself.
    if path == root or root not in path.parents or root.resolve() not in path.resolve().parents:
        raise CleanupError(f"Unsafe cleanup path: {path}")
    for part in (path, *path.parents):
        if part == root:
            break
        if _linked(part):
            raise CleanupError(f"Refusing to remove linked path: {part}")


def plan_cleanup(model: Model, include_model: bool) -> list[tuple[Path, Path]]:
    candidates = []
    if include_model:
        candidates.append((MODELS_DIR / model.directory, MODELS_DIR))
    if CACHE_DIR.is_dir():
        for version in CACHE_DIR.glob("ov-*"):
            if not version.is_dir() or _linked(version):
                continue
            for folder in [version, *version.glob("driver-*")]:
                if not folder.is_dir() or _linked(folder):
                    continue
                candidates.extend((path, CACHE_DIR) for path in folder.glob(f"{model.alias}-p*"))
    targets = []
    for path, root in candidates:
        if path.exists() or _linked(path):
            _validate(path, root)
            targets.append((path, root))
    return targets


def _retry_writable(function, path, error) -> None:
    if not isinstance(error, PermissionError):
        raise error
    os.chmod(path, os.stat(path, follow_symlinks=False).st_mode | stat.S_IWUSR, follow_symlinks=False)
    function(path)


def remove_targets(targets: list[tuple[Path, Path]]) -> int:
    removed = 0
    failures = []
    for path, root in targets:
        for delay in (0, 0.25, 0.75, 1.5):
            if delay:
                time.sleep(delay)
            _validate(path, root)
            if not path.exists():
                break
            try:
                if path.is_dir():
                    shutil.rmtree(path, onexc=_retry_writable)
                else:
                    path.unlink()
                removed += 1
                break
            except OSError as exc:
                if delay == 1.5:
                    failures.append(f"{path}: {exc}")
    if failures:
        raise CleanupError(f"Removed {removed} path(s). Close running llm processes and retry:\n" + "\n".join(failures))
    return removed

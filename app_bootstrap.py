"""Load one coherent local package revision across Streamlit script reruns.

Only this project's Python modules and derived per-session results are reset.
Uploaded data, preferences and third-party modules remain owned by their caller.
"""

from __future__ import annotations

import errno
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType
from typing import MutableMapping


_PACKAGE = "consolidation_detector"
_REVISION_ATTRIBUTE = "__source_revision__"
_LOCK = threading.RLock()


def _source_revision(package_root: Path) -> tuple[str, list[Path]]:
    paths = sorted(package_root.rglob("*.py"), key=lambda path: path.relative_to(package_root).as_posix())
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(package_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), paths


def _local_origin(module: ModuleType, expected_init: Path) -> bool:
    filename = getattr(module, "__file__", None)
    if filename is None:
        return False
    try:
        return Path(filename).resolve() == expected_init
    except (TypeError, ValueError, OSError):
        return False


def _prioritize_source(source_root: Path) -> None:
    retained = []
    for entry in sys.path:
        try:
            same = Path(entry).resolve() == source_root
        except (TypeError, ValueError, OSError):
            same = False
        if not same:
            retained.append(entry)
    sys.path[:] = [str(source_root), *retained]


def _discard_bytecode(paths: list[Path], package_root: Path) -> None:
    # Timestamp-based .pyc files can survive a same-size source change made in
    # one second. Refresh writable local caches; read-only deployments retain
    # Python's standard timestamp/size validation without blocking imports.
    for path in paths:
        cache = Path(importlib.util.cache_from_source(str(path))).resolve()
        if cache.parent.name != "__pycache__" or not cache.is_relative_to(package_root.resolve()):
            continue
        try:
            cache.unlink(missing_ok=True)
        except PermissionError:
            continue
        except OSError as exc:
            if exc.errno != errno.EROFS:
                raise


def load_local_package(project_root: str | Path) -> tuple[ModuleType, str]:
    """Import the resolved local source, refreshing the whole namespace as needed.

    A pre-bootstrap cached package has no revision marker and is refreshed on
    its first migration. An unchanged revision retains module/class/function
    identities. No pandas, Streamlit or other unrelated modules are evicted.
    """
    source_root = (Path(project_root).resolve() / "src").resolve()
    package_root = source_root / _PACKAGE
    expected_init = (package_root / "__init__.py").resolve()
    if not expected_init.is_file():
        raise ImportError("The local consolidation_detector source package is missing.")
    with _LOCK:
        _prioritize_source(source_root)
        revision, paths = _source_revision(package_root)
        cached = sys.modules.get(_PACKAGE)
        if (cached is not None and _local_origin(cached, expected_init)
                and getattr(cached, _REVISION_ATTRIBUTE, None) == revision):
            return cached, revision
        resident = [name for name in tuple(sys.modules)
                    if name == _PACKAGE or name.startswith(_PACKAGE + ".")]
        for name in resident:
            del sys.modules[name]
        if resident:
            _discard_bytecode(paths, package_root)
        importlib.invalidate_caches()
        package = importlib.import_module(_PACKAGE)
        if not _local_origin(package, expected_init):
            for name in tuple(sys.modules):
                if name == _PACKAGE or name.startswith(_PACKAGE + "."):
                    del sys.modules[name]
            raise ImportError("The imported consolidation_detector is not this project's source.")
        setattr(package, _REVISION_ATTRIBUTE, revision)
        return package, revision


def reset_derived_session(state: MutableMapping, revision: str) -> bool:
    """Drop derived objects after deployment; preserve user inputs and settings."""
    if state.get("_package_source_revision") == revision:
        return False
    for key in ("result", "input_identity", "replay_scope"):
        state.pop(key, None)
    state["_package_source_revision"] = revision
    return True

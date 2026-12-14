"""Import access to the unmodified Deep-OC-SORT sources in ``third_party/Deep-OC-SORT``.

LyTrackNet extends DeepOCSort by subclassing (see ``lytrack.tracker.tracker``); the vendored
files are never edited. Two things are needed to import them exactly as they are:

1. ``third_party/Deep-OC-SORT`` is put on ``sys.path`` so that the upstream package names
   (``trackers.ocsort_embedding``) resolve as in the original repository.
2. ``trackers/ocsort_embedding/embedding.py`` imports ``torchreid`` (never used in that file) and
   ``external.adaptors.fastreid_adaptor`` (the repository's own FastReID wrapper, which
   hard-codes CUDA and the MOT17 S50 configuration) at import time. FastReID is a pip dependency
   of LyTrackNet and is not vendored, so when one of those two modules cannot be imported a
   neutral placeholder is registered in ``sys.modules``. The only user of ``FastReid`` upstream is
   ``EmbeddingComputer.initialize_model``, which ``lytrack.tracker`` replaces with its pluggable
   appearance backends (``lytrack.tracker.appearance``).

When the real modules are importable they are left untouched.
"""
from __future__ import annotations

import importlib
import sys
import types
import warnings
from pathlib import Path
from types import SimpleNamespace

THIRD_PARTY_DIR = Path(__file__).resolve().parents[2] / "third_party" / "Deep-OC-SORT"

_PLACEHOLDERS = ("torchreid", "external.adaptors.fastreid_adaptor")


def _unavailable(name: str) -> bool:
    try:
        _import(name)
    except Exception:  # noqa: BLE001 - any import failure means "not usable here"
        return True
    return False


def _vendored_fastreid(*args, **kwargs):
    raise RuntimeError(
        "The FastReID wrapper vendored by Deep-OC-SORT is not part of LyTrackNet. "
        "Set tracker.reid.backend to a backend of lytrack.tracker.appearance instead."
    )


def _import(name: str):
    """Import an upstream module quietly: its docstrings contain invalid escape sequences that
    Python 3.12+ reports as SyntaxWarning. The files are vendored unmodified, so they stay."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid escape sequence", category=SyntaxWarning)
        return importlib.import_module(name)


def _add_to_path() -> None:
    marker = THIRD_PARTY_DIR / "trackers" / "ocsort_embedding" / "ocsort.py"
    if not marker.exists():
        raise FileNotFoundError(f"Deep-OC-SORT sources not found at {THIRD_PARTY_DIR}")
    root = str(THIRD_PARTY_DIR)
    if root not in sys.path:
        sys.path.append(root)
    loaded = sys.modules.get("trackers")
    if loaded is not None:
        location = getattr(loaded, "__file__", None) or ""
        if location and not Path(location).resolve().is_relative_to(THIRD_PARTY_DIR):
            raise RuntimeError(f"'trackers' is already imported from {location}; it would shadow the Deep-OC-SORT package")


def load_upstream() -> SimpleNamespace:
    """Return the upstream modules LyTrackNet builds on: ``ocsort``, ``association``, ``cmc``, ``embedding``."""
    _add_to_path()
    for name in _PLACEHOLDERS:
        if name not in sys.modules and _unavailable(name):
            placeholder = types.ModuleType(name)
            placeholder.__doc__ = "Placeholder registered by lytrack.tracker; the real module is not available."
            placeholder.__lytrack_placeholder__ = True
            if name.endswith("fastreid_adaptor"):
                placeholder.FastReID = _vendored_fastreid  # name imported by embedding.py
            sys.modules[name] = placeholder
    package = "trackers.ocsort_embedding"
    return SimpleNamespace(
        ocsort=_import(f"{package}.ocsort"),
        association=_import(f"{package}.association"),
        cmc=_import(f"{package}.cmc"),
        embedding=_import(f"{package}.embedding"),
        kalmanfilter=_import(f"{package}.kalmanfilter"),
    )

"""Import the pinned EMCAD and EMO repositories, unmodified, for LyFocusDet.

EMCAD (``lib/decoders.py``) supplies CAB, SAB, MSDC and MSCB, the blocks of MSCAM
(Eq. 1-5). EMO (``model/emo.py``) supplies iRMB (Eq. 6). Both live in
``third_party/`` after ``scripts/fetch_third_party.py``; their licences forbid
redistribution, so neither their code nor copies of it are in this package.

The two repositories call their packages ``lib`` and ``model``. Those names are
too generic to put on ``sys.path`` (and EMO's ``model/__init__.py`` imports
whatever ``model/*.py`` the current working directory holds), so the files are
loaded from their paths under private module names inside this package, with the
pre-0.9 ``timm`` import paths they use mapped onto the installed timm.

After loading, every block class is re-homed to this module: ``CAB.__module__``
becomes ``"lytrack.detector.upstream"``. A model saved with ``torch.save`` then
refers to ``lytrack.detector.upstream.CAB`` and reloads wherever
``lytrack.detector`` is importable and ``third_party/`` is present.

The location of ``third_party/`` is the one next to the package unless the
environment variable ``LYTRACK_THIRD_PARTY_DIR`` points elsewhere.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path
from types import ModuleType
from typing import List

THIRD_PARTY_ENV = "LYTRACK_THIRD_PARTY_DIR"
# repository name -> file that defines the blocks (the names are those of tests/helpers.py)
_FILES = {"EMCAD": "lib/decoders.py", "EMO": "model/emo.py"}
_PRIVATE = __name__.rsplit(".", 1)[0] + "._upstream"


def third_party_root() -> Path:
    """Directory that holds the fetched ``EMCAD/`` and ``EMO/`` repositories."""
    override = os.environ.get(THIRD_PARTY_ENV)
    return Path(override) if override else Path(__file__).resolve().parents[2] / "third_party"


def _missing(name: str) -> ImportError:
    return ImportError(
        f"third_party/{name} is missing ({third_party_root() / name}); "
        "run `python scripts/fetch_third_party.py` from the package root first"
    )


def _load(private_name: str, path: Path) -> ModuleType:
    """Execute the file ``path`` as the module ``private_name`` and return it."""
    spec = importlib.util.spec_from_file_location(private_name, path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[private_name] = module
    spec.loader.exec_module(module)
    return module


def _alias(old: str, source) -> None:
    """Register ``sys.modules[old]`` as a module exposing every public name of ``source``."""
    module = types.ModuleType(old)
    for key, value in vars(source).items():
        if not key.startswith("_"):
            setattr(module, key, value)
    sys.modules[old] = module


def _timm_compatibility() -> None:
    """Give EMO the timm import paths of timm 0.6 when the installed timm has moved them."""
    def available(name: str) -> bool:
        try:
            importlib.import_module(name)
            return True
        except ImportError:
            return False

    if not available("timm.models.layers"):
        _alias("timm.models.layers", importlib.import_module("timm.layers"))
    layers = importlib.import_module("timm.models.layers")
    if not available("timm.models.layers.activations"):
        _alias("timm.models.layers.activations", layers)
        sys.modules["timm.models.layers.activations"].create_act = layers.create_act_layer
    if not available("timm.models.layers.weight_init"):
        _alias("timm.models.layers.weight_init", layers)
    for old, new in (
        ("timm.models.efficientnet_blocks", "timm.models._efficientnet_blocks"),
        ("timm.models.efficientnet_builder", "timm.models._efficientnet_builder"),
    ):
        if not available(old):
            sys.modules[old] = importlib.import_module(new)


def _load_emcad(root: Path) -> List[ModuleType]:
    return [_load(f"{_PRIVATE}.emcad_decoders", root / _FILES["EMCAD"])]


def _load_emo(root: Path) -> List[ModuleType]:
    _timm_compatibility()
    registry = _load(f"{_PRIVATE}.emo_registry", root / "util" / "registry.py")
    # emo.py does ``from model import MODEL`` and ``from model.basic_modules import ...``:
    # those two names are lent to it only while it executes.
    package = types.ModuleType("model")
    package.__path__ = [str(root / "model")]  # type: ignore[attr-defined]
    package.MODEL = registry.Registry("Model")
    basic = _load(f"{_PRIVATE}.emo_basic_modules", root / "model" / "basic_modules.py")
    lent = {"model": package, "model.basic_modules": basic}
    previous = {name: sys.modules.get(name) for name in lent}
    sys.modules.update(lent)
    try:
        emo = _load(f"{_PRIVATE}.emo", root / "model" / "emo.py")
    finally:
        for name, module in previous.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return [basic, emo]


def _rehome(modules: List[ModuleType]) -> None:
    """Make the block classes defined in ``modules`` members of this module, for pickling."""
    import torch

    for module in modules:
        for name, value in list(vars(module).items()):
            if (
                isinstance(value, type)
                and issubclass(value, torch.nn.Module)
                and value.__module__ == module.__name__
            ):
                value.__module__ = __name__
                globals()[name] = value


def _load_all() -> None:
    root = third_party_root()
    modules: List[ModuleType] = []
    for name, loader in (("EMCAD", _load_emcad), ("EMO", _load_emo)):
        if not (root / name / _FILES[name]).is_file():
            raise _missing(name)
        modules.extend(loader(root / name))
    _rehome(modules)


_load_all()

#: Blocks of MSCAM (EMCAD) and the attention block (EMO), as defined upstream.
__all__ = ["CAB", "SAB", "MSDC", "MSCB", "iRMB", "ConvNormAct"]

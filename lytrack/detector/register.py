"""Register LyTrackNet's layers with ultralytics without touching ultralytics' sources.

ultralytics builds a model from its YAML with ``ultralytics.nn.tasks.parse_model``.
That function takes layer classes from the globals of ``ultralytics.nn.tasks`` and,
for the layers it knows (``Conv``, ``C2f``, ``SPPF``, ...), works out the input and
output channels from the YAML, applies the width and depth multiples and inserts
the repeat count. A layer it does not know gets its YAML arguments verbatim and is
taken to keep the channel count, which does not fit a C2f replacement that follows
a ``Concat``.

The layers registered here are therefore handled as members of the C2f family:
:func:`parse_model` rewrites their YAML entries to ``C2f`` and swaps the name
``C2f`` in ``ultralytics.nn.tasks`` for a stand-in that builds the right class for
each entry in turn. ultralytics' own parser then does the channel bookkeeping, and
a registered class takes the same arguments as ``C2f``::

    Layer(c1, c2, n=1, *extra_arguments_from_the_yaml)

For a layer that keeps the channel count (MSCAM) the YAML repeats the channel
argument of its input layer, e.g. ``[-1, 1, MSCAM, [1024]]`` after ``SPPF, [1024]``.
"""
from __future__ import annotations

import copy
from typing import Dict, List, Type

import torch.nn as nn
from ultralytics.nn import tasks
from ultralytics.nn.modules import C2f

#: YAML layer name -> class with the ``C2f`` calling convention
LAYERS: Dict[str, Type[nn.Module]] = {}

_stock_parse_model = tasks.parse_model  # ultralytics' own function, captured before anything replaces it


class _StandIn:
    """Takes the place of the name ``C2f`` during one parse and builds ``classes`` in call order."""

    def __init__(self, classes: List[Type[nn.Module]]) -> None:
        self.classes = list(classes)

    def __call__(self, *args, **kwargs):
        if not self.classes:
            raise RuntimeError("lytrack.detector: ultralytics called the C2f stand-in more often than the YAML has C2f layers")
        return self.classes.pop(0)(*args, **kwargs)


def parse_model(d, ch, verbose=True):
    """ultralytics' ``parse_model``, extended with the layers in :data:`LAYERS`.

    A YAML without any registered layer is handed to ultralytics' function unchanged.
    """
    layers: List[list] = d["backbone"] + d["head"]
    if not any(layer[2] in LAYERS for layer in layers):
        return _stock_parse_model(d, ch, verbose)
    classes = [LAYERS[layer[2]] if layer[2] in LAYERS else C2f for layer in layers if layer[2] == "C2f" or layer[2] in LAYERS]
    d = copy.deepcopy(d)
    for section in ("backbone", "head"):
        for layer in d[section]:
            if layer[2] in LAYERS:
                layer[2] = "C2f"
    saved = tasks.C2f
    tasks.C2f = _StandIn(classes)
    try:
        model, save = _stock_parse_model(d, ch, verbose)
    finally:
        tasks.C2f = saved
    for layer in model:  # ultralytics labels a layer with str(class); the stand-in would leave a memory address there
        if "_StandIn" in getattr(layer, "type", ""):
            layer.type = f"{type(layer).__module__}.{type(layer).__name__}"
    return model, save


def register_layer(name: str, layer: Type[nn.Module]) -> None:
    """Make ``layer`` usable under ``name`` in a model YAML."""
    if not (isinstance(layer, type) and issubclass(layer, nn.Module)):
        raise TypeError(f"{name}: a torch.nn.Module subclass is expected, got {layer!r}")
    LAYERS[name] = layer
    setattr(tasks, name, layer)  # the namespace ultralytics' parser reads, as for any custom layer
    install()


def install() -> None:
    """Route ``ultralytics.nn.tasks.parse_model`` through :func:`parse_model` (idempotent)."""
    if not getattr(tasks.parse_model, "_lytrack", False):
        parse_model._lytrack = True  # type: ignore[attr-defined]
        tasks.parse_model = parse_model

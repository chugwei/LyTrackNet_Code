"""The two blocks LyFocusDet adds to YOLOv8s: MSCAM and C2f_iRMB.

MSCAM, Eq. (1) to (5) of the paper, is composed here from the blocks of the
EMCAD repository (``CAB``, ``SAB``, ``MSCB``); C2f_iRMB, Eq. (6), puts the iRMB
block of the EMO repository in place of the bottlenecks of ``C2f``. The upstream
code is imported unmodified by :mod:`lytrack.detector.upstream`.

Both classes take the ``C2f`` calling convention ``(c1, c2, n, *extra)`` so that
they can be registered with ultralytics, see :mod:`lytrack.detector.register`.
Their internal options come from :data:`OPTIONS`; a configuration overrides them
under ``detector.blocks``, e.g. ``detector.blocks.irmb.exp_ratio=2.0``.
"""
from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn
from ultralytics.nn.modules import Conv

from lytrack.config import deep_update

from .register import register_layer

#: Options of the blocks, used unless the configuration sets ``detector.blocks.<name>.<key>``.
DEFAULTS = {
    # MSCB: EMCAD builds its deepest MSCAM with these values (EMCAD.__init__, expansion_factor=6)
    "mscam": {"cab_ratio": 16, "sab_kernel": 7, "kernels": [1, 3, 5], "expansion": 6, "add": True},
    # iRMB: the EMO defaults (window attention, 7 x 7), with
    #  - exp_ratio 5, the largest value EMO uses;
    #  - dim_head 32 so that every hidden width of YOLOv8s (32, 64, 128, 256) splits into heads.
    "irmb": {
        "exp_ratio": 5.0,
        "dim_head": 32,
        "window_size": 7,
        "attn_s": True,
        "se_ratio": 0.0,
        "qkv_bias": False,
        "v_group": False,
        "attn_pre": False,
    },
}

#: The options in force; see :func:`set_options`.
OPTIONS = copy.deepcopy(DEFAULTS)


def set_options(cfg) -> None:
    """Make the block options of ``cfg`` active (``cfg`` may be ``None`` for the defaults)."""
    given = {key: value for key, value in (cfg.get_path("detector.blocks") or {}).items() if key in DEFAULTS}
    OPTIONS.clear()
    OPTIONS.update(deep_update(DEFAULTS, given))


class MSCAM(nn.Module):
    """Multi-scale convolutional attention module.

    Eq. (1): ``MSCAM(x) = MSCB(SAB(CAB(x)))``; ``CAB`` and ``SAB`` return weights
    upstream, so the products with ``x`` of Eq. (2) and Eq. (3) are taken here, and
    ``MSCB`` adds the shortcut of Eq. (4) itself. The channel count is unchanged.
    """

    def __init__(self, c1: int, c2: Optional[int] = None, n: int = 1, **overrides) -> None:
        super().__init__()
        if n != 1:
            raise ValueError("MSCAM is a single module; the repeat count in the model YAML must be 1")
        if c2 is not None and c2 != c1:
            raise ValueError(
                f"MSCAM keeps the channel count ({c1}), but the model YAML gives {c2}; "
                "repeat the channel argument of the layer that feeds it"
            )
        from .upstream import CAB, MSCB, SAB  # needs third_party/EMCAD

        options = dict(OPTIONS["mscam"], **overrides)
        self.cab = CAB(c1, c1, ratio=options["cab_ratio"])  # Eq. (2)
        self.sab = SAB(options["sab_kernel"])  # Eq. (3)
        self.mscb = MSCB(
            c1,
            c1,
            1,
            kernel_sizes=list(options["kernels"]),
            expansion_factor=options["expansion"],
            dw_parallel=True,  # Eq. (5): the depthwise convolutions all take x
            add=options["add"],  # Eq. (5): their outputs are summed
            activation="relu6",  # R6 of Eq. (4)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cab(x) * x  # Eq. (2)
        x = self.sab(x) * x  # Eq. (3)
        return self.mscb(x)  # Eq. (4), (5)


class C2f_iRMB(nn.Module):
    """``C2f`` with an iRMB block in place of each bottleneck.

    The split and concatenation of ``C2f`` are kept (``cv1`` halves the channels,
    the blocks run in a chain on one half, ``cv2`` merges everything), and the
    ``n`` bottlenecks become ``n`` iRMB blocks, Eq. (6): a 1 x 1 convolution
    expands the value channels, window multi-head attention with ``Q = K = X``
    weights them, a 3 x 3 depthwise convolution with its own skip refines them,
    and a 1 x 1 convolution projects back before the outer shortcut. ``shortcut``
    of ``C2f`` is the outer shortcut of the iRMB blocks.
    """

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5, **overrides) -> None:
        super().__init__()
        from .upstream import iRMB  # needs third_party/EMO

        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        options = dict(OPTIONS["irmb"], **overrides)
        self.m = nn.ModuleList(iRMB(self.c, self.c, has_skip=shortcut, **options) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(block(y[-1]) for block in self.m)
        return self.cv2(torch.cat(y, 1))


register_layer("MSCAM", MSCAM)
register_layer("C2f_iRMB", C2f_iRMB)

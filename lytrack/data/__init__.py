"""Data tools: the synthetic example, the tree-disjoint split and the offline augmentation.

The sub-modules are imported on first use, so ``python -m lytrack.data.synthetic`` and the other
command-line entry points do not execute their module twice::

    from lytrack.data import make_synthetic, split_by_tree, AugmentParams
"""
from __future__ import annotations

import importlib

_EXPORTS = {
    "make_synthetic": "synthetic", "sequences": "synthetic", "VideoConfig": "synthetic", "StillConfig": "synthetic",
    "SEQUENCES": "synthetic", "PAIRED_TREES": "synthetic",
    "split_by_tree": "split_by_tree", "split_images": "split_by_tree", "tree_counts": "split_by_tree",
    "RATIOS": "split_by_tree", "SPLITS": "split_by_tree",
    "AugmentParams": "augment", "augment_split": "augment", "RECIPES": "augment",
}


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(importlib.import_module(f"{__name__}.{_EXPORTS[name]}"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = list(_EXPORTS)

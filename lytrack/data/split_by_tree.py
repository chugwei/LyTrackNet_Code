"""Tree-disjoint split of an image set into train / val / test (Sec. IV-A1).

All frames of one tree must fall into a single split.  Trees are apportioned with the
largest-remainder method so that the tree counts follow ``ratios`` as closely as possible
(46 trees and 6:2:2 give 28 / 9 / 9, the split of the paper); the trees are shuffled with
a seed before they are assigned.

Command line::

    python -m lytrack.data.split_by_tree --manifest manifest.csv --out split.csv [--copy dataset]

``manifest.csv`` has the columns ``image,tree``.  Instead of a manifest, ``--images DIR`` reads
a directory with one sub-directory per tree.  ``--copy DIR`` additionally builds a YOLO layout
``DIR/images/<split>`` and ``DIR/labels/<split>`` (a label is the image path with ``/images/``
replaced by ``/labels/`` and the extension by ``.txt``) and writes ``DIR/data.yaml``.
"""
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SPLITS = ("train", "val", "test")
RATIOS = (0.6, 0.2, 0.2)


def tree_counts(n_trees: int, ratios: Sequence[float] = RATIOS) -> Tuple[int, ...]:
    """Number of trees per split for ``n_trees`` trees (largest-remainder apportionment)."""
    if n_trees < 1 or any(ratio < 0 for ratio in ratios) or sum(ratios) <= 0:
        raise ValueError("need at least one tree and non-negative ratios with a positive sum")
    quotas = [ratio * n_trees for ratio in ratios]
    counts = [int(quota) for quota in quotas]
    # remaining trees go to the splits with the largest fractional remainder; ties favour the order of `ratios`
    order = sorted(range(len(ratios)), key=lambda i: (-(quotas[i] - counts[i]), i))
    for index in order[: n_trees - sum(counts)]:
        counts[index] += 1
    # a split with a positive ratio never stays empty when there are enough trees
    for index, ratio in enumerate(ratios):
        if ratio > 0 and counts[index] == 0 and n_trees >= sum(1 for r in ratios if r > 0):
            donor = max(range(len(ratios)), key=lambda j: counts[j])
            counts[donor] -= 1
            counts[index] = 1
    return tuple(counts)


def split_by_tree(trees: Iterable[str], ratios: Sequence[float] = RATIOS, seed: int = 0) -> Dict[str, List[str]]:
    """Assign whole trees to the splits; returns ``{split: sorted tree list}``."""
    names = sorted({str(tree) for tree in trees})
    wanted = [ratio > 0 for ratio in ratios]
    if sum(wanted) > len(names):
        raise ValueError(f"{len(names)} tree(s) cannot fill {sum(wanted)} non-empty splits")
    order = list(names)
    random.Random(seed).shuffle(order)
    result: Dict[str, List[str]] = {}
    start = 0
    for split, count in zip(SPLITS, tree_counts(len(names), ratios)):
        result[split] = sorted(order[start : start + count])
        start += count
    return result


def split_images(items: Iterable[Tuple[str, str]], ratios: Sequence[float] = RATIOS, seed: int = 0) -> Dict[str, List[str]]:
    """Split ``(image, tree)`` pairs by tree; returns ``{split: sorted image list}``."""
    items = list(items)
    assignment = split_by_tree({tree for _, tree in items}, ratios, seed)
    return {
        split: sorted(image for image, tree in items if tree in set(assignment[split]))
        for split in SPLITS
    }


def read_manifest(path) -> List[Tuple[str, str]]:
    """Read an ``image,tree`` CSV (paths are taken as written)."""
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return [(row["image"], row["tree"]) for row in csv.DictReader(handle)]


def label_path(image: Path) -> Path:
    """YOLO label file of an image: ``.../images/.../name.ext`` -> ``.../labels/.../name.txt``."""
    parts = list(image.parts)
    indexes = [i for i, part in enumerate(parts) if part == "images"]
    if indexes:
        parts[indexes[-1]] = "labels"
    return Path(*parts).with_suffix(".txt")


def write_split(path, items: Sequence[Tuple[str, str]], assignment: Dict[str, List[str]]) -> None:
    """Write ``image,tree,split`` rows sorted by split and image."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    owner = {tree: split for split, trees in assignment.items() for tree in trees}
    rows = sorted(((image, tree, owner[tree]) for image, tree in items), key=lambda row: (SPLITS.index(row[2]), row[0]))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "tree", "split"])
        writer.writerows(rows)


def copy_yolo_layout(items: Sequence[Tuple[str, str]], assignment: Dict[str, List[str]], out_dir, base: Path = None) -> Path:
    """Copy images (and their labels when they exist) into ``out_dir/images/<split>`` and ``out_dir/labels/<split>``.

    Relative image paths are resolved against ``base``.  Returns the path of ``out_dir/data.yaml``.
    """
    out_dir = Path(out_dir)
    base = Path(base) if base is not None else Path.cwd()
    owner = {tree: split for split, trees in assignment.items() for tree in trees}
    taken = {}
    for image, tree in items:
        source = Path(image)
        if not source.is_absolute():
            source = base / source
        split = owner[tree]
        stem = source.stem
        if stem in taken.setdefault(split, set()):            # two trees with the same file name
            stem = f"{tree}_{stem}"
        taken[split].add(stem)
        image_out = out_dir / "images" / split / (stem + source.suffix)
        label_out = out_dir / "labels" / split / (stem + ".txt")
        image_out.parent.mkdir(parents=True, exist_ok=True)
        label_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, image_out)
        label = label_path(source)
        if label.exists():
            shutil.copyfile(label, label_out)
        else:
            label_out.write_text("", encoding="utf-8")
    yaml = out_dir / "data.yaml"
    yaml.write_text(
        "# Written by lytrack.data.split_by_tree; paths are relative to this file.\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "nc: 1\nnames:\n  0: litchi\n",
        encoding="utf-8",
    )
    return yaml


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", help="CSV with the columns image,tree")
    source.add_argument("--images", help="directory with one sub-directory per tree")
    parser.add_argument("--out", required=True, help="CSV to write: image,tree,split")
    parser.add_argument("--ratios", type=float, nargs=3, default=list(RATIOS), metavar="R", help="train val test (default 0.6 0.2 0.2)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--copy", help="also build a YOLO layout in this directory")
    args = parser.parse_args(argv)

    base = Path.cwd()
    if args.manifest:
        base = Path(args.manifest).resolve().parent
        items = read_manifest(args.manifest)
    else:
        root = Path(args.images)
        base = root
        items = sorted((path.relative_to(root).as_posix(), path.parent.name) for path in root.rglob("*") if path.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if not items:
        parser.error("no images found")
    assignment = split_by_tree({tree for _, tree in items}, args.ratios, args.seed)
    write_split(args.out, items, assignment)
    for split in SPLITS:
        trees = assignment[split]
        images = sum(1 for _, tree in items if tree in set(trees))
        print(f"{split}: {len(trees)} tree(s), {images} image(s)")
    if args.copy:
        print(f"YOLO layout: {copy_yolo_layout(items, assignment, args.copy, base)}")
    print(f"split file: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

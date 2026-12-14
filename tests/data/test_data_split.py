"""Tree-disjoint 6:2:2 split (Sec. IV-A1)."""
import csv
from pathlib import Path

import pytest

from lytrack.data import split_by_tree as module


def test_tree_counts_follow_the_ratios():
    assert module.tree_counts(10) == (6, 2, 2)
    assert module.tree_counts(46) == (28, 9, 9)        # the paper: 28 / 9 / 9 trees, 300 / 100 / 100 images
    assert module.tree_counts(5) == (3, 1, 1)
    assert module.tree_counts(7) == (4, 2, 1)
    assert module.tree_counts(100) == (60, 20, 20)
    assert module.tree_counts(10, (0.8, 0.2, 0.0)) == (8, 2, 0)
    for trees in range(3, 60):
        counts = module.tree_counts(trees)
        assert sum(counts) == trees and min(counts) >= 1
        assert all(abs(count - ratio * trees) < 1 for count, ratio in zip(counts, module.RATIOS))


def test_small_tree_sets():
    assert module.tree_counts(1) == (1, 0, 0)
    assert module.tree_counts(2) == (1, 1, 0)
    assert module.tree_counts(3) == (1, 1, 1)          # every split keeps at least one tree
    with pytest.raises(ValueError):
        module.tree_counts(0)
    with pytest.raises(ValueError):
        module.tree_counts(10, (0.0, 0.0, 0.0))


def test_split_is_disjoint_complete_and_seeded():
    trees = [f"tree{index:02d}" for index in range(46)]
    split = module.split_by_tree(trees, seed=0)
    assert list(split) == ["train", "val", "test"]
    assert [len(split[name]) for name in split] == [28, 9, 9]
    everything = sorted(tree for names in split.values() for tree in names)
    assert everything == trees                       # every tree exactly once
    assert split == module.split_by_tree(reversed(trees), seed=0)
    assert split != module.split_by_tree(trees, seed=1)
    with pytest.raises(ValueError):
        module.split_by_tree(["a", "b"])


def test_images_follow_their_tree():
    items = [(f"t{tree}_{image}.png", f"t{tree}") for tree in range(10) for image in range(3)]
    split = module.split_images(items, seed=0)
    owner = {}
    for name, images in split.items():
        for image in images:
            owner.setdefault(image.split("_")[0], set()).add(name)
    assert all(len(names) == 1 for names in owner.values())          # a tree never spans two splits
    assert sorted(sum(split.values(), [])) == sorted(image for image, _ in items)
    assert {name: len(images) for name, images in split.items()} == {"train": 18, "val": 6, "test": 6}


def test_command_line_with_one_directory_per_tree(tmp_path):
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    images = tmp_path / "raw"
    for tree in range(4):
        (images / f"tree{tree}").mkdir(parents=True)
        for index in range(2):
            (images / f"tree{tree}" / f"{index}.png").write_bytes(b"\x89PNG fake")
    (images / "tree0" / "0.txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")     # the only labelled image
    out = tmp_path / "split.csv"
    completed = subprocess.run(
        [sys.executable, "-m", "lytrack.data.split_by_tree", "--images", str(images), "--out", str(out), "--copy", str(tmp_path / "set")],
        cwd=str(root), capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert completed.returncode == 0, completed.stderr
    with out.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 8 and {row["split"] for row in rows} == {"train", "val", "test"}
    assert len({row["tree"] for row in rows if row["split"] == "train"}) == 2      # 4 trees -> 2 / 1 / 1
    built = tmp_path / "set"
    assert sorted(path.name for path in (built / "images").iterdir()) == ["test", "train", "val"]
    assert sum(1 for _ in (built / "images").rglob("*.png")) == 8
    labels = list((built / "labels").rglob("*.txt"))
    assert len(labels) == 8 and sum(1 for path in labels if path.read_text(encoding="utf-8")) == 1


def test_manifest_split_and_copy(tmp_path):
    manifest = tmp_path / "manifest.csv"
    (tmp_path / "raw" / "images").mkdir(parents=True)
    (tmp_path / "raw" / "labels").mkdir(parents=True)
    items = []
    for tree in ("a", "b", "c", "d", "e"):
        (tmp_path / "raw" / "images" / f"{tree}.png").write_bytes(b"img")
        (tmp_path / "raw" / "labels" / f"{tree}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        items.append((f"raw/images/{tree}.png", tree))
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "tree"])
        writer.writerows(items)
    read = module.read_manifest(manifest)
    assert read == items
    assignment = module.split_by_tree([tree for _, tree in read], seed=0)
    split_file = tmp_path / "out" / "split.csv"
    module.write_split(split_file, read, assignment)
    assert split_file.read_text(encoding="utf-8").splitlines()[0] == "image,tree,split"
    yaml = module.copy_yolo_layout(read, assignment, tmp_path / "yolo", manifest.parent)
    assert yaml.exists()
    assert sum(1 for _ in (tmp_path / "yolo" / "images").rglob("*.png")) == 5
    assert sum(1 for _ in (tmp_path / "yolo" / "labels").rglob("*.txt")) == 5


def test_label_path_follows_the_yolo_layout():
    assert module.label_path(Path("data/images/train/a.png")) == Path("data/labels/train/a.txt")
    assert module.label_path(Path("data/z.png")) == Path("data/z.txt")

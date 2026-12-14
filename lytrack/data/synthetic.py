"""Synthetic example data for LyTrackNet (seeded and reproducible, under 5 MB).

    python -m lytrack.data.synthetic --out examples/synthetic

``detect/``  YOLO detection set of 320 x 320 images, single class ``litchi``: clusters of red
             fruits on a green canopy with speckle noise, partly hidden behind leaves, with a
             near/far fruit size per tree.  Trees are split 6:2:2 (Sec. IV-A1); the split is in
             ``detect/split.csv``.
``video/``   Three sequences of 320 x 180 BGR frames.  The scene is a textured cylinder seen in
             cylindrical projection (one image column per azimuth) and the camera travels along it
             at a constant speed.  The loop-closure monitor of Eq. (14) compares every 10th frame
             with the first one, so the SSIM falls while the view leaves the start and rises again
             when the camera returns:

               one_loop    one circuit in 200 frames, then 40 frames in which the camera brakes to
                           a stop next to the starting point (240 frames)
               two_loops   two circuits without a reset: back at the start at frame 200 and at the end
               no_return   the camera translates along a scene that never repeats (200 frames)

             ``dets.txt`` / ``dets.json`` stand in for the detector (ground truth with jitter,
             misses and a few false alarms), ``gt.txt`` holds the visible ground-truth boxes with
             their IDs, ``reference.json`` the number of distinct ground-truth IDs.
``paired/``  Per-tree counts of twelve synthetic trees for the paired bootstrap and the Wilcoxon
             test: ``reference.csv``, ``lytracknet.csv``, ``deepocsort.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from lytrack import formats
from lytrack.data.split_by_tree import SPLITS, split_by_tree

WIDTH, HEIGHT = 320, 180
PAD = 2                               # panorama rows / columns kept around the frame for camera shake
CANOPY = (26, 0, 28)                  # B, R of the canopy (G carries the texture)
FRUIT = (26, 40, 200)                 # BGR of a fruit
LEAF = (26, 48, 28)                   # BGR of a foreground leaf
SEQUENCES = ("one_loop", "two_loops", "no_return")
PAIRED_TREES = 12
PNG_OPTIONS = [cv2.IMWRITE_PNG_COMPRESSION, 9]


@dataclass(frozen=True)
class VideoConfig:
    """Rendering and detector-noise settings of the video sequences."""

    loop_frames: int = 200            # frames per circuit
    tail_frames: int = 40             # frames one_loop keeps running after the first return
    speed: int = 4                    # panorama pixels travelled per frame
    cell: Tuple[int, int] = (3, 67)   # rows, columns of the fine canopy blocks, px; the column width sets
                                     # how far the view can move before the SSIM with the template is lost
    coarse_cell: Tuple[int, int] = (92, 160)   # rows, columns of the coarse luminance blocks
    fine_levels: Tuple[int, ...] = (-60, -20, 20, 60)
    coarse_levels: Tuple[int, ...] = (-16, -8, 0, 8, 16)
    base: int = 104                   # mean green level of the canopy
    jitter: Tuple[int, int] = (1, 0)  # horizontal, vertical amplitude of the handheld shake, px
    min_fruits: int = 30
    max_fruits: int = 60
    min_size: int = 11                # fruit diameter, px (odd values up to max_size); a fruit must overlap
    max_size: int = 19                # itself after one frame of motion for a track to start
    occluder_prob: float = 0.35       # share of fruits that pass behind a foreground leaf
    occluder_speed: float = 3.0       # foreground leaves move this many px per frame relative to the canopy
    miss: float = 0.08                # detector: miss probability of a fully visible fruit
    miss_occluded: float = 0.35       # detector: extra miss probability of a hidden fruit
    miss_small: float = 0.08          # detector: extra miss probability of the smallest fruit
    small_size: float = 13.0
    det_jitter: float = 0.6           # detector: box centre noise, px
    det_size_jitter: float = 0.08     # detector: relative box size noise
    false_alarm: float = 0.12         # detector: probability of one spurious box per frame


@dataclass(frozen=True)
class StillConfig:
    """Settings of the detection images."""

    size: int = 320
    trees: int = 10
    images_per_tree: int = 3
    leaf_cell: int = 12               # side of the canopy blocks, px
    noise_cell: int = 2               # side of the speckle noise blocks, px
    noise_levels: Tuple[int, ...] = (-14, -7, 0, 7, 14)   # speckle offsets, green levels
    min_clusters: int = 3
    max_clusters: int = 7
    min_per_cluster: int = 2
    max_per_cluster: int = 6
    occluder_prob: float = 0.3        # share of fruits partly hidden behind a leaf


@dataclass(frozen=True)
class Sequence:
    name: str
    n_frames: int
    periodic: bool                    # True: the scene repeats every circuit


@dataclass(frozen=True)
class Tree:
    """Look of one tree in the detection set."""

    name: str
    shades: np.ndarray                # (5, 3) canopy colours, BGR, dark to bright
    diameter: int                     # typical fruit diameter, px


class Fruit:
    """One fruit of a video: a fixed identity at a fixed place of the scene."""

    def __init__(self, ident: int, u: int, y: int, size: int):
        self.ident, self.u, self.y, self.size = ident, u, y, size
        self.leaf = None              # (panorama position, width, height) of a leaf hiding it once


def sequences(cfg: VideoConfig) -> Tuple[Sequence, ...]:
    """The three sequences implied by ``cfg``."""
    loop = cfg.loop_frames
    return (
        Sequence("one_loop", loop + cfg.tail_frames, True),
        Sequence("two_loops", 2 * loop, True),
        Sequence("no_return", loop, False),
    )


# ----------------------------------------------------------------------------------------------------------------
# Video sequences
# ----------------------------------------------------------------------------------------------------------------
def _mosaic(rng, height, width, cell, levels, brick=False):
    """Random piecewise-constant field of blocks measuring ``cell`` (rows, columns) px."""
    rows, columns = cell
    grid_rows = -(-height // rows)
    grid_columns = -(-width // columns)
    half = rng.choice(np.asarray(levels, dtype=np.int16), size=(grid_rows, 2 * grid_columns))
    if brick:
        half[1::2] = np.roll(half[1::2], 1, axis=1)    # odd block rows are offset by half a block
    grid = half.reshape(grid_rows, grid_columns, 2)[:, :, 0]
    field = np.repeat(np.repeat(grid, rows, axis=0), columns, axis=1)
    return field[:height, :width]


def _panorama(rng, period, cfg: VideoConfig, extent):
    """Green channel of the canopy.  Columns ``PAD .. PAD + extent - 1`` are the pixels the camera
    sees; the scene repeats every ``period`` columns (0: it never repeats)."""
    rows = HEIGHT + 2 * PAD
    width = period or extent + PAD
    field = _mosaic(rng, rows, width, cfg.coarse_cell, cfg.coarse_levels) + _mosaic(
        rng, rows, width, cfg.cell, cfg.fine_levels, brick=True
    )
    field = np.clip(cfg.base + field, 0, 255).astype(np.uint8)
    repeats = -(-(extent + 2 * PAD) // width)
    return np.tile(field, (1, repeats))[:, : extent + 2 * PAD]


def _shifts(spec: Sequence, cfg: VideoConfig) -> np.ndarray:
    """Panorama offset of every frame, px.  After the first return of one_loop the camera keeps
    moving but brakes to a standstill (ease-out) instead of starting a second circuit."""
    frames = np.arange(spec.n_frames)
    if spec.name == "one_loop":
        tail = np.clip(frames - cfg.loop_frames, 0, None) / cfg.tail_frames
        eased = 1.0 - (1.0 - tail) ** 4
        offsets = np.where(frames < cfg.loop_frames, cfg.speed * frames, cfg.speed * (cfg.loop_frames + cfg.tail_frames * eased / 4.0))
        return np.rint(offsets).astype(int)
    return cfg.speed * frames


def _shake(rng, n_frames, amplitude):
    """Integer (x, y) offset of every frame: a bounded random walk starting at (0, 0)."""
    steps = rng.integers(-1, 2, size=(n_frames, 2))
    amplitude = np.asarray(amplitude)
    walk = np.clip(np.cumsum(steps, axis=0), -amplitude, amplitude)
    walk[0] = 0
    return walk


def _lf(*paths) -> None:
    """Rewrite text files with LF line endings so that the example is identical on every platform."""
    for path in paths:
        path = Path(path)
        data = path.read_bytes()
        if b"\r\n" in data:
            path.write_bytes(data.replace(b"\r\n", b"\n"))


def _longest_run(hidden, low, high):
    """Start and length of the longest run of columns in ``[low, high)`` that are not ``hidden``."""
    best_start, best_length, start, length = low, 0, low, 0
    for index in range(low, high):
        if hidden[index]:
            start, length = index + 1, 0
        else:
            length += 1
            if length > best_length:
                best_start, best_length = start, length
    return best_start, best_length


def _odd(rng, low, high):
    """A random odd integer in [low, high]."""
    return int(rng.choice(np.arange(low + (low % 2 == 0), high + 1, 2)))


def _disc(width, height=None):
    """Boolean ellipse mask of the given size."""
    height = width if height is None else height
    yy, xx = np.mgrid[0:height, 0:width]
    return ((xx - (width - 1) / 2) / width) ** 2 + ((yy - (height - 1) / 2) / height) ** 2 <= 0.25


def _blit(frame, mask, left, top, color):
    """Paint ``color`` through ``mask`` at (left, top); parts outside the frame are dropped."""
    height, width = mask.shape
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(left + width, frame.shape[1]), min(top + height, frame.shape[0])
    if x1 > x0 and y1 > y0:
        region = frame[y0:y1, x0:x1]
        region[mask[y0 - top : y1 - top, x0 - left : x1 - left]] = color


def _place_fruits(rng, spec, cfg: VideoConfig, arc, shifts, shake) -> List[Fruit]:
    """Scatter 30-60 fruits in clusters along the part of the panorama the camera covers."""
    period = cfg.speed * cfg.loop_frames if spec.periodic else 0

    def gap(a, b):
        distance = abs(a - b)
        return min(distance, period - distance) if period else distance

    fruits: List[Fruit] = []
    wanted = int(rng.integers(cfg.min_fruits, cfg.max_fruits + 1))
    for _ in range(20000):
        if len(fruits) >= wanted:
            break
        size = _odd(rng, cfg.min_size, cfg.max_size)
        if fruits and rng.random() < 0.6:
            near = fruits[int(rng.integers(len(fruits)))]
            u = int(near.u + rng.integers(-24, 25)) % arc
            y = int(near.y + rng.integers(-16, 17))
        else:
            u, y = int(rng.integers(0, arc)), int(rng.integers(6, HEIGHT - 6))
        y = int(np.clip(y, size // 2 + PAD + 1, HEIGHT - size // 2 - PAD - 2))
        # 12 px of canopy stay between the boxes of two fruits, whatever their size
        if all(gap(u, other.u) > (size + other.size) / 2 + 12 or abs(y - other.y) > (size + other.size) / 2 + 12 for other in fruits):
            fruits.append(Fruit(len(fruits) + 1, u, y, size))

    # A foreground leaf moves faster than the canopy (parallax) and hides the fruit once while it passes.
    for fruit in fruits:
        if rng.random() >= cfg.occluder_prob:
            continue
        x = fruit.u - shifts - shake[:, 0]
        if period:
            x = x % period
        crossing = np.flatnonzero((x > WIDTH * 0.2) & (x < WIDTH * 0.8) & (np.arange(len(x)) < cfg.loop_frames))
        if len(crossing):
            moment = int(rng.choice(crossing))
            fruit.leaf = (fruit.u - shifts[moment] + cfg.occluder_speed * moment, _odd(rng, int(2.4 * fruit.size), int(2.8 * fruit.size)),
                          _odd(rng, int(1.6 * fruit.size), int(1.9 * fruit.size)))
    return fruits


def _simulate_detections(rng, boxes, visible, cfg: VideoConfig):
    """Detector stand-in: jittered copies of the ground truth with misses and a few false alarms."""
    rows = []
    for (x, y, w, h), seen in zip(boxes, visible):
        p_miss = cfg.miss + cfg.miss_occluded * (1.0 - seen) + cfg.miss_small * max(0.0, (cfg.small_size - w) / cfg.small_size)
        if rng.random() < p_miss:
            continue
        jx, jy = rng.normal(0.0, cfg.det_jitter, 2)
        jw, jh = rng.normal(0.0, cfg.det_size_jitter, 2)
        conf = float(np.clip(1.0 - abs(rng.normal(0.0, 0.12)) + 0.01 * (w - cfg.small_size), 0.3, 0.99))
        x, y = float(np.clip(x + jx, 0, WIDTH - 2)), float(np.clip(y + jy, 0, HEIGHT - 2))
        rows.append([x, y, min(max(2.0, w * (1.0 + jw)), WIDTH - x), min(max(2.0, h * (1.0 + jh)), HEIGHT - y), conf])
    if rng.random() < cfg.false_alarm:
        size = _odd(rng, cfg.min_size, cfg.max_size)
        rows.append([rng.uniform(4, WIDTH - size - 4), rng.uniform(6, HEIGHT - size - 6), float(size), float(size), rng.uniform(0.3, 0.6)])
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def _render_sequence(out_dir: Path, rng, spec: Sequence, cfg: VideoConfig) -> dict:
    """Write frames/, dets.txt, dets.json, gt.txt and reference.json of one sequence."""
    shifts = _shifts(spec, cfg)
    period = cfg.speed * cfg.loop_frames if spec.periodic else 0
    shake = _shake(rng, spec.n_frames, cfg.jitter)
    extent = int(shifts.max()) + 1 + max(cfg.jitter) + WIDTH
    pano = _panorama(rng, period, cfg, extent)
    arc = period or cfg.speed * spec.n_frames
    fruits = _place_fruits(rng, spec, cfg, arc, shifts, shake)
    masks = {fruit.size: _disc(fruit.size) for fruit in fruits}
    leaf_masks = {fruit.leaf[1:]: _disc(*fruit.leaf[1:]) for fruit in fruits if fruit.leaf}

    frames_dir = out_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    tracks: List[List[float]] = []
    detections: Dict[int, np.ndarray] = {}
    for t, u0 in enumerate(shifts):
        jx, jy = shake[t]
        frame = np.empty((HEIGHT, WIDTH, 3), np.uint8)
        frame[..., 0] = CANOPY[0]
        frame[..., 2] = CANOPY[2]
        frame[..., 1] = pano[jy + PAD : jy + PAD + HEIGHT, u0 + jx + PAD : u0 + jx + PAD + WIDTH]

        leaf_rects = []                        # x, y, width, height of the foreground leaves in this frame
        for fruit in fruits:
            if fruit.leaf:
                leaf = fruit.leaf
                leaf_rects.append((int(round(leaf[0] + cfg.occluder_speed * t - jx - leaf[1] // 2)), fruit.y - jy - leaf[2] // 2, leaf[1], leaf[2]))

        truth: List[List[float]] = []       # id, x, y, w, h of every visible fruit
        visible: List[float] = []           # share of the fruit that is not hidden
        for fruit in fruits:
            x = fruit.u - u0 - jx
            if period:
                x %= period
            if not -fruit.size < x < WIDTH + fruit.size:
                continue
            left, top, size = x - fruit.size // 2, fruit.y - jy - fruit.size // 2, fruit.size
            vis_left, vis_right = max(left, 0), min(left + size, WIDTH)
            if (vis_right - vis_left) < 0.5 * size:
                continue                      # less than half of the fruit has entered the frame
            hidden = np.zeros(size, dtype=bool)
            for leaf_left, leaf_top, leaf_width, leaf_height in leaf_rects:
                if leaf_top <= fruit.y - jy < leaf_top + leaf_height:      # the leaf covers the fruit's middle row
                    a, b = max(leaf_left, vis_left), min(leaf_left + leaf_width, vis_right)
                    if b > a:
                        hidden[a - left : b - left] = True
            start, length = _longest_run(hidden, vis_left - left, vis_right - left)
            if length < 0.3 * (vis_right - vis_left):
                continue                      # hidden behind the leaves
            truth.append([float(fruit.ident), float(left + start), float(top), float(length), float(size)])
            visible.append(length / size)
            _blit(frame, masks[size], left, top, FRUIT)
        for leaf_left, leaf_top, leaf_width, leaf_height in leaf_rects:
            _blit(frame, leaf_masks[(leaf_width, leaf_height)], leaf_left, leaf_top, LEAF)
        if not cv2.imwrite(str(frames_dir / f"frame_{t:05d}.png"), frame, PNG_OPTIONS):
            raise OSError(f"could not write frame {t} of {spec.name}")

        for ident, x, y, w, h in truth:
            tracks.append([t + 1, ident, x, y, w, h, 1.0, -1.0, -1.0, -1.0])
        if truth:
            found = _simulate_detections(rng, np.asarray(truth, dtype=float)[:, 1:], visible, cfg)
            if len(found):
                detections[t] = found

    track_array = np.asarray(tracks, dtype=float).reshape(-1, formats.TRACK_COLUMNS)
    formats.write_tracks(out_dir / "gt.txt", track_array)
    meta = formats.SequenceMeta(width=WIDTH, height=HEIGHT, fps=30.0, n_frames=spec.n_frames)
    formats.write_detections(out_dir / "dets.txt", detections, meta)
    (out_dir / "reference.json").write_text(json.dumps({"count": len(fruits)}) + "\n", encoding="utf-8")
    _lf(out_dir / "reference.json", out_dir / "gt.txt", out_dir / "dets.txt", out_dir / "dets.json")
    return {"n_frames": spec.n_frames, "count": len(fruits), "gt_boxes": int(track_array.shape[0]),
            "det_boxes": int(sum(len(value) for value in detections.values()))}


# ----------------------------------------------------------------------------------------------------------------
# Detection images
# ----------------------------------------------------------------------------------------------------------------
def _tree(rng, name: str) -> Tree:
    """Look of one tree: camera distance 0.5-3.0 m sets the fruit size (Sec. IV-A1), a random brightness
    sets the five canopy shades."""
    distance = float(rng.uniform(0.5, 3.0))
    diameter = int(np.clip(round(24.0 / distance), 6, 20))
    shade = int(rng.integers(-14, 15))
    shades = np.array([(26 + 3 * k, 96 + shade + 26 * (k - 2), 30 + 4 * k) for k in range(5)], dtype=np.uint8)
    return Tree(name, shades, diameter)


def _still(rng, cfg: StillConfig, tree: Tree):
    """Render one detection image; returns (BGR image, normalised YOLO boxes (n, 4), fruits drawn)."""
    size = cfg.size
    image = tree.shades[_mosaic(rng, size, size, (cfg.leaf_cell, cfg.leaf_cell), np.arange(5), brick=True)]
    noise = _mosaic(rng, size, size, (cfg.noise_cell, cfg.noise_cell), cfg.noise_levels, brick=True)
    image[..., 1] = np.clip(image[..., 1].astype(np.int16) + noise, 0, 255)

    fruits: List[Tuple[int, int, int]] = []      # centre x, centre y, diameter
    for _ in range(int(rng.integers(cfg.min_clusters, cfg.max_clusters + 1))):
        cu, cv = (int(value) for value in rng.integers(28, size - 28, 2))
        for _ in range(int(rng.integers(cfg.min_per_cluster, cfg.max_per_cluster + 1))):
            side = _odd(rng, max(5, tree.diameter - 2), tree.diameter + 2)
            x = int(np.clip(cu + rng.integers(-26, 27), side // 2 + 2, size - side // 2 - 3))
            y = int(np.clip(cv + rng.integers(-22, 23), side // 2 + 2, size - side // 2 - 3))
            if all(abs(x - ox) > (side + os) / 2 + 2 or abs(y - oy) > (side + os) / 2 + 2 for ox, oy, os in fruits):
                fruits.append((x, y, side))
    for x, y, side in fruits:
        _blit(image, _disc(side), x - side // 2, y - side // 2, FRUIT)

    leaves: List[Tuple[int, int, int, int]] = []     # x, y, width, height of the leaf rectangles
    for x, y, side in fruits:
        if rng.random() >= cfg.occluder_prob:
            continue
        right = rng.random() < 0.5                 # the leaf covers the right or the left part
        cover = float(rng.uniform(0.2, 0.8))       # share of the fruit width behind the leaf
        width, height = _odd(rng, int(1.8 * side), int(2.2 * side)), _odd(rng, int(1.5 * side), int(1.9 * side))
        left = x - side // 2
        edge = left + (1.0 - cover) * side if right else left + cover * side
        leaves.append((int(round(edge)) if right else int(round(edge)) - width + 1, y - height // 2, width, height))
    for x, y, width, height in leaves:
        _blit(image, _disc(width, height), x, y, LEAF)

    # A fruit is labelled with its longest stretch that no leaf covers at its middle row; fruits of
    # which less than half is visible are left unlabelled, as annotators do.
    boxes: List[List[float]] = []
    for x, y, side in fruits:
        left = x - side // 2
        hidden = np.zeros(side, dtype=bool)
        for leaf_x, leaf_y, width, height in leaves:
            if leaf_y <= y < leaf_y + height:
                a, b = max(leaf_x, left), min(leaf_x + width, left + side)
                if b > a:
                    hidden[a - left : b - left] = True
        start, length = _longest_run(hidden, 0, side)
        if length >= 0.5 * side:
            boxes.append([(left + start + length / 2.0) / size, y / size, length / size, side / size])
    return image, np.asarray(boxes, dtype=float).reshape(-1, 4), len(fruits)


def _make_detect(out_dir: Path, rng, cfg: StillConfig) -> dict:
    """Write the YOLO detection set with a tree-disjoint 6:2:2 split."""
    trees = [_tree(rng, f"tree{index + 1:02d}") for index in range(cfg.trees)]
    assignment = split_by_tree([tree.name for tree in trees], seed=0)     # 6:2:2 of the trees, Sec. IV-A1
    owner = {tree: split for split in SPLITS for tree in assignment[split]}
    rows, labels = [], {}
    for tree in trees:
        for k in range(cfg.images_per_tree):
            image, boxes, drawn = _still(rng, cfg, tree)
            stem = f"{tree.name}_{k}"
            split = owner[tree.name]
            image_file = out_dir / "images" / split / f"{stem}.png"
            label_file = out_dir / "labels" / split / f"{stem}.txt"
            image_file.parent.mkdir(parents=True, exist_ok=True)
            label_file.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(image_file), image, PNG_OPTIONS):
                raise OSError(f"could not write {image_file}")
            label_file.write_text("".join(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for cx, cy, w, h in boxes), encoding="utf-8")
            _lf(label_file)
            rows.append((f"{stem}.png", tree.name, split))
            labels[f"{stem}.png"] = {"boxes": int(len(boxes)), "fruits": drawn}
    with (out_dir / "split.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "tree", "split"])
        writer.writerows(rows)
    (out_dir / "data.yaml").write_text(
        "# Synthetic litchi detection set written by lytrack.data.synthetic (seed 0).\n"
        "# Paths are relative to this file; the split is tree-disjoint (see split.csv).\n"
        "train: images/train\nval: images/val\ntest: images/test\nnc: 1\nnames:\n  0: litchi\n",
        encoding="utf-8",
    )
    _lf(out_dir / "data.yaml")
    return {"data": out_dir / "data.yaml", "images": {split: len(assignment[split]) * cfg.images_per_tree for split in SPLITS}, "labels": labels}


# ----------------------------------------------------------------------------------------------------------------
# Paired counts
# ----------------------------------------------------------------------------------------------------------------
def _make_paired(out_dir: Path, rng) -> dict:
    """Per-tree counts of twelve synthetic trees (132-547 fruits each, the range of the ten main videos).
    Both methods share the difficulty of a tree and scatter around it; DeepOCSort scatters more and
    overcounts slightly more, as in Sec. IV-C."""
    reference = rng.integers(132, 548, size=PAIRED_TREES)
    shared = rng.normal(size=PAIRED_TREES)
    ours = np.rint(reference + 4.0 + 14.0 * (0.7 * shared + 0.7 * rng.normal(size=PAIRED_TREES)))
    baseline = np.rint(reference + 6.0 + 18.0 * (0.7 * shared + 0.7 * rng.normal(size=PAIRED_TREES)))
    names = [f"tree_{index + 1:02d}" for index in range(PAIRED_TREES)]
    formats.write_counts(out_dir / "reference.csv", {name: int(value) for name, value in zip(names, reference)})
    formats.write_counts(out_dir / "lytracknet.csv", {name: max(1, int(value)) for name, value in zip(names, ours)})
    formats.write_counts(out_dir / "deepocsort.csv", {name: max(1, int(value)) for name, value in zip(names, baseline)})
    return {"trees": PAIRED_TREES}


def make_synthetic(out_dir, seed: int = 0, *, video: Optional[VideoConfig] = None, stills: Optional[StillConfig] = None) -> dict:
    """Write the whole synthetic example below ``out_dir`` and return a summary.

    Existing files of the example are overwritten; nothing else is touched.  The summary maps
    ``detect`` to the data YAML, the images per split and the label counts, ``video`` to the frames,
    fruit count and box counts of every sequence, and ``paired`` to the number of trees.
    """
    out = Path(out_dir)
    known = {"detect", "video", "paired"}
    if out.is_dir() and any(entry.name not in known for entry in out.iterdir()) and not any(entry.name in known for entry in out.iterdir()):
        raise FileExistsError(f"{out} holds files that are not part of the synthetic example; choose an empty directory")
    video = video or VideoConfig()
    stills = stills or StillConfig()
    info = {"detect": _make_detect(out / "detect", np.random.default_rng([seed, 1]), stills), "video": {}, "paired": {}}
    for index, spec in enumerate(sequences(video)):
        info["video"][spec.name] = _render_sequence(out / "video" / spec.name, np.random.default_rng([seed, 10 + index]), spec, video)
    info["paired"] = _make_paired(out / "paired", np.random.default_rng([seed, 20]))
    return info


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="output directory, e.g. examples/synthetic")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    info = make_synthetic(args.out, args.seed)
    detect = info["detect"]
    print(f"{args.out}: detect {detect['images']['train']}/{detect['images']['val']}/{detect['images']['test']} images (train/val/test)")
    for name, stats in info["video"].items():
        print(f"{args.out}/video/{name}: {stats['n_frames']} frames, {stats['count']} fruits, "
              f"{stats['gt_boxes']} ground-truth boxes, {stats['det_boxes']} detections")
    print(f"{args.out}/paired: {info['paired']['trees']} trees")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

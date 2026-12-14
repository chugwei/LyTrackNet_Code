"""Offline augmentation of the training split (Sec. IV-A1): every image becomes six.

The training set is expanded from 300 to 1,800 images with geometric transformations (rotation,
vertical flip), colour perturbations (saturation boost, hue shift), Gaussian noise and synthetic
degradations (rain streaks, fog, speckle occlusion); validation and test stay untouched.  The
strengths have defaults, and each one can be changed on the
command line (a strength of 0 switches the transformation off)::

    python -m lytrack.data.augment --data examples/synthetic/detect/data.yaml --out runs/augmented
    python -m lytrack.data.augment --images DIR --labels DIR --out runs/augmented --rotate 20 --fog 0

Copy ``aug00`` is the untouched original (it keeps its file name); copies ``aug01`` .. ``aug05``
apply, in order, rotation, vertical flip, colour, Gaussian noise and one of rain / fog / speckle
occlusion (chosen per image with the seed).  Geometric copies transform the labels with the image;
the other copies keep them.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp")
RECIPES = ("rotate", "flip", "colour", "noise", "degradation")
DEGRADATIONS = ("rain", "fog", "occlusion")


@dataclass
class AugmentParams:
    """Strength of every transformation; ``0`` switches it off."""

    copies: int = 6              # files written per input image (1 original + copies - 1 augmented)
    rotate_deg: float = 15.0     # rotation: angle drawn uniformly from [-rotate_deg, +rotate_deg]
    saturation: float = 1.5      # colour: saturation gain drawn from [1, saturation]
    hue_deg: float = 18.0        # colour: hue shift drawn from [-hue_deg, +hue_deg] degrees
    noise_std: float = 6.0       # Gaussian noise: standard deviation, levels of 0-255
    rain: float = 0.35           # rain: streak density, 0..1
    fog: float = 0.35            # fog: veil opacity, 0..1
    occlusion: float = 0.25      # speckle occlusion: share of the image area covered
    seed: int = 0


# ----------------------------------------------------------------------------------------------------------------
# Labels and single transformations (boxes are YOLO rows ``class cx cy w h`` normalised to 0..1)
# ----------------------------------------------------------------------------------------------------------------
def read_yolo(path) -> np.ndarray:
    """Read a YOLO label file into an array of shape ``(n, 5)``."""
    path = Path(path)
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 5:
                rows.append([float(value) for value in parts[:5]])
    return np.asarray(rows, dtype=float).reshape(-1, 5)


def write_yolo(path, rows) -> None:
    """Write YOLO labels; an empty list writes an empty file (a background image)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.asarray(rows, dtype=float).reshape(-1, 5)
    path.write_text("".join(f"{int(row[0])} " + " ".join(f"{value:.6f}" for value in row[1:]) + "\n" for row in rows), encoding="utf-8")


def _pixels(rows, shape):
    """Normalised YOLO rows -> ``class x y w h`` in pixels, ``x`` and ``y`` being the top-left corner."""
    height, width = shape[:2]
    out = np.array(rows, dtype=float).reshape(-1, 5).copy()
    if len(out):
        out[:, 3] *= width
        out[:, 4] *= height
        out[:, 1] = out[:, 1] * width - 0.5 * out[:, 3]
        out[:, 2] = out[:, 2] * height - 0.5 * out[:, 4]
    return out


def _normalise(rows, shape):
    """Pixel rows ``class x y w h`` (top-left corner) -> normalised YOLO rows ``class cx cy w h``."""
    height, width = shape[:2]
    out = np.array(rows, dtype=float).reshape(-1, 5).copy()
    if len(out):
        out[:, 3] /= width
        out[:, 4] /= height
        out[:, 1] = out[:, 1] / width + 0.5 * out[:, 3]
        out[:, 2] = out[:, 2] / height + 0.5 * out[:, 4]
    return out


def rotate(image, rows, angle_deg):
    """Rotate the image about its centre (empty borders take the mean colour) and turn the boxes with it.

    ``rows`` are pixel rows ``class x y w h`` (top-left origin).  Each box becomes the axis-aligned
    hull of its turned rectangle, clipped to the image; boxes left with a side under 2 px are
    dropped.  Returns ``(image, rows)``.
    """
    height, width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle_deg, 1.0)
    border = [float(value) for value in image.reshape(-1, 3).mean(axis=0)[::-1]]
    out = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border)
    rows = np.array(rows, dtype=float).reshape(-1, 5).copy()
    if not len(rows):
        return out, rows
    x, y, w, h = rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4]
    corners = np.stack([np.stack([x, x + w, x, x + w], axis=1), np.stack([y, y, y + h, y + h], axis=1)], axis=2)   # (n, 4, 2)
    turned = corners @ matrix[:, :2].T + matrix[:, 2]             # every corner of every box
    corner_x, corner_y = turned[..., 0], turned[..., 1]
    x0, y0 = corner_x.min(axis=1), corner_y.min(axis=1)
    x1, y1 = corner_x.max(axis=1), corner_y.max(axis=1)
    x0, y0 = np.clip(x0, 0, width), np.clip(y0, 0, height)
    x1, y1 = np.clip(x1, 0, width), np.clip(y1, 0, height)
    rows[:, 1], rows[:, 2], rows[:, 3], rows[:, 4] = x0, y0, np.maximum(x1 - x0, 0), np.maximum(y1 - y0, 0)
    keep = (rows[:, 3] >= 2) & (rows[:, 4] >= 2)
    return out, rows[keep]


def flip_vertical(image, rows):
    """Top-bottom flip: ``y -> height - (y + h)``; ``x``, ``w`` and ``h`` do not change."""
    rows = np.array(rows, dtype=float).reshape(-1, 5).copy()
    if len(rows):
        rows[:, 2] = image.shape[0] - (rows[:, 2] + rows[:, 4])
    return cv2.flip(image, 0), rows


def jitter_colour(image, saturation_gain, hue_shift_deg):
    """Multiply the HSV saturation and shift the hue (OpenCV stores the hue as 0..179 for 0..360 degrees)."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv = hsv.astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * saturation_gain, 0, 255)
    hsv[..., 0] = np.mod(hsv[..., 0] + hue_shift_deg / 2.0, 180)
    return cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)


def gaussian_noise(image, std, rng):
    """Add zero-mean Gaussian noise of the given standard deviation (levels of 0-255)."""
    if std <= 0:
        return image.copy()
    return np.clip(image.astype(np.float32) + rng.normal(0.0, std, image.shape), 0, 255).astype(np.uint8)


def rain(image, density, rng):
    """Slanted bright streaks over a slightly darkened scene; ``density`` in 0..1 scales their number."""
    out = image.astype(np.float32) * (1.0 - 0.15 * min(max(density, 0.0), 1.0))
    if density > 0:
        height, width = image.shape[:2]
        layer = np.zeros_like(out)
        for _ in range(int(300 * min(density, 1.0))):
            x, y = int(rng.integers(-height // 4, width)), int(rng.integers(-40, height))
            length = int(rng.integers(15, 45))
            cv2.line(layer, (x, y), (x + length // 5, y + length), (150.0, 175.0, 205.0), 1, cv2.LINE_AA)
        out += 0.6 * cv2.GaussianBlur(layer, (3, 3), 0)
    return np.clip(out, 0, 255).astype(np.uint8)


def fog(image, strength):
    """Blend the image with a light veil that thickens towards the bottom; ``strength`` in 0..1."""
    amount = 0.65 * min(max(strength, 0.0), 1.0)
    height = image.shape[0]
    profile = amount * (0.8 + 0.4 * np.arange(height, dtype=np.float32) / max(height - 1, 1))
    veil = np.array([214.0, 208.0, 200.0], dtype=np.float32)          # BGR
    out = image.astype(np.float32) * (1.0 - profile[:, None, None]) + veil * profile[:, None, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def speckle_occlusion(image, share, rng):
    """Paste small leaf-coloured speckles until about ``share`` of the image area is covered."""
    share = min(max(share, 0.0), 1.0)
    out = image.copy()
    height, width = image.shape[:2]
    target = share * height * width
    if target <= 0:
        return out
    base = image.reshape(-1, 3).mean(axis=0)
    covered = 0.0
    smallest = min(height, width)
    while covered < target:
        radius = int(rng.integers(max(2, round(smallest / 64)), max(3, round(smallest / 20))))
        axes = (radius, max(2, int(radius * rng.uniform(0.6, 1.0))))
        colour = [float(value) for value in np.clip(base * rng.uniform(0.55, 0.95), 0, 255)]
        cv2.ellipse(out, (int(rng.integers(0, width)), int(rng.integers(0, height))), axes, float(rng.uniform(0, 180)), 0, 360, colour, -1, cv2.LINE_AA)
        covered += np.pi * axes[0] * axes[1]
    return out


# ----------------------------------------------------------------------------------------------------------------
# Data set level
# ----------------------------------------------------------------------------------------------------------------
def _recipe(index: int, params: AugmentParams, rng) -> Tuple[str, Dict[str, float]]:
    """Transformation of the ``index``-th augmented copy and the strengths actually drawn."""
    if index < len(RECIPES):
        kind = RECIPES[index]
    else:                                   # more than five copies: rotate and degrade at random
        kind = "rotate" if index % 2 else "degradation"
    drawn: Dict[str, float] = {}
    if kind == "rotate":
        drawn["angle"] = float(rng.uniform(-params.rotate_deg, params.rotate_deg)) if params.rotate_deg > 0 else 0.0
    elif kind == "flip":
        drawn["angle"] = 0.0
    elif kind == "colour":
        drawn["saturation"] = float(rng.uniform(1.0, params.saturation)) if params.saturation > 1 else 1.0
        drawn["hue"] = float(rng.uniform(-params.hue_deg, params.hue_deg)) if params.hue_deg > 0 else 0.0
    elif kind == "noise":
        drawn["noise_std"] = params.noise_std
    else:
        choices = [name for name in DEGRADATIONS if getattr(params, name) > 0]
        picked = str(rng.choice(choices)) if choices else "fog"
        drawn["degradation"] = picked
        drawn["strength"] = getattr(params, picked)
    return kind, drawn


def _apply(image, rows, kind: str, drawn: Dict[str, float], rng):
    """Return ``(image, rows, geometric)`` after one recipe."""
    if kind == "rotate":
        return (*rotate(image, rows, drawn["angle"]), True)
    if kind == "flip":
        return (*flip_vertical(image, rows), True)
    if kind == "colour":
        return jitter_colour(image, drawn["saturation"], drawn["hue"]), rows, False
    if kind == "noise":
        return gaussian_noise(image, drawn["noise_std"], rng), rows, False
    strength = drawn["strength"]
    if drawn["degradation"] == "rain":
        return rain(image, strength, rng), rows, False
    if drawn["degradation"] == "fog":
        return fog(image, strength), rows, False
    return speckle_occlusion(image, strength, rng), rows, False


def augment_split(image_dir, label_dir, out_image_dir, out_label_dir, params: Optional[AugmentParams] = None) -> List[dict]:
    """Expand every image of a YOLO split into ``params.copies`` files.

    ``image_dir`` / ``label_dir`` hold the images and their label files (same stem, ``.txt``; a
    missing label means a background image).  Returns one record per written file with the keys
    ``source``, ``image``, ``copy``, ``recipe``, ``params`` and ``boxes``.
    """
    params = params or AugmentParams()
    if params.copies < 1:
        raise ValueError("copies must be at least 1")
    image_dir, label_dir = Path(image_dir), Path(label_dir)
    out_image_dir, out_label_dir = Path(out_image_dir), Path(out_label_dir)
    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(params.seed)
    files = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    records: List[dict] = []
    for path in files:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"could not read image {path}")
        rows = _pixels(read_yolo(label_dir / f"{path.stem}.txt"), image.shape)
        for copy in range(params.copies):
            if copy == 0:
                out, out_rows, kind, drawn = image, rows, "original", {}
                name = path.name
            else:
                kind, drawn = _recipe(copy - 1, params, rng)
                out, out_rows, _ = _apply(image, rows, kind, drawn, rng)
                name = f"{path.stem}_aug{copy:02d}{path.suffix}"
            if not cv2.imwrite(str(out_image_dir / name), out, [cv2.IMWRITE_PNG_COMPRESSION, 9] if path.suffix.lower() == ".png" else []):
                raise OSError(f"could not write {out_image_dir / name}")
            write_yolo(out_label_dir / f"{Path(name).stem}.txt", _normalise(out_rows, out.shape))
            records.append({"source": path.name, "image": name, "copy": copy, "recipe": kind, "params": drawn, "boxes": int(len(out_rows))})
    return records


def sibling_labels(directory) -> Path:
    """YOLO label directory of an image directory: the last ``images`` component becomes ``labels``."""
    parts = list(Path(directory).parts)
    if "images" in parts:
        parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
        return Path(*parts)
    return Path(directory) / "labels"


def augment_dataset(data_yaml, out_dir, params: Optional[AugmentParams] = None) -> Path:
    """Augment the ``train`` split named by a YOLO ``data.yaml``; ``val`` and ``test`` are kept as they are.

    The augmented images go to ``out_dir/images/train`` with their labels; the new ``data.yaml``
    below ``out_dir`` points at it and at the untouched splits with paths relative to itself.
    Returns the path of the new ``data.yaml``.
    """
    params = params or AugmentParams()
    data_yaml, out_dir = Path(data_yaml), Path(out_dir)
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    if not data.get("train"):
        raise ValueError(f"{data_yaml} has no 'train' entry")
    base = data_yaml.resolve().parent
    root = (base / str(data["path"])).resolve() if data.get("path") else base
    updated = {key: value for key, value in data.items() if key != "path"}

    def resolve(entry) -> Path:
        path = Path(str(entry))
        return path.resolve() if path.is_absolute() else (root / path).resolve()

    train = resolve(data["train"])
    augment_split(train, sibling_labels(train), out_dir / "images" / "train", out_dir / "labels" / "train", params)
    updated["train"] = os.path.relpath(out_dir / "images" / "train", out_dir.resolve()).replace(os.sep, "/")
    for key in ("val", "test", "minival"):
        if data.get(key):
            updated[key] = os.path.relpath(resolve(data[key]), out_dir.resolve()).replace(os.sep, "/")
    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(
        "# Written by lytrack.data.augment: train is the augmented split, val and test are unchanged.\n"
        "# Paths are relative to this file.\n"
        + yaml.safe_dump(updated, sort_keys=False),
        encoding="utf-8",
    )
    return yaml_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="YOLO data.yaml; its train split is augmented")
    source.add_argument("--images", help="directory of the images to augment")
    parser.add_argument("--labels", help="label directory (with --images); default: the labels twin of --images")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--out-labels", help="label output directory (with --images); default: the labels twin of --out")
    parser.add_argument("--copies", type=int, default=6, help="files per input image (default 6)")
    defaults = AugmentParams()
    for field in fields(defaults):
        if field.name in ("copies", "seed"):
            continue
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=float, default=getattr(defaults, field.name), dest=field.name,
                            help=f"strength in the units of AugmentParams.{field.name} (default {getattr(defaults, field.name)}; 0 switches it off)")
    parser.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args(argv)
    params = AugmentParams(**{field.name: getattr(args, field.name) for field in fields(defaults)})
    if args.copies < 1:
        parser.error("--copies must be at least 1")
    params.copies = args.copies

    if args.data:
        yaml_path = augment_dataset(args.data, args.out, params)
        print(f"data.yaml: {yaml_path}")
        written = len(list((Path(args.out) / "images" / "train").glob("*")))
    else:
        images = Path(args.images)
        labels = Path(args.labels) if args.labels else sibling_labels(images)
        out_labels = Path(args.out_labels) if args.out_labels else sibling_labels(args.out)
        records = augment_split(images, labels, args.out, out_labels, params)
        written = len(records)
        print(f"labels: {out_labels}")
    print(f"{written} files written to {args.out} ({params.copies} per input image)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

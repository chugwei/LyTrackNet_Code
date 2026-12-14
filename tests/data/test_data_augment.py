"""Offline augmentation, one image into six (Sec. IV-A1)."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from lytrack.data import augment

RNG = np.random.default_rng(0)


def gradient(height=40, width=60):
    """A linear image: interpolation cannot change it, so rotated copies are exact."""
    image = np.zeros((height, width, 3), np.uint8)
    image[..., 0] = np.arange(width, dtype=np.uint8)[None, :]
    image[..., 1] = (2 * np.arange(height, dtype=np.uint8))[:, None]
    image[..., 2] = 60
    return image


def test_vertical_flip_turns_boxes_and_image():
    image = gradient(30, 20)
    rows = np.array([[0, 3, 4, 5, 6], [0, 0, 0, 2, 2]])          # class x y w h, pixels
    flipped, boxes = augment.flip_vertical(image, rows)
    assert np.array_equal(flipped, np.flipud(image))
    assert boxes.tolist() == [[0, 3, 20, 5, 6], [0, 0, 28, 2, 2]]   # y -> 30 - (y + h)
    # the label still covers the same pixels: compare the pixel block under the box before and after
    assert np.array_equal(flipped[20:26, 3:8], image[4:10, 3:8][::-1])        # the same pixels, turned upside down


def test_quarter_turn_matches_a_hand_rotation():
    image = gradient(40, 40)
    rows = np.array([[0, 4, 6, 8, 5]])
    turned, boxes = augment.rotate(image, rows, 90)
    # OpenCV turns counter-clockwise about the centre: x' = y, y' = 40 - x
    assert np.allclose(boxes, [[0, 6, 28, 5, 8]])
    assert np.allclose(turned[1:].astype(int), np.rot90(image)[1:].astype(int), atol=3)    # OpenCV lands one row off


def test_rotated_box_is_the_hull_of_its_corners():
    image = gradient(64, 64)
    rows = np.array([[0, 12, 22, 40, 20]])                       # centred box, 40 x 20
    angle = 30.0
    _, boxes = augment.rotate(image, rows, angle)
    rad = np.deg2rad(angle)
    assert boxes[0, 1] + boxes[0, 3] / 2 == pytest.approx(32, abs=1e-6)        # the centre stays put
    assert boxes[0, 2] + boxes[0, 4] / 2 == pytest.approx(32, abs=1e-6)
    assert boxes[0, 3] == pytest.approx(40 * np.cos(rad) + 20 * np.sin(rad))
    assert boxes[0, 4] == pytest.approx(40 * np.sin(rad) + 20 * np.cos(rad))


def test_rotation_clips_to_the_image_and_drops_remains():
    image = gradient(32, 32)
    rows = np.array([[0, 0, 0, 6, 6], [0, 13, 13, 6, 6], [0, 30, 14, 2, 2]])
    turned, boxes = augment.rotate(image, rows, 45)
    assert turned.shape == image.shape
    assert (boxes[:, 1:] >= 0).all()
    assert (boxes[:, 1] + boxes[:, 3] <= 32).all() and (boxes[:, 2] + boxes[:, 4] <= 32).all()
    assert len(boxes) == 2                                   # the sliver at the right edge is squeezed out
    centred = boxes[0]
    assert centred[1] + centred[3] / 2 == pytest.approx(16) and centred[2] + centred[4] / 2 == pytest.approx(16)
    assert centred[3] == pytest.approx(6 * np.sqrt(2)) and centred[4] == pytest.approx(6 * np.sqrt(2))   # its hull grows
    assert np.allclose(boxes[1, 1:], [24.485, 3.272, 2.828, 2.828], atol=0.01)      # hand-rotated off-centre box


def test_colour_noise_and_degradations():
    red = np.zeros((40, 40, 3), np.uint8)
    red[..., 2] = 255
    assert np.array_equal(augment.jitter_colour(red, 1.0, 0.0), red)
    assert np.array_equal(augment.jitter_colour(red, 1.0, 360.0), red)                   # the hue wraps
    yellow, magenta = augment.jitter_colour(red, 1.0, 60.0), augment.jitter_colour(red, 1.0, -60.0)
    assert np.allclose(yellow[20, 20], [0, 255, 255], atol=1) and np.allclose(magenta[20, 20], [255, 0, 255], atol=1)

    dull = np.full((16, 16, 3), 100, np.uint8)
    dull[..., 1] = 160
    boosted = augment.jitter_colour(dull, 2.0, 0.0)
    before, after = (int(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[0, 0, 1]) for img in (dull, boosted))
    assert after == pytest.approx(2 * before, abs=2) and after > before      # the saturation gain is applied

    gray = np.full((64, 64, 3), 128, np.uint8)
    assert np.array_equal(augment.gaussian_noise(gray, 0, RNG), gray)
    noisy = augment.gaussian_noise(gray, 10, RNG)
    assert abs(float(noisy.astype(float).std()) - 10) < 1 and abs(float(noisy.mean()) - 128) < 1

    black = np.zeros((40, 60, 3), np.uint8)
    assert np.array_equal(augment.fog(black, 0), black)
    thin, thick = augment.fog(black, 0.2), augment.fog(black, 0.8)
    assert 0 < float(thin.mean()) < float(thick.mean()) < 255                       # denser fog is brighter
    assert float(thick[-1].mean()) > float(thick[0].mean())                          # and thicker near the ground
    assert np.array_equal(augment.rain(black, 0, RNG), black)
    drizzle, downpour = augment.rain(black, 0.2, RNG), augment.rain(black, 1.0, RNG)
    assert 0 < np.count_nonzero(drizzle) < np.count_nonzero(downpour)

    sheet = np.full((320, 320, 3), 100, np.uint8)
    assert np.array_equal(augment.speckle_occlusion(sheet, 0, RNG), sheet)
    changed = np.mean(np.any(augment.speckle_occlusion(sheet, 0.25, RNG) != sheet, axis=2))
    assert 0.1 < changed < 0.6                                                 # about a quarter of the area


def test_label_coordinates_round_trip():
    """YOLO centres become pixel corners and back, also for boxes off the centre."""
    rows = np.array([[0, 0.75, 0.2, 0.1, 0.4], [0, 0.125, 0.9, 0.25, 0.1]])
    shape = (100, 200, 3)
    pixels = augment._pixels(rows, shape)
    assert np.allclose(pixels, [[0, 140, 0, 20, 40], [0, 0, 85, 50, 10]])      # x = (cx - w/2) W, y = (cy - h/2) H
    assert np.allclose(augment._normalise(pixels, shape), rows)


def tiny_split(tmp_path):
    images, labels = tmp_path / "images", tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    source = np.full((32, 32, 3), 90, np.uint8)
    source[8:16, 5:13] = (20, 30, 220)
    cv2.imwrite(str(images / "a.png"), source)
    (labels / "a.txt").write_text("0 0.28125 0.375 0.25 0.25\n", encoding="utf-8")
    cv2.imwrite(str(images / "b.png"), np.full((32, 32, 3), 60, np.uint8))        # background image, no label file
    return images, labels, source


def test_augment_split_multiplies_by_six(tmp_path):
    images, labels, source = tiny_split(tmp_path)
    out, out_labels = tmp_path / "out", tmp_path / "out_labels"
    records = augment.augment_split(images, labels, out, out_labels)
    assert sorted(path.name for path in out.iterdir()) == ["a.png", "a_aug01.png", "a_aug02.png", "a_aug03.png", "a_aug04.png", "a_aug05.png",
                                                            "b.png", "b_aug01.png", "b_aug02.png", "b_aug03.png", "b_aug04.png", "b_aug05.png"]
    assert len(list(out_labels.glob("*.txt"))) == 12 and len(records) == 12
    assert [record["recipe"] for record in records[:6]] == ["original", "rotate", "flip", "colour", "noise", "degradation"]
    assert np.array_equal(cv2.imread(str(out / "a.png")), source)
    assert cv2.imread(str(out / "a_aug02.png")).shape == (32, 32, 3)
    assert np.array_equal(cv2.imread(str(out / "a_aug02.png")), np.flipud(source))             # copy 2 is the vertical flip
    flipped = augment.read_yolo(out_labels / "a_aug02.txt")
    assert flipped[0, 2] == pytest.approx(1 - 0.375) and flipped[0, 1] == pytest.approx(0.28125)
    assert np.array_equal(flipped[0, 3:], [0.25, 0.25])
    rotated = augment.read_yolo(out_labels / "a_aug01.txt")
    original = augment.read_yolo(labels / "a.txt")
    angle = records[1]["params"]["angle"]
    assert abs(angle) <= 15 and angle != 0
    assert rotated[0, 3] == pytest.approx(0.25 * (np.cos(np.deg2rad(angle)) + np.sin(np.deg2rad(angle))), abs=0.01)
    expected_image, expected_rows = augment.rotate(source, augment._pixels(original, source.shape), angle)
    assert np.array_equal(cv2.imread(str(out / "a_aug01.png")), expected_image)
    assert np.allclose(rotated[0, 1:], augment._normalise(expected_rows, source.shape)[0, 1:])
    for record in records[6:]:                                   # the image without labels stays a background image
        assert record["boxes"] == 0
    for name in ("a_aug03", "a_aug04", "a_aug05"):
        assert np.allclose(augment.read_yolo(out_labels / f"{name}.txt"), original)       # photometric copies keep the labels
    for path in out_labels.glob("*.txt"):
        rows = augment.read_yolo(path)
        if len(rows):
            assert ((rows[:, 1:] >= 0) & (rows[:, 1:] <= 1)).all()


def test_augmented_pixels_really_change(tmp_path):
    images, labels, source = tiny_split(tmp_path)
    out, out_labels = tmp_path / "out", tmp_path / "out_labels"
    records = augment.augment_split(images, labels, out, out_labels, augment.AugmentParams(copies=4, rotate_deg=10, saturation=1.8, hue_deg=30, noise_std=12))
    base = cv2.imread(str(out / "a.png")).astype(float)
    for record in records[1:4]:
        assert not np.array_equal(cv2.imread(str(out / record["image"])), base)
    colour = cv2.cvtColor(cv2.imread(str(out / "a_aug03.png")), cv2.COLOR_BGR2HSV)
    before = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)
    shift = records[3]["params"]["hue"] / 2                                  # OpenCV counts 180 hue steps
    gap = (int(colour[12, 9, 0]) - int(before[12, 9, 0]) - shift) % 180
    assert abs(records[3]["params"]["hue"]) <= 30 and min(gap, 180 - gap) <= 2   # the fruit hue moved by the drawn shift
    assert records[3]["params"]["saturation"] >= 1


def test_more_copies_chain_and_strength_zero_is_identity(tmp_path):
    images, labels, source = tiny_split(tmp_path)
    out, out_labels = tmp_path / "out", tmp_path / "out_labels"
    records = augment.augment_split(images, labels, out, out_labels, augment.AugmentParams(copies=8))
    assert len(records) == 16
    assert [record["recipe"] for record in records[:8]] == ["original", "rotate", "flip", "colour", "noise", "degradation", "rotate", "degradation"]
    empty = augment.AugmentParams(copies=2, rotate_deg=0)
    augment.augment_split(images, labels, tmp_path / "off", tmp_path / "off_labels", empty)
    assert np.array_equal(cv2.imread(str(tmp_path / "off" / "a_aug01.png")), source)     # --rotate 0 leaves the pixels alone
    with pytest.raises(ValueError):
        augment.augment_split(images, labels, tmp_path / "bad", tmp_path / "bad_labels", augment.AugmentParams(copies=0))


def test_augment_dataset_points_at_the_new_train_split(tmp_path):
    data = tmp_path / "data"
    (data / "images" / "train").mkdir(parents=True)
    (data / "images" / "val").mkdir(parents=True)
    (data / "labels" / "train").mkdir(parents=True)
    (data / "labels" / "val").mkdir(parents=True)
    cv2.imwrite(str(data / "images" / "train" / "a.png"), np.full((16, 16, 3), 70, np.uint8))
    (data / "labels" / "train" / "a.txt").write_text("", encoding="utf-8")
    cv2.imwrite(str(data / "images" / "val" / "v.png"), np.full((16, 16, 3), 70, np.uint8))
    (data / "labels" / "val" / "v.txt").write_text("", encoding="utf-8")
    (data / "data.yaml").write_text("train: images/train\nval: images/val\nnc: 1\nnames:\n  0: litchi\n", encoding="utf-8")
    out = tmp_path / "augmented"
    yaml_path = augment.augment_dataset(data / "data.yaml", out)
    assert yaml_path == out / "data.yaml"
    written = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert written["nc"] == 1 and written["names"] == {0: "litchi"}
    assert (out / written["train"]).resolve() == (out / "images" / "train").resolve()
    assert len(list((out / "images" / "train").glob("*.png"))) == 6 and len(list((out / "labels" / "train").glob("*.txt"))) == 6
    assert (out / written["val"]).resolve() == (data / "images" / "val").resolve()       # validation untouched
    assert len(list((data / "images" / "val").glob("*.png"))) == 1

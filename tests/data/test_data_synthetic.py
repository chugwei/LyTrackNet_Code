"""Synthetic example: determinism, valid boxes and counts, and the SSIM curve that Eq. (14) needs."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
from skimage.metrics import structural_similarity

from lytrack import formats
from lytrack.data import synthetic

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "synthetic"
SIZE_LIMIT = 5_000_000                       # bytes (contract 8.5)
QUICK = synthetic.VideoConfig(loop_frames=40, tail_frames=8, min_fruits=8, max_fruits=12)   # small videos for the determinism checks


def fingerprints(directory):
    """ ``{relative name: sha256}`` of every file below ``directory``."""
    return {
        path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(Path(directory).rglob("*")) if path.is_file()
    }


@pytest.fixture(scope="session")
def example(tmp_path_factory):
    """The shipped example, or a fresh default generation when it has not been produced."""
    if (EXAMPLE / "paired" / "reference.csv").exists():
        return EXAMPLE
    target = tmp_path_factory.mktemp("synthetic")
    synthetic.make_synthetic(target)
    return target


def ssim(first, frame, gaussian=False):
    """SSIM between the 256 x 256 gray template and another frame (Sec. III-C4)."""
    reference = cv2.resize(cv2.cvtColor(first, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_LINEAR)
    current = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (256, 256), interpolation=cv2.INTER_LINEAR)
    return structural_similarity(reference, current, gaussian_weights=gaussian, sigma=1.5, use_sample_covariance=False, data_range=255)


def eq14(scores):
    """Eq. (14) applied to sampled scores ``{frame: S}``; returns ``(armed at, stop frame)``."""
    history, armed, stop = [], None, None
    for frame in sorted(scores):
        history = (history + [scores[frame]])[-5:]
        if frame >= 150 and armed is None and scores[frame] < 0.35:
            armed = frame
        if armed is not None and max(history) > 0.6 and scores[frame] > scores[frame - 10]:
            stop = frame
            break
    return armed, stop


def frames_of(example, name):
    files = sorted((example / "video" / name / "frames").glob("*.png"))
    return [cv2.imread(str(file), cv2.IMREAD_COLOR) for file in files]


# ----------------------------------------------------------------------------------------------------------------
# Generator
# ----------------------------------------------------------------------------------------------------------------
def test_same_seed_gives_the_same_files(tmp_path):
    stills = synthetic.StillConfig(trees=4, images_per_tree=2)
    first, second, other = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    info = synthetic.make_synthetic(first, seed=3, video=QUICK, stills=stills)
    synthetic.make_synthetic(second, seed=3, video=QUICK, stills=stills)
    synthetic.make_synthetic(other, seed=4, video=QUICK, stills=stills)
    assert fingerprints(first) == fingerprints(second)
    assert fingerprints(first) != fingerprints(other)
    assert [info["video"][name]["n_frames"] for name in synthetic.SEQUENCES] == [48, 80, 40]
    assert all(8 <= info["video"][name]["count"] <= 12 for name in synthetic.SEQUENCES)   # fruits fit in the small scene


def test_generator_refuses_foreign_directories(tmp_path):
    (tmp_path / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        synthetic.make_synthetic(tmp_path, video=QUICK, stills=synthetic.StillConfig(trees=3, images_per_tree=1))
    assert [path.name for path in tmp_path.iterdir()] == ["notes.txt"]


def test_shipped_example_is_reproducible(tmp_path):
    if not (EXAMPLE / "paired" / "reference.csv").exists():
        pytest.skip("examples/synthetic has not been generated")
    synthetic.make_synthetic(tmp_path / "again")
    assert fingerprints(tmp_path / "again") == fingerprints(EXAMPLE)


# ----------------------------------------------------------------------------------------------------------------
# Files, boxes and counts
# ----------------------------------------------------------------------------------------------------------------
def test_example_layout_and_size(example):
    total = sum(path.stat().st_size for path in example.rglob("*") if path.is_file())
    assert total <= SIZE_LIMIT
    assert "0: litchi" in (example / "detect" / "data.yaml").read_text(encoding="utf-8")
    for name in synthetic.SEQUENCES:
        for file in ("dets.txt", "dets.json", "gt.txt", "reference.json"):
            assert (example / "video" / name / file).is_file(), file
    trees = [formats.read_counts(example / "paired" / file) for file in ("reference.csv", "lytracknet.csv", "deepocsort.csv")]
    assert len(trees[0]) >= 10 and trees[0].keys() == trees[1].keys() == trees[2].keys()
    assert all(count > 0 for table in trees for count in table.values())


def test_detection_images_and_labels(example):
    rows = (example / "detect" / "split.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "image,tree,split"
    tree_of = {}
    labelled = 0
    for row in rows[1:]:
        image_name, tree, split = row.split(",")
        image = cv2.imread(str(example / "detect" / "images" / split / image_name), cv2.IMREAD_COLOR)
        assert image is not None and image.shape == (320, 320, 3)
        tree_of[tree] = split                   # every image of a tree sits in one split
        labels = [line.split() for line in (example / "detect" / "labels" / split / (image_name[:-4] + ".txt")).read_text(encoding="utf-8").splitlines()]
        labelled += len(labels)
        for class_id, cx, cy, w, h in labels:
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            assert int(class_id) == 0
            assert 0 <= cx - w / 2 and cx + w / 2 <= 1 and 0 <= cy - h / 2 and cy + h / 2 <= 1 and w > 0 and h > 0
            blue, green, red = (int(value) for value in image[int(cy * 320), int(cx * 320)])
            assert red > green + 60 and red > blue + 60, (image_name, cx, cy)   # the box centre is fruit red
    assert len(tree_of) == 10 and labelled > 100
    assert Counter(tree_of.values()) == {"train": 6, "val": 2, "test": 2}
    images = {split: len(list((example / "detect" / "images" / split).glob("*.png"))) for split in ("train", "val", "test")}
    assert images == {"train": 18, "val": 6, "test": 6} and sum(images.values()) == len(rows) - 1


def test_video_boxes_and_counts(example):
    expected = {"one_loop": 240, "two_loops": 400, "no_return": 200}
    for name in synthetic.SEQUENCES:
        directory = example / "video" / name
        files = sorted((directory / "frames").glob("*.png"))
        frames = [cv2.imread(str(file), cv2.IMREAD_COLOR) for file in files]
        detections, meta = formats.read_detections(directory / "dets.txt")
        reference = json.loads((directory / "reference.json").read_text(encoding="utf-8"))
        tracks = formats.read_tracks(directory / "gt.txt")
        assert len(files) == expected[name]
        assert files[0].name == "frame_00000.png" and files[-1].name == f"frame_{len(files) - 1:05d}.png"
        assert (meta.width, meta.height, meta.n_frames) == (320, 180, len(files)) and meta.fps == 30.0
        assert all(frame.shape == (180, 320, 3) for frame in frames)
        assert 30 <= reference["count"] <= 60
        assert formats.unique_ids(tracks) == list(range(1, reference["count"] + 1))
        x, y, w, h = tracks[:, 2], tracks[:, 3], tracks[:, 4], tracks[:, 5]
        assert (x >= 0).all() and (y >= 0).all() and (x + w <= 320).all() and (y + h <= 180).all() and (w > 0).all() and (h > 0).all()
        assert tracks[:, 0].min() == 1 and tracks[:, 0].max() <= len(files)
        assert (tracks[:, 6] == 1).all() and (tracks[:, 7:] == -1).all()
        detected = sum(len(value) for value in detections.values())
        assert 0.6 * len(tracks) <= detected <= 1.3 * len(tracks)      # misses and false alarms
        for frame, boxes in detections.items():
            assert 0 <= frame < len(files) and boxes.shape[1] == 5
            assert (boxes[:, 0] >= 0).all() and (boxes[:, 0] + boxes[:, 2] <= 320).all()
            assert (boxes[:, 1] >= 0).all() and (boxes[:, 1] + boxes[:, 3] <= 180).all()
            assert ((boxes[:, 4] > 0) & (boxes[:, 4] <= 1)).all()
    assert expected["two_loops"] == pytest.approx(2 * 200, abs=20)      # two_loops: about two circuits


def test_fruit_is_the_same_object_one_circuit_later(example):
    """In two_loops every fruit is seen in both circuits at the same place, with the same ground-truth ID."""
    tracks = formats.read_tracks(example / "video" / "two_loops" / "gt.txt")
    for ident in formats.unique_ids(tracks):
        rows = tracks[tracks[:, 1] == ident]
        whole = rows[(rows[:, 4] == rows[:, 5])]                              # unclipped and not behind a leaf
        first = {int(frame) - 1: (x, y) for frame, x, y in whole[whole[:, 0] <= 200][:, [0, 2, 3]]}
        second = {int(frame) - 201: (x, y) for frame, x, y in whole[whole[:, 0] > 200][:, [0, 2, 3]]}
        assert first and second
        assert len({round(y) for _, y in first.values()} | {round(y) for _, y in second.values()}) == 1   # one image row
        common = sorted(set(first) & set(second))
        assert common and all(abs(first[t][0] - second[t][0]) <= 2 for t in common)       # same place, up to the shake


# ----------------------------------------------------------------------------------------------------------------
# SSIM against the first frame
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("gaussian", [False, True])
def test_loop_closure_rule_triggers_at_the_return(example, gaussian):
    for name in synthetic.SEQUENCES:
        frames = frames_of(example, name)
        scores = {t: (ssim(frames[0], frames[t], gaussian) if t else 1.0) for t in range(0, len(frames), 10)}
        armed, stop = eq14(scores)
        assert armed is not None and armed < 200            # the view had left the start
        assert max(scores[t] for t in range(20, 150, 10)) < 0.35
        if name == "no_return":
            assert stop is None and max(scores[t] for t in range(150, len(frames), 10)) < 0.6
        else:
            assert stop == 200                              # the first sampled frame at the start
            assert scores[190] < 0.6 <= scores[200] and scores[200] > scores[190]    # no premature stop


def test_first_and_last_frame_beat_the_middle(example):
    for name in ("one_loop", "two_loops"):
        frames = frames_of(example, name)
        middle = max(ssim(frames[0], frames[t]) for t in range(20, 150, 10))
        assert ssim(frames[0], frames[-1]) > middle + 0.15


def test_similarity_falls_when_the_view_leaves(example):
    frames = frames_of(example, "one_loop")
    scores = [ssim(frames[0], frames[t]) for t in (0, 10, 20, 30, 40)]
    assert scores[0] == 1.0 and scores[1] > scores[2] and scores[3] < 0.35 and scores[4] < 0.35

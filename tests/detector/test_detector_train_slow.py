"""A small training run of LyFocusDet on the CPU: train, validate and predict once each."""
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import cv2
from helpers import read_config
from lytrack.formats import read_detections

THIRD_PARTY = Path(__file__).resolve().parents[2] / "third_party"
needs_blocks = pytest.mark.skipif(
    not all((THIRD_PARTY / name).is_dir() for name in ("EMCAD", "EMO")),
    reason="third_party/EMCAD or EMO not fetched; run scripts/fetch_third_party.py",
)
SIZE, TRAIN, VAL, FRAMES = 96, 12, 4, 6


def _image(rng):
    """A green canopy with one to three red squares (the fruits): the image and their boxes in pixels."""
    image = rng.integers(40, 90, size=(SIZE, SIZE, 3), dtype=np.uint8)
    image[..., 1] = rng.integers(100, 170, size=(SIZE, SIZE), dtype=np.uint8)
    boxes = []
    for _ in range(int(rng.integers(1, 4))):
        side = int(rng.integers(10, 20))
        x, y = int(rng.integers(4, SIZE - side - 4)), int(rng.integers(4, SIZE - side - 4))
        image[y : y + side, x : x + side] = (200, 30, 40)
        boxes.append((x, y, side, side))
    return image, boxes


def _dataset(root: Path) -> Path:
    """A one-class YOLO data set, a directory of frames and a short video; all synthetic. Returns data.yaml."""
    rng = np.random.default_rng(0)
    for split, count in (("train", TRAIN), ("val", VAL)):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        for index in range(count):
            image, boxes = _image(rng)
            cv2.imwrite(str(root / "images" / split / f"{split}_{index:03d}.png"), image)
            lines = [
                f"0 {(x + w / 2) / SIZE:.4f} {(y + h / 2) / SIZE:.4f} {w / SIZE:.4f} {h / SIZE:.4f}" for x, y, w, h in boxes
            ]
            (root / "labels" / split / f"{split}_{index:03d}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    frames = root / "frames"
    frames.mkdir()
    video = cv2.VideoWriter(str(root / "clip.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (SIZE, SIZE))
    if not video.isOpened():
        pytest.skip("this OpenCV build cannot write mp4")
    for index in range(FRAMES):
        image, _ = _image(rng)
        cv2.imwrite(str(frames / f"frame_{index:03d}.png"), image)
        video.write(image)
    video.release()
    data = root / "data.yaml"
    data.write_text(
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\nnames:\n  0: litchi\n", encoding="utf-8"
    )
    return data


def _work(tmp_path) -> Path:
    """Below $LYTRACK_RUNS_DIR/detector when that variable is set, else in the test's temporary directory."""
    base = os.environ.get("LYTRACK_RUNS_DIR")
    work = Path(base) / "detector" / "mini_train" if base else tmp_path / "mini_train"
    shutil.rmtree(work, ignore_errors=True)  # what an earlier run of this test left there
    work.mkdir(parents=True)
    return work


@pytest.mark.slow
@needs_blocks
def test_cpu_mini_train_validate_predict(tmp_path):
    """Model 5 at 96 x 96, one epoch on the CPU: best.pt appears, validation gives fractions and a
    speed, and inference writes the detection file of lytrack/formats.py for frames and for a video.
    Set LYTRACK_TEST_PRETRAINED=<yolov8s.pt> to fine-tune from the COCO weights instead of scratch."""
    import lytrack.detector as detector

    work = _work(tmp_path)
    data = _dataset(work / "data")
    overrides = [
        "detector.train.epochs=1",
        "detector.train.patience=1",
        "detector.train.batch=4",
        "detector.imgsz=96",
        "detector.device=cpu",
        f"output.root={work / 'runs'}",
        "detector.pretrained=" + os.environ.get("LYTRACK_TEST_PRETRAINED", "null"),
    ]
    cfg = read_config(overrides)
    assert cfg.detector.p2 and cfg.detector.mscam and cfg.detector.c2f_irmb  # Model 5, LyFocusDet
    assert cfg.detector.train.epochs == 1 and cfg.detector.train.batch == 4

    best = detector.train(cfg, str(data))
    assert best.is_file() and best.name == "best.pt" and work in best.parents

    result = detector.validate(cfg, str(data), str(best))
    assert set(result) == {"precision", "recall", "map50", "map5095", "speed_fps", "conf", "tp", "fp", "fn",
                           "precision_best_f1", "recall_best_f1", "per_class"}
    assert all(0.0 <= result[key] <= 1.0 for key in ("precision", "recall", "map50", "map5095"))
    assert result["speed_fps"] > 0 and result["conf"] == 0.25
    # P and R come from the matches that the real validation made, at confidence 0.25 (one class)
    assert result["tp"] + result["fn"] > 0  # the validation set has fruits
    assert result["precision"] == pytest.approx(result["tp"] / (result["tp"] + result["fp"])) if result["tp"] + result["fp"] else result["precision"] == 0.0
    assert result["recall"] == pytest.approx(result["tp"] / (result["tp"] + result["fn"]))
    assert list(result["per_class"]) == [0] and result["per_class"][0][2:] == [result["tp"], result["fp"], result["fn"]]

    cfg = read_config(overrides + [f"detector.weights={best}"])  # inference takes cfg.detector.weights
    for source, name, fps in ((work / "data" / "frames", "frames", 30.0), (work / "data" / "clip.mp4", "clip", 10.0)):
        detections = detector.run_inference(cfg, str(source), str(work / "dets"), name)
        assert set(detections) <= set(range(FRAMES))  # 0-based frames; frames without boxes are left out
        stored, meta = read_detections(work / "dets" / f"{name}.txt")
        assert set(stored) == set(detections) and meta.n_frames == FRAMES
        assert (meta.width, meta.height) == (SIZE, SIZE) and meta.fps == pytest.approx(fps, abs=0.05)
        for boxes in stored.values():
            assert boxes.shape[1] == 5 and (boxes[:, 4] >= 0.25).all()  # confidence threshold of IV-A2
            assert (boxes[:, :2] >= 0).all() and (boxes[:, :2] + boxes[:, 2:4] <= SIZE + 1e-3).all()  # inside the frame
    written = json.loads((work / "dets" / "clip.json").read_text(encoding="utf-8"))
    assert written["n_frames"] == FRAMES and written["video"].endswith("clip.mp4")

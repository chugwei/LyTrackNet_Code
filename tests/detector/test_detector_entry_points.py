"""Entry points of the detector: what they hand to ultralytics and how they convert its output."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import ultralytics
from helpers import read_config
from lytrack.formats import read_detections


class _Boxes:
    def __init__(self, xyxy, conf):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32).reshape(-1, 4)
        self.conf = torch.tensor(conf, dtype=torch.float32)


class _Result:
    def __init__(self, xyxy, conf, shape):
        self.boxes = _Boxes(xyxy, conf)
        self.orig_shape = shape


def _image(matched, conf, targets):
    """Matches of one image as ultralytics keeps them: ``matched`` is the IoU-0.5 column per detection,
    all of class 0; ``targets`` is the number of fruits."""
    true_positives = np.zeros((len(conf), 10))
    true_positives[:, 0] = matched
    return true_positives, np.array(conf), np.zeros(len(conf)), np.zeros(targets)


# image 1: two fruits, detections 0.9 and 0.8 matched and 0.3 not; image 2: one fruit, only 0.2 matches
_FIRST = _image([1, 1, 0], [0.9, 0.8, 0.3], 2)
_SECOND = _image([1, 0], [0.2, 0.1], 1)
STATS = {name: [first, second] for name, first, second in zip(("tp", "conf", "pred_cls", "target_cls"), _FIRST, _SECOND)}


class _FakeYOLO:
    """Stands in for ``ultralytics.YOLO`` and records how the detector package calls it."""

    calls = []
    outputs = []

    def __init__(self, model):
        _FakeYOLO.calls.append(("init", str(model)))
        self.callbacks = []

    def add_callback(self, event, callback):
        assert event == "on_val_batch_end"
        self.callbacks.append(callback)

    def predict(self, source, **kwargs):
        items = [source] if isinstance(source, (str, Path)) else list(source)
        _FakeYOLO.calls.append(("predict", [Path(item).name for item in items], kwargs))
        return iter(_FakeYOLO.outputs)

    def val(self, **kwargs):
        _FakeYOLO.calls.append(("val", kwargs))
        for callback in self.callbacks:  # ultralytics calls them with its validator, whose metrics are these
            callback(type("Validator", (), {"metrics": self})())
        return self

    def train(self, **params):
        _FakeYOLO.calls.append(("train", params))
        return self

    # what ultralytics returns: the trainer (with its checkpoints) and the validation metrics
    trainer = type("Trainer", (), {"best": "weights/best.pt", "last": "weights/last.pt"})()
    box = type("Box", (), {"mp": 0.75, "mr": 0.5, "map50": 0.8, "map": 0.4})()
    speed = {"preprocess": 0.2, "inference": 40.0, "loss": 1.0, "postprocess": 0.8}
    stats = STATS


@pytest.fixture
def fake(monkeypatch):
    _FakeYOLO.calls = []
    _FakeYOLO.outputs = []
    monkeypatch.setattr(ultralytics, "YOLO", _FakeYOLO)
    return _FakeYOLO


def _frames(directory, names, size=(320, 180)):
    from PIL import Image

    directory.mkdir(parents=True)
    for name in names:
        Image.new("RGB", size, (30, 120, 40)).save(directory / name)


def test_run_inference_converts_boxes_and_writes_the_files(tmp_path, fake):
    """Boxes go from ultralytics' corner form to the top-left xywh of lytrack/formats.py, in
    original-frame pixels; frames are in name order; a frame without boxes is left out."""
    import lytrack.detector as detector

    frames = tmp_path / "frames"
    _frames(frames, ["frame_10.png", "frame_2.png", "frame_1.png"])
    (frames / "notes.txt").write_text("not a frame", encoding="utf-8")
    fake.outputs = [
        _Result([[10, 20, 110, 80]], [0.9], (180, 320)),
        _Result(np.zeros((0, 4)), [], (180, 320)),
        _Result([[0, 0, 320, 180], [100, 100, 140, 130]], [0.5, 0.3], (180, 320)),
    ]
    cfg = read_config(["detector.weights=trained.pt", "detector.conf=0.25"])
    dets = detector.run_inference(cfg, str(frames), str(tmp_path / "dets"), "tree_a")

    assert fake.calls[0] == ("init", "trained.pt")
    kind, names, kwargs = fake.calls[1]
    assert kind == "predict" and names == ["frame_1.png", "frame_10.png", "frame_2.png"]  # sorted by name, notes.txt dropped
    assert (kwargs["conf"], kwargs["iou"], kwargs["imgsz"], kwargs["stream"]) == (0.25, 0.5, 640, True)
    assert sorted(dets) == [0, 2]
    np.testing.assert_allclose(dets[0], [[10, 20, 100, 60, 0.9]])
    np.testing.assert_allclose(dets[2], [[0, 0, 320, 180, 0.5], [100, 100, 40, 30, 0.3]])

    stored, meta = read_detections(tmp_path / "dets" / "tree_a.txt")
    assert sorted(stored) == [0, 2]
    np.testing.assert_allclose(stored[2], dets[2], atol=1e-3)
    written = json.loads((tmp_path / "dets" / "tree_a.json").read_text(encoding="utf-8"))
    assert written == {"width": 320, "height": 180, "fps": 30.0, "n_frames": 3, "video": None}
    assert (meta.width, meta.height, meta.fps, meta.n_frames) == (320, 180, 30.0, 3)


def test_run_inference_on_a_video_keeps_its_rate_and_size(tmp_path, fake):
    import cv2

    import lytrack.detector as detector

    video = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 12.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write mp4")
    for _ in range(5):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()
    fake.outputs = [_Result([], [], (48, 64)) for _ in range(5)]
    cfg = read_config(["detector.pretrained=weights.pt"])
    assert detector.run_inference(cfg, str(video), str(tmp_path / "dets"), "clip") == {}
    written = json.loads((tmp_path / "dets" / "clip.json").read_text(encoding="utf-8"))
    assert (written["width"], written["height"], written["n_frames"]) == (64, 48, 5)
    assert written["fps"] == pytest.approx(12.0, abs=0.05) and written["video"] == str(video)
    assert (tmp_path / "dets" / "clip.txt").read_text(encoding="utf-8").startswith("#")


def test_run_inference_without_weights_is_an_error(tmp_path, fake):
    import lytrack.detector as detector

    with pytest.raises(ValueError, match="needs weights"):
        detector.run_inference(read_config(["detector.pretrained=null"]), str(tmp_path), str(tmp_path), "seq")
    with pytest.raises(ValueError, match="no image files"):
        detector.run_inference(read_config(["detector.weights=w.pt"]), str(tmp_path), str(tmp_path), "seq")


def test_validate_reports_fractions_and_fps(tmp_path, fake):
    import lytrack.detector as detector

    result = detector.validate(read_config(), "data.yaml", "best.pt")
    # P and R at confidence 0.25 (Sec. IV-A3): of the detections at or above 0.25 (0.9, 0.8, 0.3) two are
    # matched and one is not, and one of the three fruits is missed; 0.2 is below 0.25 although matched.
    assert result["precision"] == pytest.approx(2 / 3) and result["recall"] == pytest.approx(2 / 3)
    assert (result["tp"], result["fp"], result["fn"]) == (2, 1, 1)
    assert result["per_class"] == {0: [pytest.approx(2 / 3), pytest.approx(2 / 3), 2, 1, 1]}
    # mAP comes from ultralytics' curve, which starts at the lowest confidence kept (0.001), not at 0.25
    assert (result["map50"], result["map5095"], result["speed_fps"]) == (0.8, 0.4, pytest.approx(1000 / 41.0))
    assert result["conf"] == 0.25
    # ultralytics' own P and R are the values at the confidence of maximum F1, kept for comparison
    assert (result["precision_best_f1"], result["recall_best_f1"]) == (0.75, 0.5)
    (kind, kwargs), = [call for call in fake.calls if call[0] == "val"]
    assert (kwargs["data"], kwargs["conf"], kwargs["iou"], kwargs["imgsz"], kwargs["split"]) == ("data.yaml", 0.001, 0.5, 640, "val")
    assert Path(kwargs["project"]).name == "detector" and kwargs["plots"] is False
    assert all(0 <= value <= 1 for key, value in result.items() if key in ("precision", "recall", "map50", "map5095"))
    assert json.loads(json.dumps(result))["tp"] == 2  # validation.json can be written from it


def test_validate_can_run_on_the_test_split_at_another_confidence(fake):
    import lytrack.detector as detector

    result = detector.validate(read_config(["detector.conf=0.5", "detector.val_split=test"]), "data.yaml", "best.pt")
    assert (result["precision"], result["recall"], result["tp"], result["fp"], result["fn"]) == (1.0, pytest.approx(2 / 3), 2, 0, 1)
    (kind, kwargs), = [call for call in fake.calls if call[0] == "val"]
    assert kwargs["split"] == "test"


def test_train_passes_the_hyper_parameters_of_the_paper(tmp_path, fake, monkeypatch):
    import lytrack.detector as detector

    monkeypatch.setattr(detector, "build_model", lambda cfg: _FakeYOLO("m5.yaml"))
    weights = tmp_path / "yolov8s.pt"
    weights.write_bytes(b"")
    cfg = read_config([f"detector.pretrained={weights}", f"output.root={tmp_path / 'runs'}", "detector.train.workers=2"])
    assert detector.train(cfg, "data.yaml") == Path("weights/last.pt")  # best.pt does not exist here
    [(kind, params)] = [call for call in fake.calls if call[0] == "train"]
    assert kind == "train" and params["data"] == "data.yaml"
    assert (params["epochs"], params["patience"], params["batch"]) == (300, 50, 16)  # IV-A2
    assert (params["optimizer"], params["lr0"], params["lrf"]) == ("SGD", 0.001, 0.01)  # linear decay to 1e-5
    assert params["cos_lr"] is False and (params["momentum"], params["weight_decay"]) == (0.937, 0.0005)
    assert (params["imgsz"], params["seed"], params["workers"]) == (640, 0, 2)
    assert Path(params["project"]) == tmp_path / "runs" / "detector" and params["pretrained"] == str(weights.resolve())
    assert params["name"] == "yolov8s-p2-mscam-irmb-m5"  # the default switches give LyFocusDet


def test_train_without_pretrained_weights_and_a_missing_best(fake, monkeypatch):
    import lytrack.detector as detector

    monkeypatch.setattr(detector, "build_model", lambda cfg: _FakeYOLO("m5.yaml"))
    assert detector.train(read_config(["detector.pretrained=null", "detector.device=cpu"]), "data.yaml") == Path("weights/last.pt")
    [(kind, params)] = [call for call in fake.calls if call[0] == "train"]
    assert kind == "train" and params["pretrained"] is False and params["workers"] == 0  # no weights to start from; CPU

"""Round trips of the files exchanged between stages."""
import numpy as np

from lytrack import formats


def test_detections_round_trip(tmp_path):
    meta = formats.SequenceMeta(width=320, height=180, fps=30.0, n_frames=3)
    detections = {
        0: np.array([[1.0, 2.0, 3.0, 4.0, 0.9]]),
        2: np.array([[5.0, 5.0, 6.0, 6.0, 0.5], [7.0, 8.0, 9.0, 10.0, 0.4]]),
    }
    path = tmp_path / "dets" / "seq.txt"
    formats.write_detections(path, detections, meta)
    loaded, loaded_meta = formats.read_detections(path)
    assert (loaded_meta.width, loaded_meta.n_frames, loaded_meta.fps) == (320, 3, 30.0)
    assert sorted(loaded) == [0, 2]
    assert loaded[2].shape == (2, 5)
    assert np.allclose(loaded[0], detections[0], atol=1e-3)


def test_tracks_round_trip_and_ids(tmp_path):
    tracks = np.array([[1, 1, 1, 1, 2, 2, 0.9], [2, 1, 1, 1, 2, 2, 0.8], [2, 2, 3, 3, 2, 2, 0.7]])
    path = tmp_path / "tracks" / "seq.txt"
    formats.write_tracks(path, tracks)
    loaded = formats.read_tracks(path)
    assert loaded.shape == (3, formats.TRACK_COLUMNS)
    assert np.allclose(loaded[:, :7], tracks)
    assert formats.unique_ids(loaded) == [1, 2]
    assert formats.tracks_up_to(loaded, 1).shape[0] == 1
    assert formats.tracks_up_to(loaded, None).shape[0] == 3
    assert path.read_text(encoding="utf-8").splitlines()[0].startswith("1,1,")
    assert formats.read_tracks(tmp_path / "tracks" / "seq.txt").shape[0] == 3
    formats.write_tracks(tmp_path / "tracks" / "empty.txt", np.zeros((0, 7)))
    assert formats.read_tracks(tmp_path / "tracks" / "empty.txt").shape == (0, formats.TRACK_COLUMNS)


def test_counts_files(tmp_path):
    formats.write_counts(tmp_path / "ref.csv", {"a": 100, "b": 50})
    assert formats.read_counts(tmp_path / "ref.csv") == {"a": 100, "b": 50}
    formats.write_counts_table(tmp_path / "counts.csv", [{"sequence": "s", "count": 3, "n_frames": 10, "stop_frame": 7}])
    assert formats.read_counts_table(tmp_path / "counts.csv")[0]["count"] == "3"
    assert formats.fps([0.5, 0.5, 0.0]) == 2.0
    assert formats.fps([]) == 0.0

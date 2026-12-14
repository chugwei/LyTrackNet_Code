# Deep-OC-SORT

| | |
|---|---|
| Repository | https://github.com/GerardMaggiolino/Deep-OC-SORT |
| Commit | `6bb51d027b137233f5c520b6fcc4f2ae387a6ba9` |
| Licence | MIT (`LICENSE.md`, Copyright (c) 2023 Gerard Maggiolino) |
| Used by | `lytrack/tracker/` (the tracker of LyTrackNet subclasses `OCSort` and `KalmanBoxTracker`) |

The files below are copies of the committed versions at that commit; none of them was edited
(`git hash-object` of every file equals the blob id in the upstream tree).

| File | Role in LyTrackNet |
|---|---|
| `LICENSE.md` | Licence of the repository |
| `trackers/__init__.py` | Empty package marker |
| `trackers/ocsort_embedding/__init__.py` | Imports `args` and `ocsort` |
| `trackers/ocsort_embedding/ocsort.py` | `OCSort`, `KalmanBoxTracker`: the original DeepOCSort that `lytrack/tracker/tracker.py` extends |
| `trackers/ocsort_embedding/association.py` | First-round cascaded association, Hungarian solver, and the `iou` / `giou` / `diou` / `ciou` similarities reused as metrics |
| `trackers/ocsort_embedding/kalmanfilter.py` | `KalmanFilterNew`, the filter of `KalmanBoxTracker` |
| `trackers/ocsort_embedding/cmc.py` | `CMCComputer`; the sparse optical-flow method is the camera motion compensation |
| `trackers/ocsort_embedding/embedding.py` | `EmbeddingComputer`; only its crop convention is kept, the model comes from `lytrack/tracker/appearance.py` |
| `trackers/ocsort_embedding/args.py` | Upstream command-line arguments, kept for completeness of the package |
| `trackers/ocsort_tracker/__init__.py`, `args.py`, `association.py`, `kalmanfilter.py`, `ocsort.py` | The embedding-free OC-SORT variant of the same repository; not used by LyTrackNet |
| `trackers/tracking_utils/io.py`, `timer.py` | Result I/O and timer of the upstream pipeline; not used by LyTrackNet |
| `trackers/tracking_utils/evaluation.py` | Upstream evaluation helper; not used by LyTrackNet (it imports `motmetrics`, which is not a dependency) |

Not included: `cache/`, `dataset.py`, `main.py`, `utils.py`, `setup.py`, `results/`, `demos/`, the
`byte_tracker`, `deepsort_tracker`, `motdt_tracker` and `integrated_ocsort_embedding` packages, and
`external/` (`TrackEval`, `YOLOX`, `adaptors`, `fast_reid`, `deep-person-reid`).

## Other licence statements inside the included files

* `trackers/ocsort_embedding/kalmanfilter.py` and `trackers/ocsort_tracker/kalmanfilter.py` are
  derived from FilterPy and carry in their module docstring: "This is licensed under an MIT license.
  Copyright 2014-2018 Roger R Labbe Jr."
* `ocsort.py` states that it "is adopted from the SORT script by Alex Bewley".
* `association.py` notes that `iou_batch` is "From SORT".

## FastReID

The upstream appearance branch (``external/adaptors/fastreid_adaptor.py`` with the vendored
``external/fast_reid``) is not copied: FastReID is a pip dependency of LyTrackNet (Apache-2.0,
`fastreid==1.4.0`) and is loaded through its public API in `lytrack/tracker/appearance.py`. The two
imports that `embedding.py` performs at import time (`torchreid`, unused, and the vendored
adaptor) are resolved by placeholders in `lytrack/tracker/_upstream.py` when the real modules are
absent.

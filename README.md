# LyTrackNet

Source code of *LyTrackNet*: visible-fruit counting from a handheld smartphone video that walks around a litchi tree.

- `lytrack/detector/`: LyFocusDet, a YOLOv8s detector with a P2 small-object scale, MSCAM attention and C2f_iRMB blocks.
- `lytrack/tracker/`: DeepOCSort with Gaussian IoU association and speed-adaptive Kalman process noise.
- `lytrack/counting/`: SSIM loop-closure detection; the count stops when the camera returns to its starting viewpoint.
- `lytrack/evaluation/`: MAPE, MAE, ME, HOTA, MOTA, IDF1, IDSW, bootstrap intervals and the Wilcoxon test.

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
python scripts/fetch_third_party.py
```

The second command fetches [EMCAD](https://github.com/SLDGroup/EMCAD) and [EMO](https://github.com/zhangzjn/EMO), which provide the MSCAM and iRMB blocks, at pinned commits; their licences do not allow redistribution. To check the installation run `python scripts/run_smoke.py` on the example data in `examples/synthetic`.

The appearance features need FastReID and its sbs-R50 checkpoint (`tracker.reid.weights`); without them set `tracker.reid.enabled=false`.

## Usage

Images are in YOLO format with one class and a `data.yaml`. `python -m lytrack.data.split_by_tree` makes the tree-wise 6:2:2 split and `python -m lytrack.data.augment` expands the training set sixfold.

```bash
python run_pipeline.py train    --data dataset/data.yaml
python run_pipeline.py validate --data dataset/data.yaml --weights runs/train/detector/yolov8s-p2-mscam-irmb-m5/weights/best.pt
python run_pipeline.py all      --source video.mp4 --seq tree_01 --reference counts.csv --set detector.weights=runs/train/detector/yolov8s-p2-mscam-irmb-m5/weights/best.pt
```

`all` runs detect, track, count and evaluate. The stages can also run one by one (`detect`, `track`, `count`, `evaluate`); see `python run_pipeline.py --help`. `counts.csv` holds the manual counts as `tree,count`.

All settings are in `configs/lytracknet.yaml`; any key can be overridden with `--set key=value`. The ablation variants of the paper are ready-made under `configs/` and selected with `--config`.

## Third-party code

- ultralytics YOLOv8 (AGPL-3.0), FastReID (Apache-2.0) and scikit-image, installed with pip.
- [Deep-OC-SORT](https://github.com/GerardMaggiolino/Deep-OC-SORT) and [TrackEval](https://github.com/JonathonLuiten/TrackEval) (both MIT) in `third_party/`.
- EMCAD (UT Austin Research License) and EMO, fetched by `scripts/fetch_third_party.py`.

The repositories of the comparison methods are listed in `docs/COMPARISON_METHODS.md`.

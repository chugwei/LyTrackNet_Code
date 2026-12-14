# Third-party code

| Directory | Upstream | Commit | Licence | How it gets here |
|---|---|---|---|---|
| `Deep-OC-SORT/` | https://github.com/GerardMaggiolino/Deep-OC-SORT | `6bb51d027b13` | MIT | Copied unmodified into the package; see `Deep-OC-SORT/SOURCES.md` |
| `TrackEval/` | https://github.com/JonathonLuiten/TrackEval | `12c8791b303e` | MIT | Copied unmodified into the package; see `TrackEval/SOURCES.md` |
| `EMCAD/` | https://github.com/SLDGroup/EMCAD | `26c9c31f731f` | UT Austin Research License (no redistribution) | Fetched at that commit by `scripts/fetch_third_party.py`; never committed or packaged |
| `EMO/` | https://github.com/zhangzjn/EMO | `27d9b40fea9c` | no licence file | Fetched at that commit by `scripts/fetch_third_party.py`; never committed or packaged |

Running `scripts/fetch_third_party.py` means that you accept the licence terms of
EMCAD and EMO yourself. The UT Austin Research License permits academic, research
and personal use only; it does not permit redistribution or commercial use.

Other dependencies are installed with pip and are not copied here: Ultralytics
YOLOv8 (AGPL-3.0), FastReID (Apache-2.0), scikit-image, PyTorch. See `requirements.txt`.

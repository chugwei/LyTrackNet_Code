"""TrackEval, vendored unmodified.

- Upstream: https://github.com/JonathonLuiten/TrackEval
- Commit: `12c8791b303e0a0b50f753af204249e622d0281a`
- Licence: MIT, see `LICENSE` (Copyright (c) 2020 Jonathon Luiten)

## What was taken

The complete tree of that commit, exported with `git archive` (86 files). Every file is
byte-identical to the git blob of the commit; nothing was edited and nothing was removed.
The only file added is this `SOURCES.md`.

## How it is used

`lytrack/evaluation/tracking.py` puts this folder on `sys.path` and calls

- `trackeval.datasets.MotChallenge2DBox` to read the ground truth and the tracker results,
- `trackeval.metrics.HOTA`, `CLEAR` and `Identity` for HOTA, MOTA, IDSW and IDF1,
- `trackeval.Evaluator` to run them.

## File headers

`trackeval/baselines/non_overlap.py`, `stp.py`, `thresholder.py` and `vizualize.py` carry an
`Author: Jonathon Luiten` line; the files under `docs/` cite the authors of the public datasets
they describe. No file holds a licence statement other than the repository's MIT `LICENSE`.

## Known issue, handled outside the vendored copy

The commit still uses the numpy aliases `np.float` and `np.int` (in
`trackeval/datasets/mot_challenge_2d_box.py`), which NumPy 1.24 removed. The vendored files stay
as they are; `lytrack/evaluation/tracking.py` lends numpy those aliases for the duration of one
evaluation call and withdraws them afterwards.

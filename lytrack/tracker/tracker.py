"""Improved DeepOCSort (Sec. III-C1 to III-C3): the LyTrackNet tracker.

Upstream DeepOCSort (``trackers/ocsort_embedding/ocsort.py``, unmodified) is subclassed; none of
the vendored files is edited. The frame loop keeps the upstream order of operations::

    detections (original-frame pixels)
      -> appearance embeddings                  (pluggable, Sec. III-C1)
      -> camera motion compensation             (CMC, upstream sparse optical flow)
      -> predict every track                    (Kalman filter with the process noise of Eq. 12)
      -> first association                      (upstream ``associate``: IoU + direction + embeddings)
      -> second association                     (unmatched detections vs. last boxes, Gaussian IoU,
                                                  threshold ``tracker.second_stage_threshold``)
      -> update matched tracks (speed of Eq. 11), coast unmatched tracks, create new tracks
      -> report confirmed tracks

With ``metric="iou"``, the second-stage threshold equal to the first-stage threshold, the motion
model ``"deepocsort"`` and appearance off, ``LyOCSort.update`` reproduces the upstream
``OCSort.update`` frame by frame (``tests/tracker/test_equivalence.py``).

Coordinates and units
---------------------
Everything here runs in original-frame pixels. Only two quantities of the paper are defined
in pixels of the 640 x 640 detector input and are converted: the speed thresholds and the process
noise (see ``lytrack.tracker.motion``). The similarity metrics are scale-free ratios.
"""
from __future__ import annotations

import math
from copy import deepcopy

import numpy as np

from ._upstream import load_upstream
from .appearance import CROP_SIZE

_up = load_upstream()
KalmanBoxTracker = _up.ocsort.KalmanBoxTracker  # noqa: N816 - upstream name kept for subclassing
OCSort = _up.ocsort.OCSort
associate = _up.association.associate
linear_assignment = _up.association.linear_assignment

EPS = 1e-6


class ConstantVelocityModel:
    """Constant-velocity extrapolation without a Kalman filter (Table tab:identity, "Constant velocity").

    Drop-in replacement of the upstream filter inside a track: state ``[cx, cy, w, h, vcx, vcy,
    vw, vh]`` in pixels. ``predict`` moves the box by its velocity; ``update`` stores the new box and
    takes the velocity from the displacement since the previous observation.
    """

    def __init__(self, state):
        self.x = np.array(state, dtype=float).reshape(8, 1)
        self._previous = None
        self._steps = 0

    def predict(self, Q=None):  # noqa: N803 - signature of the upstream filter
        state = self.x[:4, 0]
        velocity = self.x[4:, 0]
        if state[2] + velocity[2] <= 0:
            velocity[2] = 0.0
        if state[3] + velocity[3] <= 0:
            velocity[3] = 0.0
        self.x[:4, 0] = state + velocity
        self._steps += 1

    def update(self, z, R=None):  # noqa: N803 - signature of the upstream filter
        if z is None:
            return
        z = np.asarray(z, dtype=float).reshape(4)
        if self._previous is not None and self._steps > 0:
            self.x[4:, 0] = (z - self._previous) / self._steps
        self.x[:4, 0] = z
        self._previous = z
        self._steps = 0

    def apply_affine_correction(self, m, t, new_kf):
        """CMC correction, the same operation the upstream filter applies to its state."""
        big_m = np.kron(np.eye(4, dtype=float), m)
        self.x = big_m @ self.x
        self.x[:2] += t


class KalmanFilterCompatible(_up.kalmanfilter.KalmanFilterNew):
    """Upstream ``KalmanFilterNew`` whose re-update after a miss (``unfreeze``) also runs on NumPy >= 2.

    The upstream ``unfreeze`` converts one-element arrays with ``float()``; NumPy 2 raises a
    ``TypeError`` there, so in the vendored code every track that is seen again after a missed
    frame would crash. The method below is the upstream one with only that scalar conversion made
    explicit: the arithmetic, including the ``[x, y, s, r]`` layout of the virtual observations
    that the upstream new filter replays as ``[x, y, w, h]``, is left as it is, so the output is
    the one the original tracker produces with NumPy 1.x.
    """

    def unfreeze(self):
        if self.attr_saved is None:
            return
        new_history = deepcopy(self.history_obs)
        self.__dict__ = self.attr_saved
        self.history_obs = self.history_obs[:-1]
        occur = [int(d is None) for d in new_history]
        indices = np.where(np.array(occur) == 0)[0]
        index1 = indices[-2]
        index2 = indices[-1]
        box1 = self.last_measurement
        x1, y1, s1, r1 = box1
        w1 = np.sqrt(s1 * r1)
        h1 = np.sqrt(s1 / r1)
        box2 = new_history[index2]
        x2, y2, s2, r2 = box2
        w2 = np.sqrt(s2 * r2)
        h2 = np.sqrt(s2 / r2)
        time_gap = index2 - index1
        dx = (x2 - x1) / time_gap
        dy = (y2 - y1) / time_gap
        dw = (w2 - w1) / time_gap
        dh = (h2 - h1) / time_gap
        for i in range(index2 - index1):
            x = x1 + (i + 1) * dx
            y = y1 + (i + 1) * dy
            w = w1 + (i + 1) * dw
            h = h1 + (i + 1) * dh
            s = w * h
            r = w / float(np.asarray(h).reshape(-1)[0])  # upstream: w / float(h)
            new_box = np.array([x, y, s, r]).reshape((4, 1))
            self.update(new_box)
            if not i == (index2 - index1 - 1):
                self.predict()


def as_compatible(filter_upstream) -> KalmanFilterCompatible:
    """Wrap a filter built by the upstream ``KalmanBoxTracker`` without touching its state."""
    compatible = KalmanFilterCompatible.__new__(KalmanFilterCompatible)
    compatible.__dict__ = filter_upstream.__dict__
    return compatible


class AdaptiveKalmanBoxTracker(KalmanBoxTracker):
    """Upstream track whose process noise follows the speed of Eq. (11)-(13).

    ``process_noise`` is one of :data:`lytrack.tracker.motion.MODES` plus ``"deepocsort"`` (the
    unmodified upstream filter). ``noise`` is the :class:`ProcessNoise` of the sequence and
    carries the pixel conversion.
    """

    def __init__(self, bbox, delta_t=3, emb=None, alpha=0, new_kf=True, *, process_noise="all", noise=None):
        super().__init__(bbox, delta_t=delta_t, orig=False, emb=emb, alpha=alpha, new_kf=new_kf)
        if not new_kf and process_noise != "deepocsort":
            raise ValueError("the adaptive process noise is defined for DeepOCSort's default (new) Kalman filter")
        self.process_noise = process_noise
        self.noise = noise
        self.speed = None  # s_t of Eq. (11), original-frame px per frame; None until two observations
        self._previous = None  # private copy of the last observation, moved once by CMC (see below)
        if new_kf:
            self.kf = as_compatible(self.kf)
        if process_noise == "cv":
            self.kf = ConstantVelocityModel(self.kf.x)

    def _measure_speed(self, bbox):
        """Eq. (11): residual centre displacement between the last two observations, per frame.

        Called before the observation is stored. The previous observation has already been moved
        into the current frame by CMC (``apply_affine_correction`` runs before ``update`` in
        ``LyOCSort.update``), so the displacement is the residual after CMC. When the track was not
        seen for several frames the displacement is divided by the gap.
        """
        if self._previous is not None:
            gap = max(self.time_since_update, 1)
            dx = (bbox[0] + bbox[2]) / 2.0 - (self._previous[0] + self._previous[2]) / 2.0
            dy = (bbox[1] + bbox[3]) / 2.0 - (self._previous[1] + self._previous[3]) / 2.0
            self.speed = math.hypot(dx, dy) / gap
        self._previous = np.array(bbox, dtype=float)

    def apply_affine_correction(self, affine):
        """CMC correction of the track.

        The upstream method is run unchanged (it moves the newest observation twice, because
        ``last_observation`` and ``observations[age]`` are the same array). The private copy used
        for the speed of Eq. (11) is moved exactly once.
        """
        super().apply_affine_correction(affine)
        if self._previous is not None:
            m = affine[:, :2]
            t = affine[:, 2].reshape(2, 1)
            ps = self._previous[:4].reshape(2, 2).T
            self._previous[:4] = (m @ ps + t).T.reshape(-1)

    def update(self, bbox):
        if bbox is not None and self.process_noise != "deepocsort":
            self._measure_speed(bbox)
        super().update(bbox)

    def predict(self):
        if self.process_noise == "deepocsort":
            return super().predict()  # size-proportional process noise of the original filter

        if self.process_noise != "cv":
            # Same guards as the upstream filter, then Q from Eq. (12) instead of Q_doc.
            if self.kf.x[2] + self.kf.x[6] <= 0:
                self.kf.x[6] = 0
            if self.kf.x[3] + self.kf.x[7] <= 0:
                self.kf.x[7] = 0
            if self.frozen:
                self.kf.x[6] = self.kf.x[7] = 0
            Q = self.noise.matrix(self.speed, self.process_noise)  # Eq. (12), Eq. (13)
            self.kf.predict(Q=Q)
        else:
            self.kf.predict()

        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self.x_to_bbox_func(self.kf.x))
        return self.history[-1]


class SparseCMCComputer(_up.cmc.CMCComputer):
    """Upstream CMC with the sparse optical-flow method.

    Identical to ``CMCComputer(method="sparse")`` except that it keeps its affine cache in memory
    only: the upstream constructor creates a ``cache/`` directory in the working directory and
    reads back a pickled cache left there by an earlier run.
    """

    def __init__(self, minimum_features=10):
        self.minimum_features = minimum_features
        self.prev_img = None
        self.prev_desc = None
        self.sparse_flow_param = dict(
            maxCorners=3000,
            qualityLevel=0.01,
            minDistance=1,
            blockSize=3,
            useHarrisDetector=False,
            k=0.04,
        )
        self.comp_function = self._affine_sparse_flow
        self.cache = {}

    def dump_cache(self):  # noqa: D102 - nothing is written to disk
        return None


class PluggableEmbeddingComputer(_up.embedding.EmbeddingComputer):
    """Upstream ``EmbeddingComputer`` with the appearance model behind :mod:`lytrack.tracker.appearance`.

    The upstream class hard-wires the repository's vendored FastReID wrapper on CUDA and a pickle
    cache in the working directory; the crops and their normalisation are the same.
    """

    def __init__(self, backend=None):
        self.backend = backend
        self.crop_size = CROP_SIZE

    def compute_embedding(self, img, bbox, tag, is_numpy=True):  # noqa: D102 - signature of the upstream class
        bbox = np.asarray(bbox, dtype=float).reshape(-1, 4)
        if self.backend is None or img is None or bbox.shape[0] == 0:
            # Same placeholder as the upstream tracker with the embedding switched off.
            return np.ones((bbox.shape[0], 1))
        return np.asarray(self.backend.extract(img, bbox), dtype=float)

    def initialize_model(self):
        raise RuntimeError("use lytrack.tracker.appearance.build_backend to configure the appearance model")

    def dump_cache(self):  # noqa: D102 - nothing is written to disk
        return None


class LyOCSort(OCSort):
    """DeepOCSort with the LyTrackNet extensions as switches (Fig. 6).

    ``LyOCSort(det_thresh, iou_threshold=0.3, asso_func="iou", embedding_off=True,
    second_stage_threshold=0.3, process_noise="deepocsort")`` is the original tracker. The
    paper's settings are ``second_stage_func=build_metric("gaussian", ...)``,
    ``second_stage_threshold=0.5`` and ``process_noise="all"``.

    Parameters mirror the upstream ``OCSort.__init__``; ``iou_threshold`` gates the first
    (cascaded) association. Additional keyword-only parameters:

    second_stage_func : ``metric(a, b) -> (m, n)`` of the second association (``tracker.metric``).
    second_stage_threshold : gate of the second association; defaults to ``iou_threshold``.
    process_noise : motion model, see :class:`AdaptiveKalmanBoxTracker`.
    noise : :class:`lytrack.tracker.motion.ProcessNoise` of the sequence.
    embedder : appearance backend, or ``None`` for appearance off.
    """

    def __init__(
        self,
        det_thresh,
        max_age=30,
        min_hits=3,
        iou_threshold=0.3,
        delta_t=3,
        asso_func="iou",
        inertia=0.2,
        w_association_emb=0.75,
        alpha_fixed_emb=0.95,
        aw_param=0.5,
        embedding_off=False,
        cmc_off=False,
        aw_off=False,
        new_kf_off=False,
        *,
        second_stage_func=None,
        second_stage_threshold=None,
        process_noise="all",
        noise=None,
        embedder=None,
        **kwargs,
    ):
        # The upstream constructor instantiates the CUDA-only embedder and a file-cache CMC, so the
        # same attributes are set here and the two components are replaced by the pluggable ones.
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.det_thresh = det_thresh
        self.delta_t = delta_t
        self.asso_func = _up.ocsort.ASSO_FUNCS[asso_func]
        self.inertia = inertia
        self.w_association_emb = w_association_emb
        self.alpha_fixed_emb = alpha_fixed_emb
        self.aw_param = aw_param
        KalmanBoxTracker.count = 0

        self.second_stage_func = self.asso_func if second_stage_func is None else second_stage_func
        self.second_stage_threshold = self.iou_threshold if second_stage_threshold is None else float(second_stage_threshold)
        self.process_noise = process_noise
        self.noise = noise
        if process_noise != "deepocsort" and noise is None and process_noise != "cv":
            raise ValueError(f"process_noise={process_noise!r} needs a ProcessNoise")
        if new_kf_off and process_noise not in ("deepocsort",):
            raise ValueError("process_noise modes other than 'deepocsort' use DeepOCSort's new Kalman filter")
        self.new_kf_off = new_kf_off
        self.cmc = SparseCMCComputer()
        self.embedder = PluggableEmbeddingComputer(embedder)
        self.embedding_off = embedding_off or embedder is None
        self.cmc_off = cmc_off
        self.aw_off = aw_off

    def update(self, detections, image, tag):
        """Advance one frame.

        Parameters
        ----------
        detections : ``(n, 5)`` array of ``x1, y1, x2, y2, score`` in original-frame pixels (``None``
            or empty for a frame without detections). Must be called once per frame.
        image : BGR frame in original resolution, or ``None`` when no frame is available (then CMC
            returns the identity and no appearance feature is computed for this frame).
        tag : unique name of the frame (``"<sequence>:<frame>"``), used by the CMC cache.

        Returns
        -------
        ``(k, 6)`` array of ``x1, y1, x2, y2, id, score`` (``id`` is 1-based, ``score`` is -1 for
        a box that comes from the filter rather than from a detection).
        """
        if detections is None:
            return np.empty((0, 6))
        output_results = np.asarray(detections, dtype=float).reshape(-1, 5)
        self.frame_count += 1
        scores = output_results[:, 4]
        dets = output_results.copy()  # x1y1x2y2 + score, already in original-frame pixels
        remain_inds = scores > self.det_thresh
        dets = dets[remain_inds]

        # Appearance features.
        if self.embedding_off or dets.shape[0] == 0:
            dets_embs = np.ones((dets.shape[0], 1))
        else:
            dets_embs = self.embedder.compute_embedding(image, dets[:, :4], tag)

        # Camera motion compensation.
        if not self.cmc_off:
            transform = np.eye(2, 3) if image is None else self.cmc.compute_affine(image, dets[:, :4], tag)
            for trk in self.trackers:
                trk.apply_affine_correction(transform)

        trust = (dets[:, 4] - self.det_thresh) / (1 - self.det_thresh)
        af = self.alpha_fixed_emb
        # From [self.alpha_fixed_emb, 1], goes to 1 as detector is less confident
        dets_alpha = af + (1 - af) * (1 - trust)

        # get predicted locations from existing trackers.
        trks = np.zeros((len(self.trackers), 5))
        trk_embs = []
        to_del = []
        ret = []
        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()[0]
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)
            else:
                trk_embs.append(self.trackers[t].get_emb())
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        trk_embs = np.array(trk_embs)
        for t in reversed(to_del):
            self.trackers.pop(t)

        velocities = np.array([trk.velocity if trk.velocity is not None else np.array((0, 0)) for trk in self.trackers])
        last_boxes = np.array([trk.last_observation for trk in self.trackers])
        k_observations = np.array([_up.ocsort.k_previous_obs(trk.observations, trk.age, self.delta_t) for trk in self.trackers])

        """
        First round of association: cascaded matching (unchanged).
        """
        if self.embedding_off or dets.shape[0] == 0 or trk_embs.shape[0] == 0:
            stage1_emb_cost = None
        else:
            stage1_emb_cost = dets_embs @ trk_embs.T
        matched, unmatched_dets, unmatched_trks = associate(
            dets,
            trks,
            self.iou_threshold,
            velocities,
            k_observations,
            self.inertia,
            stage1_emb_cost,
            self.w_association_emb,
            self.aw_off,
            self.aw_param,
        )
        for m in matched:
            self.trackers[m[1]].update(dets[m[0], :])
            self.trackers[m[1]].update_emb(dets_embs[m[0]], alpha=dets_alpha[m[0]])

        """
        Second round of association: unmatched detections against the last observed box of each
        unmatched track, with the chosen similarity (Gaussian IoU, Eq. 10) and its threshold.
        """
        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            left_dets = dets[unmatched_dets]
            left_dets_embs = dets_embs[unmatched_dets]
            left_trks = last_boxes[unmatched_trks]
            left_trks_embs = trk_embs[unmatched_trks]

            sim_left = np.array(self.second_stage_func(left_dets, left_trks))
            # A track created in the previous frame has no observation yet (placeholder box); it
            # can only be matched by the first round.
            observed = left_trks[:, 4] >= 0
            sim_left[:, ~observed] = 0.0
            emb_cost_left = left_dets_embs @ left_trks_embs.T
            if self.embedding_off:
                emb_cost_left = np.zeros_like(emb_cost_left)
            if sim_left.max() > self.second_stage_threshold:
                rematched_indices = linear_assignment(-(sim_left + emb_cost_left))
                to_remove_det_indices = []
                to_remove_trk_indices = []
                for m in rematched_indices:
                    det_ind, trk_ind = unmatched_dets[m[0]], unmatched_trks[m[1]]
                    if sim_left[m[0], m[1]] < self.second_stage_threshold:
                        continue
                    self.trackers[trk_ind].update(dets[det_ind, :])
                    self.trackers[trk_ind].update_emb(dets_embs[det_ind], alpha=dets_alpha[det_ind])
                    to_remove_det_indices.append(det_ind)
                    to_remove_trk_indices.append(trk_ind)
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det_indices))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        for m in unmatched_trks:
            self.trackers[m].update(None)

        # create and initialise new trackers for unmatched detections
        for i in unmatched_dets:
            trk = AdaptiveKalmanBoxTracker(
                dets[i, :], delta_t=self.delta_t, emb=dets_embs[i], alpha=dets_alpha[i], process_noise=self.process_noise, noise=self.noise
            )
            self.trackers.append(trk)
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            if trk.last_observation.sum() < 0:
                d = trk.get_state()[0]
                score = -1.0
            else:
                # as upstream: report the recent observation rather than the filter estimate
                d = trk.last_observation[:4]
                score = trk.last_observation[4]
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                # +1 as MOT benchmark requires positive ids
                ret.append([*d, trk.id + 1, score])
            i -= 1
            # remove dead tracklet
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)
        return np.asarray(ret, dtype=float).reshape(-1, 6)

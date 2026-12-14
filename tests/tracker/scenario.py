"""Synthetic sequence with a known motion for the tracker tests.

Frames are 640 x 360 BGR images of a textured wall seen by a camera that pans and stops. Fruits
are coloured squares on the wall; each has a world position, a size and its own motion. Every
fruit has one true identity. Detections are the true boxes plus a small, seeded jitter.

With a 640 x 360 frame the detector resize factor is ``min(640 / 640, 640 / 360) = 1``, so one
original pixel is one pixel of the 640 x 640 detector input and the speed thresholds of the
paper (1.5 and 6.0 px per frame) hold unchanged in the test frames.
"""
import cv2
import numpy as np

WIDTH, HEIGHT = 640, 360


def textured_wall(rng, width, height):
    """Smooth random texture that sparse optical flow can follow."""
    coarse = rng.integers(0, 256, size=(height // 8 + 2, width // 8 + 2, 3), dtype=np.uint8)
    return cv2.resize(coarse, (width, height), interpolation=cv2.INTER_CUBIC)


class Fruit:
    """A square fruit on the wall with its own motion ``velocity(t) -> (vx, vy)`` in wall pixels."""

    def __init__(self, identity, x, y, size, velocity, colour, missing=()):
        self.identity = identity
        self.origin = (x, y)
        self.size = size
        self.velocity = velocity
        self.colour = colour
        self.missing = set(missing)

    def centre(self, frame):
        x, y = float(self.origin[0]), float(self.origin[1])
        for t in range(frame):
            vx, vy = self.velocity(t)
            x += vx
            y += vy
        return x, y


def camera_pan(frame):
    """Camera position on the wall: 1.0 px per frame to the right for 40 frames, then still."""
    return (min(frame, 40), 0)


def default_fruits():
    """Acceleration, stagnation, a ten-frame gap and two crossing fruits."""
    return [
        Fruit(1, 90, 80, 14, lambda t: (0.0, 0.0) if t < 40 else (7.5, 0.0), (40, 60, 220)),       # sudden acceleration
        Fruit(2, 300, 250, 16, lambda t: (2.5, 0.0) if t < 40 else (0.0, 0.0), (60, 200, 80)),     # sudden stagnation
        Fruit(3, 520, 90, 18, lambda t: (0.0, 0.0), (220, 140, 40), missing=range(50, 60)),         # vanishes for ten frames
        Fruit(4, 120, 180, 14, lambda t: (3.0, 0.0), (200, 80, 200)),                               # crosses 5 from the left
        Fruit(5, 520, 180, 22, lambda t: (-3.0, 0.0), (80, 200, 220)),                              # crosses 4 from the right
    ]


def build(seed=0, n_frames=100, jitter=0.3, fruits=None, pan=camera_pan):
    """Return ``(frames, detections, truth)``.

    ``frames`` is a list of BGR images; ``detections`` maps a 0-based frame to an ``(n, 5)`` array
    of ``x, y, w, h, conf``; ``truth`` maps a frame to ``{identity: (x, y, w, h)}`` of the fruits
    visible in it.
    """
    rng = np.random.default_rng(seed)
    fruits = default_fruits() if fruits is None else fruits
    margin = 200
    wall = textured_wall(rng, WIDTH + 2 * margin, HEIGHT + 2 * margin)
    for fruit in fruits:
        cv2.circle(wall, (int(fruit.origin[0]) + margin, int(fruit.origin[1]) + margin), int(fruit.size * 1.5), fruit.colour, -1)

    frames, detections, truth = [], {}, {}
    for t in range(n_frames):
        pan_x, pan_y = pan(t)
        frame = wall[margin + pan_y : margin + pan_y + HEIGHT, margin + pan_x : margin + pan_x + WIDTH]
        frames.append(frame)
        rows, visible = [], {}
        for fruit in fruits:
            if t in fruit.missing:
                continue
            cx = fruit.origin[0] - pan_x + (fruit.centre(t)[0] - fruit.origin[0])
            cy = fruit.origin[1] - pan_y + (fruit.centre(t)[1] - fruit.origin[1])
            half = fruit.size / 2.0
            cv2.rectangle(frame, (int(cx - half), int(cy - half)), (int(cx + half), int(cy + half)), fruit.colour, -1)
            box = np.array([cx - half, cy - half, fruit.size, fruit.size]) + rng.normal(0.0, jitter, 4)
            rows.append([*box, 0.9])
            visible[fruit.identity] = (cx - half, cy - half, fruit.size, fruit.size)
        detections[t] = np.asarray(rows, dtype=float).reshape(-1, 5)
        truth[t] = visible
    return frames, detections, truth


def tracks_by_frame(tracks):
    """``{1-based frame: {id: (x, y, w, h, conf)}}`` from an ``(n, 10)`` track array."""
    result = {}
    for row in np.asarray(tracks, dtype=float).reshape(-1, 10):
        result.setdefault(int(row[0]), {})[int(row[1])] = tuple(row[2:7])
    return result


def id_switches(tracks, truth, min_iou=0.5):
    """Number of frames in which a reported box overlaps a fruit whose dominant identity differs
    from the one this tracker used most often for that fruit before."""
    by_frame = tracks_by_frame(tracks)
    dominant = {}
    switches = 0
    for t in sorted(truth):
        for identity, box in by_frame.get(t + 1, {}).items():
            x, y, w, h, _ = box
            best, best_iou = None, 0.0
            for true_id, (tx, ty, tw, th) in truth[t].items():
                inter = max(0.0, min(x + w, tx + tw) - max(x, tx)) * max(0.0, min(y + h, ty + th) - max(y, ty))
                value = inter / (w * h + tw * th - inter)
                if value > best_iou:
                    best, best_iou = true_id, value
            if best is None or best_iou < min_iou:
                continue
            if best in dominant and dominant[best] != identity:
                switches += 1
            else:
                dominant.setdefault(best, identity)
    return switches

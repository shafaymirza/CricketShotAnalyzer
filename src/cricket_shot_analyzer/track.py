"""Turn noisy per-frame ball detections into flight paths.

The whole video is available, so this works offline: detections are linked into short tracks under a constant
velocity guess, tracks that never really move (balls lying on the ground, logos, helmets) are dropped, and the
small gaps left by motion blur are filled in.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Detection:
    frame: int
    x: float
    y: float
    d: float            # apparent diameter in pixels
    conf: float


@dataclass
class Track:
    points: list = field(default_factory=list)
    speed: object = None

    @property
    def start(self):
        return self.points[0].frame

    @property
    def end(self):
        return self.points[-1].frame

    def arrays(self):
        p = self.points
        return (np.array([q.frame for q in p]), np.array([[q.x, q.y] for q in p], float),
                np.array([q.d for q in p], float))


class CameraMotion:
    """Cumulative frame-to-frame affine motion, so a path can be drawn on and measured against a moving view."""

    def __init__(self):
        self.prev, self.total = None, np.eye(3)
        self.to_first = []

    def add(self, frame, people=()):
        s = 480 / max(frame.shape[:2])
        g = cv2.cvtColor(cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        step = np.eye(3)
        if self.prev is not None:
            mask = np.full(g.shape, 255, np.uint8)
            for x1, y1, x2, y2 in people:
                cv2.rectangle(mask, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), 0, -1)
            p0 = cv2.goodFeaturesToTrack(self.prev, 300, 0.01, 7, mask=mask)
            if p0 is not None and len(p0) >= 12:
                p1, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None)
                ok = ok.ravel() == 1
                if ok.sum() >= 12:
                    m, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], ransacReprojThreshold=1.5)
                    if m is not None:
                        step[:2] = m
                        step[:2, 2] /= s
        self.prev = g
        self.total = step @ self.total
        self.to_first.append(np.linalg.inv(self.total))

    def steady(self, frame, x, y):
        """Frame coordinates -> coordinates in the first frame's view."""
        q = self.to_first[frame] @ np.array([x, y, 1.0])
        return float(q[0]), float(q[1])

    def current(self, frame, x, y):
        """First frame's view -> coordinates in the given frame."""
        q = np.linalg.inv(self.to_first[frame]) @ np.array([x, y, 1.0])
        return float(q[0]), float(q[1])


def link(detections, fps, size, steady=lambda f, x, y: (x, y), max_gap=0.17, max_speed=3.2):
    """Greedy linking. max_speed is in frame diagonals per second, max_gap in seconds."""
    diag = float(np.hypot(*size))
    gap = max(2, round(max_gap * fps))
    by_frame = {}
    for det in detections:
        by_frame.setdefault(det.frame, []).append(det)
    open_tracks, done = [], []
    for f in sorted(by_frame):
        free = list(by_frame[f])
        done += [t for t in open_tracks if f - t.end > gap]
        open_tracks = [t for t in open_tracks if f - t.end <= gap]
        pairs = []
        for ti, t in enumerate(open_tracks):
            last = t.points[-1]
            lx, ly = steady(last.frame, last.x, last.y)
            dt = f - last.frame
            if len(t.points) >= 2:
                back = t.points[-min(3, len(t.points))]
                bx, by = steady(back.frame, back.x, back.y)
                n = last.frame - back.frame
                px, py = lx + (lx - bx) / n * dt, ly + (ly - by) / n * dt
                step = np.hypot(lx - bx, ly - by) / n
                gate = (0.012 * diag + 0.9 * step) * dt
            else:
                px, py, gate = lx, ly, max_speed * diag / fps * dt
            gate = min(gate, max_speed * diag / fps * dt)
            for di, det in enumerate(free):
                x, y = steady(f, det.x, det.y)
                dist = np.hypot(x - px, y - py)
                ratio = max(det.d, last.d) / max(1.0, min(det.d, last.d))
                if dist <= gate and ratio < 2.2:
                    pairs.append((dist / gate + 0.3 * (ratio - 1) - 0.3 * det.conf, ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs):
            if ti not in used_t and di not in used_d:
                open_tracks[ti].points.append(free[di])
                used_t.add(ti)
                used_d.add(di)
        open_tracks += [Track([det]) for di, det in enumerate(free) if di not in used_d]
    return done + open_tracks


def moving_part(track, steady, diag, fps, min_speed=0.18):
    """Cut away the frames where the ball rests. min_speed is in frame diagonals per second."""
    p = track.points
    xy = np.array([steady(q.frame, q.x, q.y) for q in p])
    fast = np.zeros(len(p), bool)
    for i in range(1, len(p)):
        v = np.linalg.norm(xy[i] - xy[i - 1]) / (p[i].frame - p[i - 1].frame) * fps / diag
        if v >= min_speed:
            fast[i - 1:i + 1] = True
    runs, i = [], 0
    while i < len(p):
        if fast[i]:
            j = i
            while j + 1 < len(p) and fast[j + 1]:
                j += 1
            runs.append(Track(p[i:j + 1]))
            i = j
        i += 1
    return runs


def is_flight(track, steady, diag, min_points=3, min_travel=0.05):
    """A real flight covers ground and heads somewhere, unlike a flickering false detection."""
    if len(track.points) < min_points:
        return False
    xy = np.array([steady(q.frame, q.x, q.y) for q in track.points])
    travel = np.linalg.norm(np.ptp(xy, axis=0))
    steps = np.diff(xy, axis=0)
    path = np.linalg.norm(steps, axis=1).sum()
    return travel >= min_travel * diag and travel >= 0.45 * path


def fill(track):
    """Linear interpolation of the missing frames; filled points get confidence 0."""
    out = []
    for a, b in zip(track.points, track.points[1:]):
        out.append(a)
        for f in range(a.frame + 1, b.frame):
            w = (f - a.frame) / (b.frame - a.frame)
            out.append(Detection(f, a.x + (b.x - a.x) * w, a.y + (b.y - a.y) * w, a.d + (b.d - a.d) * w, 0.0))
    return Track(out + track.points[-1:])


def split_at_turns(track, steady, angle=55, min_side=2):
    """Cut a path where the ball sharply changes direction: off the bat, or off the pitch."""
    p = track.points
    xy = np.array([steady(q.frame, q.x, q.y) for q in p])
    best, where = angle, None
    for i in range(min_side - 1, len(p) - min_side + 1):
        a, b = xy[i] - xy[max(0, i - 3)], xy[min(len(p) - 1, i + 3)] - xy[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 4 or nb < 4:
            continue
        turn = np.degrees(np.arccos(np.clip(a @ b / na / nb, -1, 1)))
        if turn > best:
            best, where = turn, i
    if where is None:
        return [track]
    return (split_at_turns(Track(p[:where + 1]), steady, angle, min_side)
            + split_at_turns(Track(p[where:]), steady, angle, min_side))


def split_at_gaps(track, steady, angle=25, min_gap=3):
    """Cut where the ball was hidden for a moment and came back on another line, as it does behind the bat."""
    p = track.points
    xy = np.array([steady(q.frame, q.x, q.y) for q in p])
    out, first = [], 0
    for i in range(1, len(p) - 1):
        if p[i + 1].frame - p[i].frame < min_gap:
            continue
        a, b = xy[i] - xy[i - 1], xy[i + 1] - xy[i]
        turn = np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9), -1, 1)))
        if turn > angle:
            out.append(Track(p[first:i + 1]))
            first = i + 1
    return out + [Track(p[first:])]


def flights(detections, fps, size, steady=lambda f, x, y: (x, y)):
    diag = float(np.hypot(*size))
    out = []
    for t in link(detections, fps, size, steady):
        for m in moving_part(t, steady, diag, fps):
            for g in split_at_gaps(m, steady):
                out += [s for s in split_at_turns(g, steady) if is_flight(s, steady, diag)]
    return sorted(out, key=lambda t: t.start)

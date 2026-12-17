"""Video in, deliveries out: batter pose, ball flights, speed and shot name."""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .shots import ShotClassifier, find_swings, window
from .speed import estimate
from .striker import choose, follow, rejoin, swing_curve
from .track import CameraMotion, Detection, flights

MIN_DELIVERY_KMH = 18.0     # slower than this is a ball rolling or bouncing back off the net
REACH = 0.35                # how close to the batter a ball must get, in batter heights
MIN_SWING = 2.0             # torso lengths per second
RUSH = 8.0                  # batter heights per second: a ball this fast next to a swing is a delivery


@dataclass
class Event:
    """One shot: when it was played, what it was, and the ball before and after the bat."""
    frame: int
    start: int
    end: int
    shot: object = None
    incoming: object = None
    outgoing: object = None
    speed_in: object = None
    speed_out: object = None


@dataclass
class Analysis:
    path: str
    fps: float
    size: tuple
    frames: int
    people: list                # every person per frame: (boxes, keypoints)
    detections: list
    camera: object = None
    hint: tuple = None
    offset: float = 0.0         # second of the video at which the analysis began
    kp: np.ndarray = None       # the striker
    ok: np.ndarray = None
    boxes: np.ndarray = None
    tracks: list = field(default_factory=list)
    events: list = field(default_factory=list)


def gap_to_box(p, box):
    """How far a point lies outside the batter's box, in batter heights."""
    dx = max(box[0] - p.x, 0, p.x - box[2])
    dy = max(box[1] - p.y, 0, p.y - box[3])
    return float(np.hypot(dx, dy) / max(1.0, box[3] - box[1]))


def moving(a):
    """Ball detections that are not simply lying there."""
    if not a.detections:
        return []
    p = np.array([a.camera.steady(d.frame, d.x, d.y) if a.camera else (d.x, d.y) for d in a.detections])
    f = np.array([d.frame for d in a.detections])
    out = []
    for i, d in enumerate(a.detections):
        near = slice(*np.searchsorted(f, [d.frame - 2 * a.fps, d.frame + 2 * a.fps]))      # detections are in order
        same_place = np.hypot(*(p[near] - p[i]).T) < 0.6 * d.d
        if (same_place & (f[near] != d.frame)).sum() <= 1:
            out.append(d)
    return out


def glimpsed(swing, balls, a, fps):
    """True if a fast ball was seen beside the batter at the swing, even in too few frames to draw its path."""
    if not a.ok[swing]:
        return False
    near = [(d.frame, gap_to_box(d, a.boxes[swing])) for d in balls
            if swing - 0.35 * fps <= d.frame <= swing + 0.13 * fps]
    return any(0 < f1 - f0 <= 0.13 * fps and min(g0, g1) < 0.6 and abs(g1 - g0) / (f1 - f0) * fps > RUSH
               for f0, g0 in near for f1, g1 in near)


def pair(striker, a, fps):
    """Match swings with balls -> [(frame, incoming flight, outgoing flight)].

    Batters also move fast when they walk back or tap the bat, so a swing only counts when a ball reaches or leaves
    the batter around it. Videos in which no ball could be tracked at all fall back to the swings alone.
    """
    def there(frame):
        near = [f for f in range(frame - 2, frame + 3) if 0 <= f < a.frames and a.ok[f]]
        return a.boxes[min(near, key=lambda f: abs(f - frame))] if near else None

    def real(t):
        return t.speed is None or t.speed.kmh >= MIN_DELIVERY_KMH      # None: too few points to measure

    arriving, leaving = [], []
    for t in a.tracks:
        b0, b1 = there(t.start), there(t.end)
        if not real(t) or b1 is None:
            continue
        first, last = t.points[0], t.points[-1]
        if gap_to_box(last, b1) < REACH and gap_to_box(last, b1) <= gap_to_box(first, b1):
            arriving.append(t)
        elif b0 is not None and gap_to_box(first, b0) < REACH:
            leaving.append(t)
    if not arriving and not leaving:
        return [(s, None, None) for s in find_swings(striker, fps)]

    v = np.zeros(a.frames)
    v[striker.frames] = swing_curve(striker.kps, striker.frames, fps)
    out = []
    for t in arriving:
        lo, hi = max(0, t.end - round(0.25 * fps)), min(a.frames, t.end + round(0.4 * fps))
        s = lo + int(v[lo:hi].argmax())
        if v[s] < MIN_SWING or any(abs(s - o[0]) < 0.8 * fps for o in out):     # left alone, or a rebound
            continue
        off = [q for q in leaving if t.end - 1 <= q.start <= t.end + round(0.35 * fps)]
        out.append((s, t, min(off, key=lambda q: q.start) if off else None))
    for q in leaving:                                        # the delivery was missed but the hit was seen
        lo, hi = max(0, q.start - round(0.3 * fps)), min(a.frames, q.start + round(0.15 * fps))
        s = lo + int(v[lo:hi].argmax())
        if v[s] >= 5.0 and all(abs(s - o[0]) >= 0.8 * fps for o in out):
            out.append((s, None, q))
    balls = moving(a)
    for s in find_swings(striker, fps, min_speed=4.0):
        if all(abs(s - o[0]) >= 0.8 * fps for o in out) and glimpsed(s, balls, a, fps):
            out.append((s, None, None))
    return sorted(out, key=lambda o: o[0])


class Analyzer:
    def __init__(self, weights="weights", pose="yolo11s-pose.pt", ball="ball_yolo11s.pt", shot="shot_classifier.pt",
                 ball_imgsz=1280, ball_conf=0.10, device="cpu"):
        w = Path(weights)
        self.pose, self.ball = YOLO(w / pose), YOLO(w / ball)
        self.shots = ShotClassifier(w / shot)
        self.ball_imgsz, self.ball_conf, self.device = ball_imgsz, ball_conf, device

    def scan(self, path, batter=None, start=0.0, end=None, progress=None):
        """Run both networks over the video once."""
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise SystemExit(f"cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        size = (int(cap.get(3)), int(cap.get(4)))
        first = round(start * fps)
        last = round(end * fps) if end else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for _ in range(first):
            cap.grab()
        cam = CameraMotion()
        people, dets = [], []
        f = 0
        while first + f < last:
            good, img = cap.read()
            if not good:
                break
            r = self.pose.predict(img, imgsz=960, conf=0.25, device=self.device, verbose=False)[0]
            b = r.boxes.xyxy.cpu().numpy()
            k = r.keypoints.data.cpu().numpy() if len(b) else np.zeros((0, 17, 3))
            people.append((b, k))
            cam.add(img, b)
            r = self.ball.predict(img, imgsz=self.ball_imgsz, conf=self.ball_conf, device=self.device, verbose=False)[0]
            for (x1, y1, x2, y2), cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
                # motion blur stretches the box, so the short side is the better diameter
                dets.append(Detection(f, float(x1 + x2) / 2, float(y1 + y2) / 2, float(min(x2 - x1, y2 - y1)), float(cf)))
            f += 1
            if progress:
                progress(f, last - first)
        cap.release()
        return Analysis(str(path), fps, size, f, people, dets, camera=cam, hint=batter, offset=first / fps)

    def analyse(self, path, fov=65.0, slow_motion=1.0, **kw):
        a = self.scan(path, **kw)
        return self.interpret(a, fov, slow_motion)

    def interpret(self, a, fov=65.0, slow_motion=1.0):
        a.tracks = flights(a.detections, a.fps, a.size, a.camera.steady)
        a.events = []
        fps = a.fps * slow_motion                       # real time between frames, for slowed-down footage
        striker, _ = choose(a.people, a.size, fps, a.hint)
        if striker is None:
            a.kp, a.ok, a.boxes = np.zeros((a.frames, 17, 3)), np.zeros(a.frames, bool), np.zeros((a.frames, 4))
            return a
        striker = rejoin(striker, follow(a.people, fps))
        a.kp, a.ok, a.boxes = striker.dense(a.frames)
        for t in a.tracks:
            t.speed = self._speed(t, a, fov, fps)
        for s, incoming, outgoing in pair(striker, a, fps):
            lo, hi = window(s, a.frames, fps)
            if a.ok[lo:hi].mean() < 0.6:
                continue
            a.events.append(Event(s, lo, hi, self.shots(a.kp[lo:hi], a.ok[lo:hi]), incoming, outgoing,
                                  incoming and incoming.speed, outgoing and outgoing.speed))
        return a

    @staticmethod
    def _speed(track, a, fov, fps):
        f, xy, d = track.arrays()
        keep = f <= f[0] + 0.5 * fps                    # later flight is slowed by drag and bends with gravity
        return estimate(f[keep] / fps, xy[keep], d[keep], *a.size, fov)

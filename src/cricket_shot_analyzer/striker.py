"""Find the batter on strike among everyone in the picture.

In a wide view the umpire and the bowler are bigger and more central than the batter, so size alone picks the
wrong person. People are followed from frame to frame, and the striker is the one who stands at the far end (or
fills a close view) and swings fast with both hands together.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Person:
    frames: list = field(default_factory=list)
    boxes: list = field(default_factory=list)
    kps: list = field(default_factory=list)

    def dense(self, n):
        """-> keypoints (n, 17, 3), found (n,), boxes (n, 4)"""
        k, ok, b = np.zeros((n, 17, 3), np.float32), np.zeros(n, bool), np.zeros((n, 4), np.float32)
        k[self.frames], ok[self.frames], b[self.frames] = self.kps, True, self.boxes
        return k, ok, b


def iou(a, b):
    """Pairwise overlap of (N, 4) and (M, 4) boxes."""
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    i = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = np.prod(a[:, 2:] - a[:, :2], axis=1)[:, None] + np.prod(b[:, 2:] - b[:, :2], axis=1)[None]
    return i / (area - i + 1e-9)


def follow(people, fps=25.0, min_iou=0.2):
    """people: one (boxes, keypoints) pair per frame -> list of Person."""
    gap = max(3, round(0.3 * fps))
    live, done = [], []
    for f, (b, k) in enumerate(people):
        done += [p for p in live if f - p.frames[-1] > gap]
        live = [p for p in live if f - p.frames[-1] <= gap]
        taken = set()
        if live and len(b):
            m = iou(np.array([p.boxes[-1] for p in live]), np.asarray(b))
            while m.size and m.max() >= min_iou:
                i, j = np.unravel_index(m.argmax(), m.shape)
                live[i].frames.append(f)
                live[i].boxes.append(b[j])
                live[i].kps.append(k[j])
                taken.add(j)
                m[i], m[:, j] = -1, -1
        live += [Person([f], [b[j]], [k[j]]) for j in range(len(b)) if j not in taken]
    return done + live


def swing_curve(kps, frames, fps):
    """Speed of the hands relative to the hips in torso lengths per second; 0 where the hands are apart or unseen.

    The largest single step in each short window is left out. A swing is spread over several frames, while a cut in
    an edited video moves the hands in one, so cuts do not count as swings.
    """
    k = np.asarray(kps, float)
    f = np.asarray(frames, float)
    hip = (k[:, 11, :2] + k[:, 12, :2]) / 2
    torso = np.linalg.norm((k[:, 5, :2] + k[:, 6, :2]) / 2 - hip, axis=1)
    size = max(1e-3, float(np.median(torso)))
    local = np.array([np.median(torso[max(0, i - 12):i + 13]) for i in range(len(k))])
    local = np.clip(local, size * 0.3, size * 4)
    hands = ((k[:, 9, :2] + k[:, 10, :2]) / 2 - hip) / local[:, None]
    apart = np.linalg.norm(k[:, 9, :2] - k[:, 10, :2], axis=1) / local
    seen = (k[:, 9:11, 2].max(1) > 0.3) & (apart < 0.9)
    step = max(1, round(fps / 25))                            # compare frames about 1/25 s apart
    w = max(2, round(0.1 * fps / step))
    v = np.zeros(len(k))
    for i in range(w * step, len(k) - w * step):
        j = np.arange(i - w * step, i + w * step + 1, step)
        dt = np.diff(f[j]) / fps
        if dt.max() < 0.2 and seen[j].mean() > 0.5:
            moves = np.sort(np.linalg.norm(np.diff(hands[j], axis=0), axis=1) / dt)
            v[i] = moves[:-1].mean()
    return v


def score(person, size, fps):
    """-> (score, frame of the fastest swing)"""
    if len(person.frames) < 0.35 * fps:
        return 0.0, None
    w, h = size
    v = swing_curve(person.kps, person.frames, fps)
    i = int(v.argmax())
    b = np.array(person.boxes)
    cx, height = (b[i, 0] + b[i, 2]) / 2 / w, (b[i, 3] - b[i, 1]) / h
    early = slice(0, max(1, round(0.3 * fps)))
    foot = np.median(b[early, 3]) / h
    tall = np.median(b[early, 3] - b[early, 1]) / h
    near_end = foot > 0.66 and tall < 0.5 and w > h            # umpire, bowler or non-striker in a wide view
    s = min(v[i], 18) * np.exp(-((cx - 0.5) / 0.22) ** 2) * np.sqrt(height) * (0.2 if near_end else 1.0)
    return float(s), person.frames[i]


def rejoin(striker, tracks):
    """Add the pieces before and after a moment in which the batter was lost, if they stand in the same place."""
    def same(a, b):
        ha, hb = a[3] - a[1], b[3] - b[1]
        apart = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, a[3] - b[3])
        return apart < 0.6 * max(ha, hb) and 0.6 < ha / max(hb, 1e-6) < 1.67

    frames, boxes, kps = list(striker.frames), list(striker.boxes), list(striker.kps)
    for t in sorted((t for t in tracks if t.frames[0] > frames[-1]), key=lambda t: t.frames[0]):
        if t.frames[0] > frames[-1] and same(boxes[-1], t.boxes[0]):
            frames, boxes, kps = frames + t.frames, boxes + t.boxes, kps + t.kps
    for t in sorted((t for t in tracks if t.frames[-1] < frames[0]), key=lambda t: -t.frames[-1]):
        if t.frames[-1] < frames[0] and same(boxes[0], t.boxes[-1]):
            frames, boxes, kps = t.frames + frames, t.boxes + boxes, t.kps + kps
    return Person(frames, boxes, kps)


def choose(people, size, fps, hint=None):
    """The striker and the frame of the swing. hint is (x, y) from 0 to 1 where the batter stands at the start."""
    tracks = follow(people, fps)
    if not tracks:
        return None, None
    if hint is not None:
        def far(p):
            b = p.boxes[0]
            c = np.array([(b[0] + b[2]) / 2 / size[0], (b[1] + b[3]) / 2 / size[1]])
            return np.linalg.norm(c - hint) + 0.5 * p.frames[0] / max(1, len(people))
        best = min((p for p in tracks if len(p.frames) > 0.35 * fps), key=far, default=None)
        return (best, score(best, size, fps)[1]) if best else (None, None)
    ranked = sorted(((*score(p, size, fps), p) for p in tracks), key=lambda r: -r[0])
    return (ranked[0][2], ranked[0][1]) if ranked[0][0] > 0 else (None, None)

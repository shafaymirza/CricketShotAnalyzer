"""Name the shot from the batter's body movement.

tools/train_shots.py imports these same functions, so a video gives the model exactly what it saw in training.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .striker import swing_curve

T = 48                                                              # every shot is resampled to 48 steps
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]   # COCO left/right swap
TITLES = {"cover": "Cover Drive", "defense": "Defence", "flick": "Flick", "hook": "Hook", "late_cut": "Late Cut",
          "lofted": "Lofted Shot", "pull": "Pull", "square_cut": "Square Cut", "straight": "Straight Drive",
          "sweep": "Sweep"}


@dataclass
class Shot:
    name: str
    confidence: float
    ranking: list           # [(name, probability), ...] best first

    @property
    def title(self):
        return TITLES.get(self.name, self.name.replace("_", " ").title())


def normalise(kp, ok=None):
    """(N, 17, 3) pixel keypoints of one batter -> hip-centred, in units of torso length.

    The torso length is measured locally in time, so a camera that zooms in does not look like body movement.
    """
    kp = np.asarray(kp, np.float32).copy()
    n = len(kp)
    ok = np.ones(n, bool) if ok is None else np.asarray(ok, bool)
    flat = np.zeros((n, 51), np.float32)
    if ok.any():
        idx = np.arange(n)
        src = kp.reshape(n, -1)
        for j in range(51):
            flat[:, j] = np.interp(idx, idx[ok], src[ok, j])
    k = flat.reshape(n, 17, 3)
    hip = (k[:, 11, :2] + k[:, 12, :2]) / 2
    sho = (k[:, 5, :2] + k[:, 6, :2]) / 2
    torso = np.linalg.norm(sho - hip, axis=1)
    whole = float(np.median(torso[torso > 1])) if (torso > 1).any() else 1.0
    local = np.array([np.median(torso[max(0, i - 12):i + 13]) for i in range(n)])
    scale = np.clip(local, 0.3 * whole, 4 * whole)
    k[:, :, :2] = (k[:, :, :2] - hip[:, None, :]) / scale[:, None, None]
    return k


def resample(seq, t=T):
    n = len(seq)
    if n == 1:
        return np.repeat(seq, t, 0)
    src = np.linspace(0, n - 1, t)
    lo = np.floor(src).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = (src - lo)[:, None, None]
    return seq[lo] * (1 - w) + seq[hi] * w


def features(k):
    xy, conf = k[:, :, :2], k[:, :, 2:]
    vel = np.diff(xy, axis=0, prepend=xy[:1])
    return np.concatenate([xy.reshape(len(xy), -1), conf.reshape(len(xy), -1), vel.reshape(len(xy), -1) * 4],
                          axis=1).astype(np.float32)


def mirror(k):
    m = k[:, FLIP].copy()
    m[:, :, 0] *= -1
    return m


class ShotNet(nn.Module):
    def __init__(self, n_classes, n_feat=85, width=160, drop=0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_feat, width), nn.LayerNorm(width), nn.GELU())
        blocks = []
        for d in (1, 2, 4):
            blocks += [nn.Conv1d(width, width, 5, padding=2 * d, dilation=d), nn.BatchNorm1d(width), nn.GELU(),
                       nn.Dropout(drop)]
        self.tcn = nn.Sequential(*blocks)
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.att = nn.Linear(width, 1)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(width, n_classes))

    def forward(self, x):
        h = self.inp(x)
        h = h + self.tcn(h.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        a = torch.softmax(self.att(h), dim=1)
        return self.head((a * h).sum(1))


BEFORE, AFTER = 1.2, 0.8        # seconds around the fastest moment of the swing


def window(swing, n, fps):
    return max(0, swing - round(BEFORE * fps)), min(n, swing + round(AFTER * fps) + 1)


class ShotClassifier:
    """Average of a few networks trained from different random starts."""

    def __init__(self, weights):
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        self.classes = list(ck["classes"])
        self.nets = []
        for state in ck["states"]:
            net = ShotNet(len(self.classes))
            net.load_state_dict(state)
            self.nets.append(net.eval())

    def probabilities(self, kp, ok=None):
        k = resample(normalise(kp, ok))
        x = torch.tensor(np.stack([features(k), features(mirror(k))]))     # left and right handers count the same
        with torch.no_grad():
            return torch.stack([n(x).softmax(1) for n in self.nets]).mean((0, 1)).numpy()

    def __call__(self, kp, ok=None):
        p = self.probabilities(kp, ok)
        order = np.argsort(-p)
        ranking = [(self.classes[i], float(p[i])) for i in order]
        return Shot(ranking[0][0], ranking[0][1], ranking)


def find_swings(person, fps, min_speed=5.0, min_apart=1.2):
    """Frames where the batter's hands move fastest: one per shot."""
    v = swing_curve(person.kps, person.frames, fps)
    out = []
    for i in np.argsort(-v):
        if v[i] < min_speed:
            break
        if all(abs(person.frames[i] - f) > min_apart * fps for f in out):
            out.append(person.frames[i])
    return sorted(out)

"""Ball speed from a single camera, using the ball as its own ruler.

A cricket ball is 7.2 cm wide. How big it looks gives its distance from the camera, and its position in the
frame gives the direction. Together they place the ball in 3D for every frame, and a robust straight line
through a short piece of flight gives the speed in metres per second.

Sideways speed does not depend on the lens. Speed towards or away from the camera does, so it uses the field
of view of the camera (a phone's main camera is about 65 degrees across the long side).
"""
from dataclasses import dataclass

import numpy as np

BALL_DIAMETER_M = 0.072
MAX_KMH = 170.0          # nothing in cricket is faster, so a larger reading is an error
MIN_POINTS = 4


@dataclass
class Speed:
    kmh: float
    low: float
    high: float
    points: int

    def __str__(self):
        return f"{self.kmh:.0f} km/h ({self.low:.0f} to {self.high:.0f})"


def focal_px(width, height, fov_deg=65.0):
    return max(width, height) / 2 / np.tan(np.radians(fov_deg) / 2)


def to_metres(xy, diameter_px, width, height, fov_deg=65.0):
    """Pixel centre and apparent diameter of the ball -> metres in camera coordinates (x right, y down, z away)."""
    xy = np.asarray(xy, float)
    d = np.maximum(np.asarray(diameter_px, float), 1.0)
    scale = BALL_DIAMETER_M / d                          # metres per pixel at the ball
    z = focal_px(width, height, fov_deg) * scale
    return np.column_stack([(xy[:, 0] - width / 2) * scale, (xy[:, 1] - height / 2) * scale, z])


def _smooth_diameter(t, d):
    """1/d is linear in time for a ball at constant depth speed, so fit that instead of trusting each box."""
    inv = 1 / np.maximum(d, 1.0)
    keep = np.ones(len(t), bool)
    for _ in range(3):
        a, b = np.polyfit(t[keep], inv[keep], 1)
        r = np.abs(inv - (a * t + b))
        keep = r <= max(2.5 * np.median(r[keep]), 1e-6)
        if keep.sum() < 3:
            keep[:] = True
            break
    fit = a * t + b
    floor = inv.min() * 0.5
    return 1 / np.maximum(fit, floor)


def estimate(times, xy, diameter_px, width, height, fov_deg=65.0, seed=0):
    """Speed over one straight piece of flight, with a 10 to 90 percent bootstrap range. None if unusable."""
    t, xy, d = np.asarray(times, float), np.asarray(xy, float), np.asarray(diameter_px, float)
    if len(t) < MIN_POINTS or t[-1] <= t[0]:
        return None

    def speed(idx):
        tt = t[idx]
        p = to_metres(xy[idx], _smooth_diameter(tt, d[idx]), width, height, fov_deg)
        v = [np.polyfit(tt, p[:, k], 1)[0] for k in range(3)]
        return float(np.linalg.norm(v) * 3.6)

    everything = np.arange(len(t))
    kmh = speed(everything)
    rng = np.random.default_rng(seed)
    runs = []
    for _ in range(60):
        idx = np.unique(rng.choice(everything, len(t)))
        if len(idx) >= 3:
            runs.append(speed(idx))
    low, high = np.percentile(runs, [10, 90]) if runs else (kmh, kmh)
    if not np.isfinite(kmh) or kmh > MAX_KMH:
        return None
    return Speed(kmh, float(min(low, kmh)), float(max(high, kmh)), len(t))

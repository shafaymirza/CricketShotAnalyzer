import numpy as np
import pytest

from cricket_shot_analyzer.speed import BALL_DIAMETER_M, estimate, focal_px

W, H = 1280, 720


def film(p0, v_kmh, direction, fps=30, n=10, noise=0.0, seed=0):
    """Photograph a ball in straight flight with an ideal camera."""
    rng = np.random.default_rng(seed)
    d = np.array(direction, float) / np.linalg.norm(direction)
    t = np.arange(n) / fps
    p = np.array(p0) + np.outer(t, d * v_kmh / 3.6)
    f = focal_px(W, H)
    xy = p[:, :2] / p[:, 2:] * f + [W / 2, H / 2]
    dia = BALL_DIAMETER_M / p[:, 2] * f
    return t, xy + rng.normal(0, noise, xy.shape), dia + rng.normal(0, noise, n)


@pytest.mark.parametrize("p0,v,d", [((-4, 0, 9), 60, (1, 0, 0)),          # across the frame
                                    ((0, 0, 18), 110, (0.1, 0, -1)),      # towards the camera
                                    ((1, 0.5, 6), 80, (0.5, -0.2, 1))])   # away and up
def test_clean_flight(p0, v, d):
    s = estimate(*film(p0, v, d, n=8), W, H)
    assert s.kmh == pytest.approx(v, rel=0.08)


def test_noisy_boxes_stay_close():
    got = [estimate(*film((-3, 0, 6), 70, (1, 0, -0.3), noise=0.7, seed=i), W, H).kmh for i in range(20)]
    assert np.median(got) == pytest.approx(70, rel=0.15)


def test_rejects_impossible_and_short():
    assert estimate(*film((-9, 0, 9), 400, (1, 0, 0)), W, H) is None
    assert estimate(*film((-4, 0, 9), 60, (1, 0, 0), n=3), W, H) is None

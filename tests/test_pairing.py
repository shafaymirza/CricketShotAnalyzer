import numpy as np

from cricket_shot_analyzer.pipeline import Analysis, Analyzer, pair
from cricket_shot_analyzer.striker import Person
from cricket_shot_analyzer.track import Detection, flights

FPS, SIZE, N = 25, (1280, 720), 200


def batter(swings):
    """A standing figure whose hands sweep across the body around the given frames."""
    k = np.zeros((N, 17, 3))
    k[..., 2] = 0.9
    k[:, 5:7, :2], k[:, 11:13, :2] = (640, 300), (640, 400)
    for s in swings:
        x = np.clip((np.arange(N) - s) / 5, -1, 1) * 120
        k[:, 9:11, 0] += np.where(abs(np.arange(N) - s) < 25, x, 0)[:, None]
    k[:, 9:11, 0] += 640
    k[:, 9:11, 1] = 340
    box = np.tile([560, 220, 720, 560], (N, 1)).astype(float)
    return Person(list(range(N)), list(box), list(k))


def analysis(person, dets):
    a = Analysis("", FPS, SIZE, N, [], dets)
    a.kp, a.ok, a.boxes = person.dense(N)
    a.tracks = flights(dets, FPS, SIZE)
    for t in a.tracks:
        t.speed = Analyzer._speed(t, a, 65.0, FPS)
    return a


def ball(f0, x0, y0, vx, vy, n=6, d=20):
    return [Detection(f0 + i, x0 + vx * i, y0 + vy * i, d, 0.7) for i in range(n)]


def test_swing_without_a_ball_is_not_a_shot():
    p = batter([50, 120])
    got = pair(p, analysis(p, ball(44, 100, 300, 85, 8)), FPS)
    assert len(got) == 1 and abs(got[0][0] - 50) <= 6 and got[0][1] is not None


def test_without_any_ball_every_swing_is_kept():
    p = batter([50, 120])
    assert len(pair(p, analysis(p, []), FPS)) == 2


def test_ball_far_from_the_batter_is_ignored():
    p = batter([50, 120])
    got = pair(p, analysis(p, ball(44, 100, 300, 85, 8) + ball(116, 20, 40, 40, 2)), FPS)
    assert len(got) == 1


def test_fast_ball_seen_in_only_two_frames_still_counts():
    p = batter([50, 120])
    two = [Detection(116, 250, 330, 20, 0.6), Detection(117, 480, 335, 20, 0.6)]
    got = pair(p, analysis(p, ball(44, 100, 300, 85, 8) + two), FPS)
    assert len(got) == 2 and got[1][1] is None and got[1][2] is None

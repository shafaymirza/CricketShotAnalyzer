import numpy as np

from cricket_shot_analyzer.track import Detection, fill, flights

SIZE, FPS = (1280, 720), 30


def line(f0, n, x0, y0, vx, vy, d=12, conf=0.6):
    return [Detection(f0 + i, x0 + vx * i, y0 + vy * i, d, conf) for i in range(n)]


def test_ball_lying_still_is_ignored():
    rng = np.random.default_rng(0)
    still = [Detection(f, 300 + rng.normal(0, 1), 600 + rng.normal(0, 1), 10, 0.9) for f in range(60)]
    assert flights(still, FPS, SIZE) == []


def test_flight_found_next_to_a_still_ball():
    dets = line(0, 40, 300, 600, 0, 0) + line(10, 12, 100, 200, 40, 5)
    got = flights(dets, FPS, SIZE)
    assert len(got) == 1 and (got[0].start, got[0].end) == (10, 21)


def test_gap_from_motion_blur_is_bridged():
    dets = [d for d in line(0, 14, 100, 200, 35, 4) if d.frame not in (6, 7)]
    got = flights(dets, FPS, SIZE)
    assert len(got) == 1
    assert len(fill(got[0]).points) == 14


def test_contact_splits_the_path():
    dets = line(0, 8, 900, 300, -50, 10) + line(8, 8, 560, 360, 55, -30)
    got = flights(dets, FPS, SIZE)
    assert len(got) == 2
    assert got[0].points[-1].x < got[0].points[0].x and got[1].points[-1].x > got[1].points[0].x


def test_random_false_alarms_make_no_flight():
    rng = np.random.default_rng(1)
    dets = [Detection(f, rng.uniform(0, 1280), rng.uniform(0, 720), 10, 0.2) for f in range(0, 60, 3)]
    assert len(flights(dets, FPS, SIZE)) == 0


def test_ball_hidden_behind_the_bat_splits_the_path():
    dets = line(0, 6, 420, 30, 25, 60) + line(9, 5, 766, 392, 60, 8)
    got = flights(dets, FPS, SIZE)
    assert [(t.start, t.end) for t in got] == [(0, 5), (9, 13)]

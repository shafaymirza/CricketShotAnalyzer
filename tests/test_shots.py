import numpy as np
import torch

from cricket_shot_analyzer.shots import T, ShotNet, features, find_swings, mirror, normalise, resample
from cricket_shot_analyzer.striker import Person, choose, follow, rejoin

BODY = np.array([[0, -2.0], [.1, -2.1], [-.1, -2.1], [.2, -2], [-.2, -2], [.4, -1.5], [-.4, -1.5], [.5, -1], [-.5, -1],
                 [.3, -.6], [.2, -.6], [.2, -.4], [-.2, -.4], [.2, .4], [-.2, .4], [.2, 1.2], [-.2, 1.2]])


def as_person(k):
    b = np.column_stack([k[:, :, 0].min(1), k[:, :, 1].min(1), k[:, :, 0].max(1), k[:, :, 1].max(1)])
    return Person(list(range(len(k))), list(b), list(k))


def person(n=60, scale=50, at=(400, 300)):
    k = np.ones((n, 17, 3), np.float32)
    k[:, :, :2] = BODY * scale + at
    return k


def test_distance_and_place_do_not_matter():
    a, b = normalise(person(scale=40, at=(100, 100))), normalise(person(scale=120, at=(900, 500)))
    assert np.allclose(a, b, atol=1e-3)


def test_missing_frames_are_filled():
    k, ok = person(), np.ones(60, bool)
    k[20:25], ok[20:25] = 0, False
    assert np.allclose(normalise(k, ok), normalise(person()), atol=1e-3)


def test_mirror_twice_is_identity():
    k = normalise(person())
    assert np.allclose(mirror(mirror(k)), k)


def test_network_shape():
    x = torch.tensor(features(resample(normalise(person()))))[None]
    assert x.shape == (1, T, 85)
    assert ShotNet(10).eval()(x).shape == (1, 10)


def test_one_swing_is_found_once():
    k = person(90)
    for i in range(40, 46):
        k[i:, 9:11, 0] += 30
    assert len(s := find_swings(as_person(k), 30)) == 1
    assert 38 <= s[0] <= 47


def test_standing_still_is_not_a_shot():
    k = person(90)
    k[:, :, :2] += np.random.default_rng(0).normal(0, 0.8, (90, 17, 2))
    assert find_swings(as_person(k), 30) == []


def test_striker_is_not_the_umpire():
    """Wide view: the umpire is bigger and more central, but only the batter swings."""
    batter, umpire = person(90, 25, (660, 250)), person(90, 60, (640, 620))
    for i in range(50, 56):
        batter[i:, 9:11, 0] += 15
    frames = []
    for i in range(90):
        k = np.stack([umpire[i], batter[i]])
        b = np.column_stack([k[:, :, 0].min(1), k[:, :, 1].min(1), k[:, :, 0].max(1), k[:, :, 1].max(1)])
        frames.append((b, k))
    who, swing = choose(frames, (1280, 720), 30)
    assert who.boxes[0][3] < 400
    assert 48 <= swing <= 58


def test_a_jump_cut_is_not_a_swing():
    k = person(90)
    k[45:, 9:11, :2] += [120, -60]
    assert find_swings(as_person(k), 30) == []


def test_batter_is_followed_after_being_lost_for_a_second():
    k = person(90)
    whole = as_person(k)
    people = [(np.array([whole.boxes[f]]), k[f:f + 1]) if not 30 <= f < 60 else (np.zeros((0, 4)), k[:0]) for f in range(90)]
    bystander = whole.boxes[0] + np.array([500, 0, 500, 0])
    people[50] = (np.array([bystander]), k[:1])
    tracks = follow(people)
    out = rejoin(tracks[0], tracks)
    assert out.frames == [*range(30), *range(60, 90)]

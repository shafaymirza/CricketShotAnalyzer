"""Broadcast-style overlay: skeleton, ball trail, speed tag and shot card."""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .shots import TITLES
from .track import fill

FONT_DIR = Path(__file__).parent / "fonts"
BONES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
# colours are BGR
LIME, AMBER, WHITE, INK, GREY = (96, 255, 190), (40, 170, 255), (255, 255, 255), (20, 14, 10), (170, 165, 160)
MIN_CONF = 0.35


@lru_cache(maxsize=64)
def font(size, bold=True):
    p = FONT_DIR / ("BarlowCondensed-Bold.ttf" if bold else "BarlowCondensed-Medium.ttf")
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default(size)


@lru_cache(maxsize=512)
def _mask(text, size, bold):
    f = font(size, bold)
    x1, y1, x2, y2 = f.getbbox(text)
    top, bottom = f.getmetrics()
    im = Image.new("L", (max(1, int(x2) + 2), top + bottom), 0)
    ImageDraw.Draw(im).text((0, 0), text, font=f, fill=255)
    return np.asarray(im)


def text_size(text, size, bold=True):
    m = _mask(text, size, bold)
    return m.shape[1], m.shape[0]


def put(img, text, x, y, size, color=WHITE, bold=True, alpha=1.0, anchor="l"):
    m = _mask(text, int(size), bold)
    h, w = m.shape
    x = int(x - {"l": 0, "c": w / 2, "r": w}[anchor])
    y = int(y)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    a = (m[y0 - y:y1 - y, x0 - x:x1 - x] / 255.0 * alpha)[..., None]
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - a) + np.array(color) * a).astype(np.uint8)


def panel(img, x, y, w, h, color=INK, alpha=0.78):
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(img.shape[1], int(x + w)), min(img.shape[0], int(y + h))
    if x1 > x0 and y1 > y0:
        img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


def unit(img):
    return min(img.shape[:2]) / 720


def skeleton(img, k, color=LIME, box=None):
    size = (box[3] - box[1]) if box is not None and box[3] > box[1] else min(img.shape[:2]) / 2
    t = max(2, round(size / 110))
    for a, b in BONES:
        if k[a, 2] >= MIN_CONF and k[b, 2] >= MIN_CONF:
            p, q = tuple(int(v) for v in k[a, :2]), tuple(int(v) for v in k[b, :2])
            cv2.line(img, p, q, INK, t + 3, cv2.LINE_AA)
            cv2.line(img, p, q, color, t, cv2.LINE_AA)
    for j in range(5, 17):
        if k[j, 2] >= MIN_CONF:
            cv2.circle(img, tuple(int(v) for v in k[j, :2]), t + 1, WHITE, -1, cv2.LINE_AA)


def trail(img, track, frame, camera, color=AMBER, hold=0):
    """Glowing path of the ball up to this frame. It stays visible for `hold` frames after the flight ends."""
    if frame < track.start or frame > track.end + hold:
        return None
    pts = [q for q in fill(track).points if q.frame <= frame]
    if not pts:
        return None
    fade = 1.0 if frame <= track.end else 1 - (frame - track.end) / max(1, hold)
    xy = np.array([camera.current(frame, *camera.steady(q.frame, q.x, q.y)) for q in pts])
    u = unit(img)
    if len(xy) >= 2:
        x0, y0 = np.maximum(xy.min(0) - 30 * u, 0).astype(int)
        x1, y1 = np.minimum(xy.max(0) + 30 * u, [img.shape[1], img.shape[0]]).astype(int)
        if x1 > x0 and y1 > y0:
            roi = img[y0:y1, x0:x1]
            glow = np.zeros_like(roi)
            core = np.zeros_like(roi)
            p = np.round(xy - [x0, y0]).astype(int)
            for i in range(1, len(p)):
                w = i / (len(p) - 1)
                c = tuple(int(v * (0.35 + 0.65 * w)) for v in color)
                cv2.line(glow, tuple(p[i - 1].tolist()), tuple(p[i].tolist()), c, max(3, round((4 + 10 * w) * u)), cv2.LINE_AA)
                cv2.line(core, tuple(p[i - 1].tolist()), tuple(p[i].tolist()), tuple(int(v * w) for v in WHITE),
                         max(1, round((1 + 3 * w) * u)), cv2.LINE_AA)
            glow = cv2.GaussianBlur(glow, (0, 0), max(1.0, 5 * u))
            img[y0:y1, x0:x1] = cv2.add(roi, ((glow * 1.3 + core).clip(0, 255) * fade).astype(np.uint8))
    if frame <= track.end:
        x, y = float(xy[-1][0]), float(xy[-1][1])
        r = max(round(9 * u), round(pts[-1].d * 0.75))
        cv2.circle(img, (int(x), int(y)), r, color, max(2, round(2.5 * u)), cv2.LINE_AA)
        return x, y
    return None


def speed_tag(img, x, y, kmh, color=AMBER):
    u = unit(img)
    num, size = f"{kmh:.0f}", round(40 * u)
    nw, nh = text_size(num, size)
    kw, _ = text_size("km/h", round(20 * u), False)
    w, h = nw + kw + 30 * u, 46 * u
    x = min(max(4, x + 22 * u), img.shape[1] - w - 4)
    y = min(max(4, y - h - 12 * u), img.shape[0] - h - 4)
    panel(img, x, y, w, h, alpha=0.82)
    panel(img, x, y, 4 * u, h, color, 1)
    put(img, num, x + 13 * u, y + h / 2 - nh / 2, size)
    put(img, "km/h", x + 18 * u + nw, y + h - 30 * u, round(20 * u), GREY, False)


def shot_card(img, event, age, x=None, y=None):
    """Shot name with the three most likely answers. age runs from 0 (just appeared) to 1 (settled)."""
    u = unit(img)
    s = event.shot
    ease = 1 - (1 - min(1.0, age)) ** 3
    w, h = 330 * u, 218 * u
    x = 26 * u if x is None else x
    y = img.shape[0] - h - 26 * u if y is None else y
    x -= (1 - ease) * (w + 40 * u)
    panel(img, x, y, w, h, alpha=0.82)
    panel(img, x, y, 6 * u, h, LIME, 1)
    put(img, "SHOT", x + 24 * u, y + 10 * u, round(20 * u), GREY, False)
    put(img, s.title.upper(), x + 24 * u, y + 28 * u, round(48 * u), WHITE)
    for i, (name, p) in enumerate(s.ranking[:3]):
        yy = y + (100 + 37 * i) * u
        put(img, TITLES.get(name, name), x + 24 * u, yy - 5 * u, round(21 * u), WHITE if i == 0 else GREY, False)
        bx, bw = x + 150 * u, 112 * u
        panel(img, bx, yy + 4 * u, bw, 10 * u, (70, 62, 58), 0.9)
        panel(img, bx, yy + 4 * u, bw * p * ease, 10 * u, LIME if i == 0 else GREY, 1)
        put(img, f"{p * 100:.0f}%", x + w - 14 * u, yy - 5 * u, round(21 * u), WHITE if i == 0 else GREY, False, anchor="r")


def overlay(img, a, frame, hold_s=0.9, card_s=1.8):
    """Draw everything that belongs on this frame of the analysis, in place."""
    if frame < len(a.ok) and a.ok[frame]:
        skeleton(img, a.kp[frame], box=a.boxes[frame])
    hold = round(hold_s * a.fps)
    speeds = {}
    for e in a.events:
        for t, s in ((e.incoming, e.speed_in), (e.outgoing, e.speed_out)):
            if t is not None:
                speeds[id(t)] = s
    for t in a.tracks:
        if id(t) not in speeds:
            continue
        q = trail(img, t, frame, a.camera, hold=hold)
        if q is not None and speeds[id(t)] and frame - t.start >= 2:
            speed_tag(img, *q, speeds[id(t)].kmh)
    for e in a.events:
        shown = e.frame + round(0.15 * a.fps)
        if shown <= frame <= shown + card_s * a.fps:
            shot_card(img, e, (frame - shown + 1) / (0.25 * a.fps))
    return img

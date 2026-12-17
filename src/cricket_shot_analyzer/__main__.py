"""Command line: cricket-shot-analyzer VIDEO --out FOLDER"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import cv2

from .draw import overlay
from .pipeline import Analyzer

RELEASE = "https://github.com/shafaymirza/CricketShotAnalyzer/releases/download/v1.0/"
MODELS = ("ball_yolo11s.pt", "shot_classifier.pt")


def fetch_weights(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        p = folder / name
        if not p.exists():
            print(f"downloading {name}")
            tmp = p.with_suffix(".part")
            urllib.request.urlretrieve(RELEASE + name, tmp)
            tmp.replace(p)


def rows(a):
    for n, e in enumerate(a.events, 1):
        yield {"shot": n, "time_s": round(a.offset + e.frame / a.fps, 2), "name": e.shot.title,
               "confidence": round(e.shot.confidence, 3),
               "second_choice": e.shot.ranking[1][0],
               "ball_in_kmh": round(e.speed_in.kmh, 1) if e.speed_in else "",
               "ball_off_bat_kmh": round(e.speed_out.kmh, 1) if e.speed_out else "",
               "ball_off_bat_low": round(e.speed_out.low, 1) if e.speed_out else "",
               "ball_off_bat_high": round(e.speed_out.high, 1) if e.speed_out else ""}


def write_table(a, path):
    table = list(rows(a))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["shot", "time_s", "name", "confidence", "second_choice", "ball_in_kmh",
                                          "ball_off_bat_kmh", "ball_off_bat_low", "ball_off_bat_high"])
        w.writeheader()
        w.writerows(table)
    return table


def write_paths(a, path):
    """Every tracked flight, so the ball path can be plotted elsewhere."""
    out = [{"start_s": round(a.offset + t.start / a.fps, 3), "end_s": round(a.offset + t.end / a.fps, 3),
            "points": [[q.frame, round(q.x, 1), round(q.y, 1), round(q.d, 1)] for q in t.points]} for t in a.tracks]
    Path(path).write_text(json.dumps({"fps": a.fps, "size": a.size, "flights": out}), encoding="utf-8")


def write_video(a, src, dst, start=0.0):
    cap = cv2.VideoCapture(str(src))
    for _ in range(round(start * a.fps)):
        cap.grab()
    w, h = a.size[0] // 2 * 2, a.size[1] // 2 * 2
    ff = shutil.which("ffmpeg")
    if ff:
        p = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                              "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p",
                              str(dst)], stdin=subprocess.PIPE)
    else:
        vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (w, h))
    for f in range(a.frames):
        good, img = cap.read()
        if not good:
            break
        img = overlay(img, a, f)[:h, :w]
        if ff:
            p.stdin.write(img.tobytes())
        else:
            vw.write(img)
    if ff:
        p.stdin.close()
        p.wait()
    else:
        vw.release()
    cap.release()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cricket-shot-analyzer",
                                 description="Track the cricket ball and name the shot from body pose.")
    ap.add_argument("video")
    ap.add_argument("--out", default="runs/latest", help="output folder")
    ap.add_argument("--weights", default="weights", help="folder with the model files")
    ap.add_argument("--batter", type=float, nargs=2, metavar=("X", "Y"),
                    help="where the batter stands in the first frame, 0 to 1 across and down")
    ap.add_argument("--start", type=float, default=0.0, help="start second")
    ap.add_argument("--end", type=float, help="end second")
    ap.add_argument("--fov", type=float, default=65.0, help="camera field of view in degrees along the long side")
    ap.add_argument("--slow-motion", type=float, default=1.0, help="4 means the video plays four times slower than life")
    ap.add_argument("--device", default="cpu", help="cpu, 0 or mps")
    ap.add_argument("--no-video", action="store_true", help="only write the table and the ball paths")
    args = ap.parse_args(argv)

    if not Path(args.video).exists():
        sys.exit(f"no such file: {args.video}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fetch_weights(Path(args.weights))
    an = Analyzer(args.weights, device=args.device)

    def progress(f, n):
        if f % 25 == 0 or f == n:
            print(f"\r{f}/{n} frames", end="", flush=True)

    a = an.analyse(args.video, fov=args.fov, slow_motion=args.slow_motion, batter=args.batter, start=args.start,
                   end=args.end, progress=progress)
    print()
    table = write_table(a, out / "shots.csv")
    write_paths(a, out / "ball_paths.json")
    for r in table:
        ball = f"   ball in {r['ball_in_kmh']} km/h" if r["ball_in_kmh"] != "" else ""
        off = f"   off the bat {r['ball_off_bat_kmh']} km/h" if r["ball_off_bat_kmh"] != "" else ""
        print(f"{r['time_s']:7.2f}s  {r['name']:<15} {r['confidence'] * 100:3.0f}%{ball}{off}")
    if not table:
        print("no shots found")
    if not args.no_video:
        write_video(a, args.video, out / "annotated.mp4", args.start)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()

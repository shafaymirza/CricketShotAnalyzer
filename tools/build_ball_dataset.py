"""Build a single-class ball dataset from two CC BY 4.0 Roboflow exports, split by source clip.

The published splits put frames of the same clip in train and test. Here every clip belongs to exactly one
split, and val/test keep only one copy of each original frame (the exports contain augmented copies).

usage: python tools/build_ball_dataset.py RAW_DIR OUT_ZIP
"""
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SOURCES = {"ball_tracking": 0, "cricket_mayur": 0}      # class id of the ball in each export
MIXED = {"youtube", "ball_img", "", "demoo"}            # origin unclear, so these can only be trained on


def clip_of(name):
    return re.sub(r"[-_]?\d*_(jpg|png|jpeg)$", "", name.split(".rf.")[0])


def ball_rows(label, cid):
    rows = []
    for line in label.read_text().splitlines():
        p = line.split()
        if len(p) < 5 or int(p[0]) != cid:
            continue
        v = np.array(p[1:], float)
        if len(v) > 4:                                   # polygon to box
            x, y = v[0::2], v[1::2]
            v = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2, np.ptp(x), np.ptp(y)])
        rows.append("0 " + " ".join(f"{a:.6f}" for a in v))
    return rows


def main(raw, out):
    rng = random.Random(0)
    clips = defaultdict(list)
    for src, cid in SOURCES.items():
        for im in sorted((raw / src).glob("*/images/*")):
            lab = im.parents[1] / "labels" / f"{im.stem}.txt"
            if lab.exists():
                clips[(src, clip_of(im.name))].append((im, ball_rows(lab, cid)))
    split = {}
    for src in SOURCES:
        multi = sorted(k for k in clips if k[0] == src and k[1] not in MIXED and len(clips[k]) >= 15)
        rng.shuffle(multi)
        n = max(2, round(len(multi) * 0.12))
        split.update({k: "val" for k in multi[:n]})
        split.update({k: "test" for k in multi[n:2 * n]})
    stats = defaultdict(Counter)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        for key, items in clips.items():
            sp = split.get(key, "train")
            seen = set()
            for im, rows in items:
                orig = im.name.split(".rf.")[0]
                if sp != "train" and orig in seen:
                    continue
                seen.add(orig)
                stem = f"{key[0][:4]}_{im.stem}"
                z.write(im, f"ball/{sp}/images/{stem}{im.suffix}")
                z.writestr(f"ball/{sp}/labels/{stem}.txt", "\n".join(rows))
                stats[sp].update(images=1, balls=len(rows), empty=not rows)
            stats[sp]["clips"] += 1
    for sp, c in stats.items():
        print(sp, dict(c))
    print("val clips", sorted(k[1] for k, s in split.items() if s == "val"))
    print("test clips", sorted(k[1] for k, s in split.items() if s == "test"))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

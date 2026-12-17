"""Train the shot classifier on CricShot poses (from kaggle/extract_poses). Takes a few minutes on a laptop CPU.

usage: python tools/train_shots.py POSES_DIR OUT_DIR
Clips where the striker is not found count as wrong answers. Test clips are scored once, after training.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from cricket_shot_analyzer.shots import T, ShotNet, features, mirror, normalise, resample, window
from cricket_shot_analyzer.striker import choose

SEEDS, EPOCHS, BATCH = 5, 120, 64


def load(folder):
    clips = {}
    for p in sorted(Path(folder).glob("poses_*.npz")):
        z = np.load(p)
        for key in z.files:
            if "|" not in key:
                fps, n, w, h = z[key + "|meta"]
                clips[key] = (z[key], float(fps), int(n), (int(w), int(h)), z[key + "|gray"])
    return clips


def striker_window(rows, fps, n, size):
    """-> keypoints and found-mask around the swing, or None"""
    people = []
    for f in range(n):
        r = rows[rows[:, 0] == f]
        people.append((r[:, 1:5], r[:, 6:].reshape(-1, 17, 3)))
    who, swing = choose(people, size, fps)
    if who is None:
        return None
    k, ok, _ = who.dense(n)
    lo, hi = window(swing, n, fps)
    return (k[lo:hi], ok[lo:hi]) if ok[lo:hi].sum() >= 8 else None


def augment(k, rng):
    if rng.random() < 0.5:
        k = mirror(k)
    k = k.copy()
    k[:, :, :2] *= rng.uniform(0.9, 1.1, (1, 1, 2))
    k[:, :, :2] += rng.normal(0, 0.03, k[:, :, :2].shape)
    a = rng.uniform(-0.15, 0.15)
    k[:, :, :2] = k[:, :, :2] @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]], np.float32)
    n = len(k)
    keep = int(n * rng.uniform(0.75, 1.0))
    s = rng.integers(0, n - keep + 1)
    return resample(k[s:s + keep], T)


def batch(clips, rng=None):
    return torch.tensor(np.stack([features(augment(k, rng) if rng is not None else k) for k in clips]), dtype=torch.float32)


def probabilities(net, clips):
    net.eval()
    with torch.no_grad():
        return (net(batch(clips)).softmax(1) + net(batch([mirror(k) for k in clips])).softmax(1)).numpy() / 2


def main(poses, out):
    out.mkdir(parents=True, exist_ok=True)
    clips = load(poses)
    classes = sorted({k.split("/")[1] for k in clips})
    data = {s: ([], [], []) for s in ("train", "val", "test")}
    missed = {s: [0] * len(classes) for s in data}
    sig = {s: [] for s in data}
    for key in sorted(clips):
        split, c, _ = key.split("/")
        rows, fps, n, size, gray = clips[key]
        got = striker_window(rows, fps, n, size)
        if got is None:
            missed[split][classes.index(c)] += 1
            continue
        g = np.concatenate([gray[0].ravel(), gray[len(gray) // 2].ravel()]).astype(np.float32)
        g -= g.mean()
        sig[split].append(g / (np.linalg.norm(g) + 1e-6))
        data[split][0].append(resample(normalise(*got)))
        data[split][1].append(classes.index(c))
        data[split][2].append(key)
    seen = np.stack(sig["test"] + sig["val"])                 # drop training clips that repeat a val or test clip
    keep = (np.stack(sig["train"]) @ seen.T).max(1) < 0.98
    print("striker not found", {s: sum(v) for s, v in missed.items()}, " repeated clips dropped", int((~keep).sum()))
    Xtr = [x for x, k in zip(data["train"][0], keep) if k]
    ytr = np.array([y for y, k in zip(data["train"][1], keep) if k])
    Xva, yva = data["val"][0], np.array(data["val"][1])
    Xte, yte = data["test"][0], np.array(data["test"][1])

    states, pva, pte, history = [], 0, 0, []
    for seed in range(SEEDS):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = ShotNet(len(classes))
        steps = (len(Xtr) + BATCH - 1) // BATCH
        opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=EPOCHS * steps)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
        for ep in range(EPOCHS):
            net.train()
            order = rng.permutation(len(Xtr))
            for i in range(0, len(order), BATCH):
                idx = order[i:i + BATCH]
                loss = loss_fn(net(batch([Xtr[j] for j in idx], rng)), torch.tensor(ytr[idx]))
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
        v = probabilities(net, Xva)                          # last epoch is kept: nothing is picked on test or val
        pva, pte = pva + v / SEEDS, pte + probabilities(net, Xte) / SEEDS
        states.append(net.state_dict())
        history.append(round(float((v.argmax(1) == yva).mean()), 4))
        print(f"network {seed + 1}/{SEEDS}: val {history[-1]:.3f}", flush=True)

    total = len(yte) + sum(missed["test"])
    pred, order = pte.argmax(1), np.argsort(-pte, 1)
    cm = np.zeros((len(classes), len(classes)), int)
    np.add.at(cm, (yte, pred), 1)
    conf = pte.max(1)
    result = {"classes": classes, "test_clips": total, "striker_not_found": sum(missed["test"]),
              "test_accuracy": float((pred == yte).sum() / total),
              "test_top2": float(sum(y in o[:2] for y, o in zip(yte, order)) / total),
              "test_accuracy_when_found": float((pred == yte).mean()),
              "val_accuracy_when_found": float((pva.argmax(1) == yva).mean()),
              "sure_share": float((conf >= 0.6).mean()),
              "sure_accuracy": float((pred == yte)[conf >= 0.6].mean()),
              "train_clips": len(Xtr), "networks": SEEDS,
              "recall": {c: round(float(cm[i, i] / (cm[i].sum() + missed["test"][i])), 3) for i, c in enumerate(classes)},
              "confusion": cm.tolist(), "missed_test": missed["test"]}
    torch.save({"states": states, "classes": classes}, out / "shot_classifier.pt")
    (out / "shot_metrics.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "confusion"}, indent=1))
    for c, r in zip(classes, cm):
        print(f"{c:11}", *(f"{v:3d}" for v in r))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

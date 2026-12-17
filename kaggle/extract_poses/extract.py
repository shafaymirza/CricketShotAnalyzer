"""Run YOLO11s-pose on every CricShot clip and keep EVERY person (Kaggle CPU machine, no GPU needed).

Five copies of this script run side by side, each with its own SHARD. Choosing the striker and training happen
later on a laptop, so those steps can be checked and changed freely. The model and image size are the ones the
app uses, so training sees the same poses as real videos do.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

SHARD, SHARDS = 0, 5
W = Path("/kaggle/working")


def network():
    from ultralytics import YOLO
    model = YOLO("yolo11s-pose.pt")
    try:
        return YOLO(model.export(format="openvino", imgsz=(544, 960)), task="pose"), (544, 960)
    except Exception as e:
        print("OpenVINO failed, using PyTorch:", e, flush=True)
        return model, 960


def main():
    import cv2
    import numpy as np
    root = next(p for p in Path("/kaggle/input").rglob("train") if p.is_dir() and any(p.glob("*/*.avi"))).parent
    clips = sorted(p for s in ("train", "val", "test") for p in (root / s).glob("*/*")
                   if p.suffix.lower() in (".avi", ".mp4") and not p.name.startswith("."))[SHARD::SHARDS]
    model, imgsz = network()
    out, t0, total = {}, time.time(), 0
    for n, p in enumerate(clips):
        cap = cv2.VideoCapture(str(p))
        fps, rows, grays, size = cap.get(5) or 25, [], [], (0, 0)
        while len(grays) < 150:
            ok, im = cap.read()
            if not ok:
                break
            size = im.shape[1], im.shape[0]
            r = model.predict(im, imgsz=imgsz, conf=0.2, device="cpu", verbose=False)[0]
            if len(r.boxes):
                b, c = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
                rows.append(np.column_stack([np.full(len(b), len(grays)), b, c,
                                             r.keypoints.data.cpu().numpy().reshape(len(b), -1)]))
            grays.append(cv2.cvtColor(cv2.resize(im, (64, 36), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))
        cap.release()
        total += len(grays)
        key = f"{p.parts[-3]}/{p.parts[-2]}/{p.stem}"
        out[key] = np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 57), np.float32)
        out[key + "|meta"] = np.array([fps, len(grays), *size], np.float32)
        out[key + "|gray"] = np.stack(grays) if grays else np.zeros((1, 36, 64), np.uint8)
        if n % 10 == 0:
            print(n, len(clips), round(time.time() - t0), "s", total, "frames", flush=True)
    np.savez_compressed(W / f"poses_{SHARD}.npz", **out)


if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "openvino"])
    os.chdir("/tmp")
    main()

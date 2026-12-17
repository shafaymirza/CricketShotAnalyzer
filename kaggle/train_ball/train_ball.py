"""Fine-tune YOLO11s to find the cricket ball (Kaggle, 2x T4). Test clips are never seen in training."""
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

subprocess.run("pip install -q ultralytics", shell=True)
from ultralytics import YOLO  # noqa: E402

W = Path("/kaggle/working")
D = Path("/kaggle/tmp/ball_data")
D.mkdir(parents=True, exist_ok=True)
z = next(Path("/kaggle/input").rglob("ball.zip"), None)
if z:
    zipfile.ZipFile(z).extractall(D)
    root = D / "ball"
else:                                                   # Kaggle may unpack the archive itself
    src = next(p for p in Path("/kaggle/input").rglob("train") if (p / "images").exists()).parent
    root = D / "ball"
    shutil.copytree(src, root)
(W / "ball.yaml").write_text(f"path: {root}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n  0: ball\n")

m = YOLO("yolo11s.pt")
m.train(data=str(W / "ball.yaml"), epochs=30, imgsz=960, batch=24, device=[0, 1], patience=10, close_mosaic=6,
        scale=0.6, degrees=5, hsv_h=0.03, hsv_s=0.6, hsv_v=0.5, cos_lr=True, workers=4, seed=0,
        project=str(W / "runs"), name="ball", exist_ok=True, plots=True)
best = W / "runs/ball/weights/best.pt"
shutil.copy(best, W / "ball_yolo11s.pt")
m = YOLO(best)
out = {}
for sp in ("val", "test"):
    r = m.val(data=str(W / "ball.yaml"), split=sp, imgsz=960, device=0, project=str(W / "runs"), name=f"eval_{sp}", exist_ok=True)
    out[sp] = {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map), "precision": float(r.box.mp), "recall": float(r.box.mr)}
json.dump(out, open(W / "ball_metrics.json", "w"), indent=1)
print(json.dumps(out, indent=1))

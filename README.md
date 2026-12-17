<div align="center">

# Cricket Shot Analyzer

**Tracks the ball's path and speed, and names the shot from the batter's body movement.** One ordinary video, no sensors.

<img src="assets/demo.gif" width="380" alt="Ball path, speed and shot name drawn over a batter in the nets">

[Watch the full video](https://github.com/shafaymirza/CricketShotAnalyzer/releases/download/v1.0/CricketShotAnalyzer_demo.mp4)

</div>

## Try it

```bash
git clone https://github.com/shafaymirza/CricketShotAnalyzer
cd CricketShotAnalyzer
pip install -e .

cricket-shot-analyzer batting.mp4 --out runs/day1
```

You get `annotated.mp4`, `shots.csv` (time, shot, confidence, ball speed in and off the bat) and `ball_paths.json`. The models download on first run. Python 3.10 or newer, no GPU needed, but expect about half a second per frame on a laptop CPU.

Useful options:

| Option | When |
|---|---|
| `--batter 0.3 0.6` | Several people in view: point at the batter in the first frame (0 to 1 across and down) |
| `--fov 80` | Your camera is wider than a normal phone lens (65 degrees). This changes the speed |
| `--slow-motion 4` | The video plays four times slower than real life |
| `--start 10 --end 25` | Only analyse these seconds |

## How it works

| Step | What happens |
|---|---|
| 1. Batter | YOLO11-pose finds 17 joints for everyone in view. The striker is picked by a fast two-handed swing, not by size, because the umpire is often bigger |
| 2. Ball | A YOLO11 detector trained on cricket balls runs on every frame. Detections are linked into flights, balls lying on the ground are dropped, and paths are cut where the ball meets the bat |
| 3. Shot moment | A swing only counts when a ball reaches or leaves the batter, so practice taps and walking back are ignored |
| 4. Speed | A cricket ball is 7.2 cm wide. Its size in pixels gives its distance, its position gives the direction, and a line through the flight gives km/h |
| 5. Shot name | A small network (temporal convolutions and a GRU) reads two seconds of movement and picks one of ten shots |

**Ten shots:** cover drive, straight drive, pull, hook, square cut, late cut, flick, sweep, lofted shot, defence.

## Results

Every score is on clips the models never trained on.

| Test | Result |
|---|---|
| Shot name, 250 broadcast clips, ten shots | **85%** right, 94% within the first two guesses |
| Shot name, when the model is at least 60% sure (86% of clips) | **93%** right |
| Ball detection, 794 images from unseen clips | **87%** precision, **74%** recall, mAP50 0.82 |

Right answers per shot (25 test clips each):

| Sweep | Hook | Pull | Late cut | Square cut | Flick | Lofted shot | Defence | Cover drive | Straight drive |
|---|---|---|---|---|---|---|---|---|---|
| 100% | 96% | 96% | 92% | 88% | 84% | 84% | 80% | 76% | 56% |

Three net sessions from free stock footage, checked by eye, show how the whole pipeline holds up on ordinary video:

| Clip | Shots found | False shots |
|---|---|---|
| Nets 1, used while tuning the rules | 20 of 21 | 0 |
| Nets 2, not used for tuning | 19 of 19 | 0 |
| Nets 3, ball visible for only a few frames, used while tuning | 15 of about 24 | 1, marked 0.8 s after the real shot |

Every shot in Nets 1 and 2 is a pull. The model called 31 of those 39 a pull and the other 8 a hook, which is nearly the same movement against a higher ball. Nets 3 has no agreed labels, so its shot names are not scored.

### The first model was watching the umpire

My first shot model scored 79% on the same kind of test, but it had learned from the wrong people. It took the biggest person near the middle of the picture as the batter, and in a broadcast view that is often the umpire or the bowler. The score looked fine because camera angles give away a lot. Now everyone is followed, and the batter is the one who swings with both hands together. I checked 40 random test clips by eye, and the box was on the batter in all but one or two.

## Known limits

- **Speed is an estimate.** It comes from the ball's size in a single view and has only been checked on simulated flights, not against a radar gun. A wrong `--fov` shifts every speed by the same factor.
- The ball needs to be more than a few pixels wide. In a wide handheld match clip the detector found birds and specks instead of the ball.
- At 24 to 30 frames per second a fast ball shows up in only a handful of frames. Those shots are still named, but get no path or speed. Filming at 60 fps or more helps.
- The shot model learned from broadcast cameras behind the bowler. Filming from a very different angle will lower the accuracy.
- Straight drives are the weakest shot, at 56%. They get mixed up with defence and the flick. On net videos some pulls are called hooks.

## Train it yourself

```bash
pip install -e .[dev]
pytest

# ball detector: put the two Roboflow exports in data/raw/ball_tracking and data/raw/cricket_mayur
python tools/build_ball_dataset.py data/raw data/upload/ball.zip
# then run kaggle/train_ball on a GPU

# shot model: run kaggle/extract_poses on CricShot, save the poses_*.npz files in data/poses
python tools/train_shots.py data/poses weights      # about an hour on a laptop CPU
```

## Credits

- **CricShot** clips from [Kaggle](https://www.kaggle.com/datasets/y231188pathak/cricshot), listed there as MIT. Only the body poses were used, and no clip is included here
- **New Ball Tracking** on [Roboflow Universe](https://universe.roboflow.com/cricket-ball-tracking-dataset/new-ball-tracking/dataset/1), CC BY 4.0
- **Cricket** by Mayur on [Roboflow Universe](https://universe.roboflow.com/mayur-vfrav/cricket-3syfj/dataset/1), CC BY 4.0
- **YOLO11** by [Ultralytics](https://github.com/ultralytics/ultralytics), AGPL-3.0
- **Barlow Condensed** font, SIL Open Font License
- Demo clips are free stock footage, with the batter's face blurred. Music: Mixkit, free license

## License

AGPL-3.0. Built by [Shafay Mirza](https://github.com/shafaymirza).

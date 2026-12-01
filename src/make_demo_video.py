"""Build the built-in "production line" demo video for the website's Video page.

Real factory footage of NEU-DET-style steel is not available, so we simulate it: TEST photos
(never seen in training) are stacked into one long strip, and a 200 x 200 camera window scrolls
along it, like steel moving under a fixed inspection camera. The strip moves vertically because
that is the rolling direction in NEU-DET photos (scratches run top to bottom).

Outputs:
    app/assets/videos/production_line.mp4    the input video (native 200 x 200 frames)
    app/assets/videos/production_line.json   ground truth: photos used, true defect counts

Usage:
    python src/make_demo_video.py --data data/processed/yolo/data.yaml
"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from video_utils import encode_mp4  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/yolo/data.yaml")
    ap.add_argument("--per-class", type=int, default=2, help="test photos per defect type in the strip")
    ap.add_argument("--step", type=int, default=20, help="pixels the strip moves per frame")
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "app" / "assets" / "videos"))
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.data).read_text())
    root, names = Path(cfg["path"]), cfg["names"]
    by_class = {}
    for img in sorted((root / cfg["test"]).glob("*")):
        lbl = root / "labels" / "test" / f"{img.stem}.txt"
        rows = [line.split() for line in lbl.read_text().splitlines() if line.strip()] if lbl.exists() else []
        classes = {int(r[0]) for r in rows}
        if len(classes) == 1:
            by_class.setdefault(names[classes.pop()], []).append((img, rows))

    rng = random.Random(args.seed)
    picks = [p for cls in sorted(by_class) for p in rng.sample(by_class[cls], args.per_class)]
    rng.shuffle(picks)  # mixed order, like a real strip

    tiles, truth = [], Counter()
    for img, rows in picks:
        tiles.append(np.asarray(Image.open(img).convert("L").resize((200, 200))))
        truth.update(names[int(r[0])] for r in rows)
    strip = np.vstack(tiles)  # (200 * n, 200)

    frames = []
    for y in range(0, strip.shape[0] - 200 + 1, args.step):
        win = strip[y:y + 200]
        frames.append(np.repeat(win[:, :, None], 3, axis=2))  # greyscale -> RGB

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "production_line.mp4").write_bytes(encode_mp4(frames, args.fps))
    meta = {
        "photos": [p[0].stem for p in picks], "frames": len(frames), "fps": args.fps,
        "step_px": args.step, "true_defects": dict(sorted(truth.items())),
        "true_total": int(sum(truth.values())),
    }
    (out / "production_line.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(picks)} test photos -> strip {strip.shape[1]}x{strip.shape[0]} px -> {len(frames)} frames "
          f"@ {args.fps:g} fps ({len(frames) / args.fps:.1f} s)")
    print(f"true defects in strip: {meta['true_total']} {meta['true_defects']}")
    print(f"wrote {out / 'production_line.mp4'} ({(out / 'production_line.mp4').stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()

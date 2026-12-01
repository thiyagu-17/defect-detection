"""Pre-compute every model's detections on the built-in production-line video.

Running RT-DETR on ~110 frames takes a minute or more on the website's CPU, so the default
result (each model at its own best-F1 threshold) is computed once here and shipped with the site.
Visitors who change the threshold or upload their own video get a live run instead.

Outputs (next to the input video):
    app/assets/videos/production_line__<run>.mp4    annotated video
    app/assets/videos/production_line__<run>.json   stats (threshold, unique defects, speed, ...)

Usage:
    python src/make_demo_video.py            # once, builds the input video
    python src/precompute_video_demo.py      # after training / whenever models change
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from common import best_conf  # noqa: E402
from video_utils import detect_video, encode_mp4, read_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=None, help="default: every models/*.pt")
    ap.add_argument("--video-dir", default=str(ROOT / "app" / "assets" / "videos"))
    args = ap.parse_args()

    vdir = Path(args.video_dir)
    meta = json.loads((vdir / "production_line.json").read_text())
    frames, fps, _, _ = read_video((vdir / "production_line.mp4").read_bytes(), max_frames=10_000)
    models = [Path(m) for m in args.models] if args.models else sorted((ROOT / "models").glob("*.pt"))
    for w in models:
        conf = round(best_conf(w.stem), 2)  # same 2-decimal value the Video page's slider starts at
        print(f"{w.stem}: {len(frames)} frames at conf {conf:.3f} ...", flush=True)
        annotated, stats = detect_video(str(w), frames, conf)
        (vdir / f"production_line__{w.stem}.mp4").write_bytes(encode_mp4(annotated, fps))
        stats["true_total"] = meta["true_total"]
        (vdir / f"production_line__{w.stem}.json").write_text(json.dumps(stats, indent=2))
        print(f"   tracked {stats['unique_total']} unique defects (true: {meta['true_total']}), "
              f"{stats['ms_per_frame']} ms/frame on this machine")


if __name__ == "__main__":
    main()

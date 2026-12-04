"""Side-by-side pictures for the website: the expert's boxes next to each network's boxes.

Each network is shown at its own best-F1 confidence threshold (the same as on the Try It page).

    python src/make_site_figures.py crazing_135 scratches_178 --out app/assets/figures
"""
import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from common import (MODELS, SAMPLES, best_conf, draw_boxes, label_font, pretty_model,  # noqa: E402
                    read_gt)

SCALE, GAP, TITLE_H = 3, 24, 52


def panel(img, boxes, title):
    pic = draw_boxes(img, boxes, scale=SCALE)
    out = Image.new("RGB", (pic.width, pic.height + TITLE_H), "white")
    out.paste(pic, (0, TITLE_H))
    d = ImageDraw.Draw(out)
    font = label_font(30)
    d.text(((pic.width - d.textlength(title, font=font)) / 2, 8), title, fill=(30, 41, 59), font=font)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos", nargs="+", help="sample names in app/assets/samples, without extension")
    ap.add_argument("--out", default="app/assets/figures")
    args = ap.parse_args()

    from ultralytics import RTDETR, YOLO

    runs = sorted((p for p in MODELS.glob("*.pt")), key=lambda p: "rtdetr" in p.stem)  # YOLO first
    models = [((RTDETR if "rtdetr" in p.stem else YOLO)(str(p)), p.stem) for p in runs]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in args.photos:
        img = Image.open(SAMPLES / f"{name}.jpg").convert("RGB")
        gt = [(c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for c, cx, cy, w, h in
              read_gt(SAMPLES / f"{name}.txt")]
        panels = [panel(img, gt, "Expert")]
        for model, run in models:
            conf = round(best_conf(run), 2)
            r = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
            boxes = [(model.names[int(c)], *xyxy, p) for xyxy, c, p in
                     zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
            panels.append(panel(img, boxes, pretty_model(run)))
            print(f"{name}: {pretty_model(run)} {len(boxes)} boxes at {conf:.2f} (expert {len(gt)})")
        w = sum(p.width for p in panels) + GAP * (len(panels) - 1)
        sheet = Image.new("RGB", (w, panels[0].height), "white")
        x = 0
        for p in panels:
            sheet.paste(p, (x, 0))
            x += p.width + GAP
        sheet.save(out_dir / f"compare_{name}.png", optimize=True)


if __name__ == "__main__":
    main()

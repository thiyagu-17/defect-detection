"""Convert Pascal VOC annotations (NEU-DET, GC10-DET, ...) into YOLO and COCO
formats with a reproducible, class-stratified train/val/test split.

The script does not rely on the dataset's folder layout: it indexes every image
under --raw by file stem and pairs it with the XML file of the same stem.

Outputs (under --out):
    yolo/images/{train,val,test}/   copied images
    yolo/labels/{train,val,test}/   YOLO txt labels: "cls cx cy w h" (normalized)
    yolo/data.yaml                  dataset config for Ultralytics (YOLO & RT-DETR)
    coco/{train,val,test}.json      COCO-style annotations (for HF DETR / pycocotools)
    splits.csv                      which image went to which split
    prep_report.json                counts of everything that was kept / dropped

Usage:
    python src/prepare_data.py --raw data/raw/NEU-DET --out data/processed
"""
import argparse
import csv
import json
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import yaml
from PIL import Image
from sklearn.model_selection import train_test_split

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SPLITS = ("train", "val", "test")


def index_images(raw: Path):
    """Map file stem -> image path. Duplicated stems are reported and the first kept."""
    index, dupes = {}, []
    for p in sorted(raw.rglob("*")):
        if p.suffix.lower() in IMG_EXTS:
            if p.stem in index:
                dupes.append(str(p))
            else:
                index[p.stem] = p
    return index, dupes


def parse_voc(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    objects = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip()
        bb = obj.find("bndbox")
        if not name or bb is None:
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        objects.append((name, x1, y1, x2, y2))
    return (root.findtext("filename") or "").strip(), objects


def build_records(raw: Path, report: Counter):
    images, dupes = index_images(raw)
    report["images_found"] = len(images)
    report["duplicate_image_stems"] = len(dupes)

    records, used = [], set()
    for xml_path in sorted(raw.rglob("*.xml")):
        report["xml_found"] += 1
        filename, objects = parse_voc(xml_path)
        img_path = images.get(xml_path.stem) or images.get(Path(filename).stem)
        if img_path is None:
            report["xml_without_image"] += 1
            continue
        if img_path.stem in used:
            report["duplicate_xml_for_image"] += 1
            continue
        used.add(img_path.stem)

        # Trust the real image size, not the XML <size> field (often wrong).
        with Image.open(img_path) as im:
            w, h = im.size

        boxes = []
        for name, x1, y1, x2, y2 in objects:
            x1, x2 = sorted((max(0.0, min(x1, w)), max(0.0, min(x2, w))))
            y1, y2 = sorted((max(0.0, min(y1, h)), max(0.0, min(y2, h))))
            if x2 - x1 < 1 or y2 - y1 < 1:
                report["degenerate_boxes_dropped"] += 1
                continue
            boxes.append((name, x1, y1, x2, y2))
            report["boxes_kept"] += 1

        if not boxes:
            report["images_without_boxes"] += 1
        if len({b[0] for b in boxes}) > 1:
            report["images_with_multiple_classes"] += 1
        records.append({"stem": img_path.stem, "path": img_path, "w": w, "h": h, "boxes": boxes})

    report["images_without_xml"] = len(images) - len(used)
    return records


def stratify_key(rec):
    """Dominant class of the image. Most NEU-DET images show one defect type, ~7% show several."""
    if not rec["boxes"]:
        return "__background__"
    return Counter(b[0] for b in rec["boxes"]).most_common(1)[0][0]


def split_records(records, val_frac, test_frac, seed):
    keys = [stratify_key(r) for r in records]
    holdout = val_frac + test_frac
    try:
        train, rest, _, rest_keys = train_test_split(
            records, keys, test_size=holdout, stratify=keys, random_state=seed)
        val, test = train_test_split(
            rest, test_size=test_frac / holdout, stratify=rest_keys, random_state=seed)
    except ValueError as e:  # a class with too few images to stratify
        print(f"[warn] stratified split failed ({e}); falling back to random split")
        train, rest = train_test_split(records, test_size=holdout, random_state=seed)
        val, test = train_test_split(rest, test_size=test_frac / holdout, random_state=seed)
    return {"train": train, "val": val, "test": test}


def write_outputs(splits, class_names, out: Path):
    cid = {n: i for i, n in enumerate(class_names)}
    yolo, coco_dir = out / "yolo", out / "coco"
    coco_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, recs in splits.items():
        img_dir, lbl_dir = yolo / "images" / split, yolo / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        coco = {"images": [], "annotations": [],
                "categories": [{"id": i, "name": n} for i, n in enumerate(class_names)]}
        ann_id = 0
        for img_id, r in enumerate(recs):
            dst_name = r["stem"] + r["path"].suffix.lower()
            shutil.copy2(r["path"], img_dir / dst_name)
            w, h = r["w"], r["h"]

            lines = []
            for name, x1, y1, x2, y2 in r["boxes"]:
                cx, cy, bw, bh = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h, (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"{cid[name]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                coco["annotations"].append({
                    "id": ann_id, "image_id": img_id, "category_id": cid[name],
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "area": round((x2 - x1) * (y2 - y1), 2), "iscrowd": 0})
                ann_id += 1
            (lbl_dir / f"{r['stem']}.txt").write_text("\n".join(lines))

            coco["images"].append({"id": img_id, "file_name": f"{split}/{dst_name}", "width": w, "height": h})
            rows.append({"stem": r["stem"], "split": split, "dominant_class": stratify_key(r),
                         "n_boxes": len(r["boxes"]), "n_classes": len({b[0] for b in r["boxes"]}),
                         "width": w, "height": h})

        (coco_dir / f"{split}.json").write_text(json.dumps(coco))

    with open(out / "splits.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # no "path" key: Ultralytics then uses the folder of this file, so the dataset works wherever it is copied
    data_yaml = {"train": "images/train", "val": "images/val",
                 "test": "images/test", "names": {i: n for i, n in enumerate(class_names)}}
    (yolo / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False))


def print_summary(splits, class_names):
    counts = {s: Counter(b[0] for r in recs for b in r["boxes"]) for s, recs in splits.items()}
    print(f"\n{'class':<20}" + "".join(f"{s:>8}" for s in SPLITS))
    for n in class_names:
        print(f"{n:<20}" + "".join(f"{counts[s][n]:>8}" for s in SPLITS))
    print(f"{'images':<20}" + "".join(f"{len(splits[s]):>8}" for s in SPLITS))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/NEU-DET")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw, out = Path(args.raw), Path(args.out)
    if not raw.exists():
        raise SystemExit(f"{raw} not found - run src/download_data.py first")
    if out.exists():
        print(f"[info] removing previous output {out}")
        shutil.rmtree(out)

    report = Counter()
    records = build_records(raw, report)
    if not records:
        raise SystemExit("No image/XML pairs found. Check the --raw folder.")

    class_names = sorted({b[0] for r in records for b in r["boxes"]})
    splits = split_records(records, args.val, args.test, args.seed)
    write_outputs(splits, class_names, out)

    box_counts = {s: {n: sum(b[0] == n for r in recs for b in r["boxes"]) for n in class_names}
                  for s, recs in splits.items()}
    report_out = {**report, "classes": class_names, "seed": args.seed,
                  "split_sizes": {s: len(v) for s, v in splits.items()},
                  "box_counts": box_counts}
    (out / "prep_report.json").write_text(json.dumps(report_out, indent=2))

    print("Preparation report:")
    for k, v in report.items():
        print(f"  {k:<28}{v}")
    print_summary(splits, class_names)
    print(f"\nWrote {out.resolve()}")


if __name__ == "__main__":
    main()

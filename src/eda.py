"""Exploratory data analysis figures for the "Data & Prep" page.

Reads the YOLO-format output of prepare_data.py and writes PNGs to --figs:
    class_distribution.png   boxes per class, per split
    boxes_per_image.png      how many defects an image contains
    box_sizes.png            box width/height and relative area (small-defect analysis)
    samples_with_boxes.png   example images per class with ground-truth boxes

Usage:
    python src/eda.py --data data/processed/yolo --figs figures
"""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

SPLITS = ("train", "val", "test")


def load_labels(data: Path):
    """Return list of dicts: split, image path, boxes [(cls, cx, cy, w, h)]."""
    items = []
    for split in SPLITS:
        for img in sorted((data / "images" / split).glob("*")):
            lbl = data / "labels" / split / f"{img.stem}.txt"
            boxes = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    if line.strip():
                        c, *xywh = line.split()
                        boxes.append((int(c), *map(float, xywh)))
            items.append({"split": split, "img": img, "boxes": boxes})
    return items


def plot_class_distribution(items, names, figs):
    counts = {s: Counter(b[0] for it in items if it["split"] == s for b in it["boxes"]) for s in SPLITS}
    x = np.arange(len(names))
    width = 0.27
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, s in enumerate(SPLITS):
        vals = [counts[s][c] for c in range(len(names))]
        bars = ax.bar(x + (i - 1) * width, vals, width, label=s)
        ax.bar_label(bars, fontsize=7)
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("number of defect boxes")
    ax.set_title("Defect instances per class and split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "class_distribution.png", dpi=150)
    plt.close(fig)


def plot_boxes_per_image(items, figs):
    n = [len(it["boxes"]) for it in items]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(n, bins=range(0, max(n) + 2), edgecolor="white", align="left")
    ax.set_xlabel("defects in image")
    ax.set_ylabel("images")
    ax.set_title("Defects per image")
    fig.tight_layout()
    fig.savefig(figs / "boxes_per_image.png", dpi=150)
    plt.close(fig)


def plot_box_sizes(items, names, figs):
    boxes = np.array([b for it in items for b in it["boxes"]])
    cls, w, h = boxes[:, 0].astype(int), boxes[:, 3], boxes[:, 4]
    area = w * h

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    for c, name in enumerate(names):
        m = cls == c
        a1.scatter(w[m], h[m], s=6, alpha=0.5, label=name)
    a1.set_xlabel("box width (fraction of image)")
    a1.set_ylabel("box height (fraction of image)")
    a1.set_title("Box shapes")
    a1.legend(markerscale=3, fontsize=8)

    a2.boxplot([area[cls == c] for c in range(len(names))], labels=names, showfliers=False)
    a2.set_yscale("log")
    a2.set_ylabel("box area (fraction of image, log)")
    a2.set_title("Defect size by class")
    a2.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(figs / "box_sizes.png", dpi=150)
    plt.close(fig)


def plot_samples(items, names, figs, per_class=3, seed=0):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(names), per_class, figsize=(per_class * 2.6, len(names) * 2.6))
    axes = np.atleast_2d(axes)
    for c, name in enumerate(names):
        pool = [it for it in items if any(b[0] == c for b in it["boxes"])]
        picks = rng.choice(len(pool), size=min(per_class, len(pool)), replace=False) if pool else []
        for j in range(per_class):
            ax = axes[c, j]
            ax.axis("off")
            if j >= len(picks):
                continue
            it = pool[picks[j]]
            im = Image.open(it["img"]).convert("RGB")
            W, H = im.size
            ax.imshow(im)
            for bc, cx, cy, bw, bh in it["boxes"]:
                ax.add_patch(patches.Rectangle(((cx - bw / 2) * W, (cy - bh / 2) * H), bw * W, bh * H,
                                               fill=False, lw=1.5, color=f"C{int(bc)}"))
            if j == 0:
                ax.set_title(name, fontsize=9, loc="left")
    fig.suptitle("Ground-truth defect boxes", y=1.0)
    fig.tight_layout()
    fig.savefig(figs / "samples_with_boxes.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/processed/yolo")
    ap.add_argument("--figs", default="figures")
    args = ap.parse_args()

    data, figs = Path(args.data), Path(args.figs)
    figs.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((data / "data.yaml").read_text())
    names = [cfg["names"][i] for i in sorted(cfg["names"])]

    items = load_labels(data)
    if not any(it["boxes"] for it in items):
        raise SystemExit("No labels found - run prepare_data.py first")

    plot_class_distribution(items, names, figs)
    plot_boxes_per_image(items, figs)
    plot_box_sizes(items, names, figs)
    plot_samples(items, names, figs)
    print(f"Saved figures to {figs.resolve()}")


if __name__ == "__main__":
    main()

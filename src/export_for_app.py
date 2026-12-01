"""Collect everything the Streamlit site needs into small, committable folders.

The training outputs (runs/) and the dataset (data/) are git-ignored because they
are large. The public site only needs a few pieces of them:

    models/<run>.pt                       trained weights for the live demo
    results/<run>/training_log.csv        per-epoch loss / mAP curves
    app/assets/samples/<class>_<n>.jpg    a few TEST images (+ .txt labels) for the demo
    figures/splits.csv, prep_report.json  dataset tables for the Data page

Usage:
    python src/export_for_app.py --runs runs/yolov8m_seed0 runs/rtdetr-l_seed0
    python src/export_for_app.py --samples-only          # just the demo images
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def export_runs(runs, models_dir: Path, results_dir: Path):
    models_dir.mkdir(parents=True, exist_ok=True)
    for run in map(Path, runs):
        name = run.name
        best = run / "weights" / "best.pt"
        if best.exists():
            shutil.copy2(best, models_dir / f"{name}.pt")
            print(f"  weights   {best} -> {models_dir / f'{name}.pt'}  ({best.stat().st_size / 1e6:.1f} MB)")
        else:
            print(f"  [warn] no weights at {best}")
        log = run / "results.csv"
        if log.exists():
            (results_dir / name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(log, results_dir / name / "training_log.csv")
            print(f"  log       {log} -> {results_dir / name / 'training_log.csv'}")


def export_samples(data_yaml: Path, out: Path, per_class: int, seed: int):
    """Copy `per_class` test images per dominant class (test split only: models never saw them)."""
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg["path"])
    names = cfg["names"]
    by_class = defaultdict(list)
    for img in sorted((root / cfg["test"]).glob("*")):
        lbl = root / "labels" / "test" / f"{img.stem}.txt"
        if not lbl.exists():
            continue
        classes = [int(line.split()[0]) for line in lbl.read_text().splitlines() if line.strip()]
        if classes and len(set(classes)) == 1:  # keep the demo unambiguous: one defect type per image
            by_class[names[classes[0]]].append(img)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rng = random.Random(seed)
    for cls, imgs in sorted(by_class.items()):
        for img in rng.sample(imgs, min(per_class, len(imgs))):
            shutil.copy2(img, out / f"{img.stem}{img.suffix.lower()}")
            # ground-truth boxes (YOLO txt) so the demo can show the right answer next to predictions
            shutil.copy2(root / "labels" / "test" / f"{img.stem}.txt", out / f"{img.stem}.txt")
    n = sum(1 for p in out.iterdir() if p.suffix != ".txt")
    print(f"  samples   {n} test images (+ labels) -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=[], help="training run folders, e.g. runs/yolov8m_seed0")
    ap.add_argument("--data", default="data/processed/yolo/data.yaml")
    ap.add_argument("--prep-dir", default="data/processed", help="folder with splits.csv / prep_report.json")
    ap.add_argument("--per-class", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples-only", action="store_true")
    args = ap.parse_args()

    print("Exporting site assets:")
    if not args.samples_only:
        export_runs(args.runs, ROOT / "models", ROOT / "results")
        for f in ("splits.csv", "prep_report.json"):
            src = Path(args.prep_dir) / f
            if src.exists():
                (ROOT / "figures").mkdir(exist_ok=True)
                shutil.copy2(src, ROOT / "figures" / f)
    if Path(args.data).exists():
        export_samples(Path(args.data), ROOT / "app" / "assets" / "samples", args.per_class, args.seed)
    else:
        print(f"  [skip] samples: {args.data} not found")


if __name__ == "__main__":
    main()

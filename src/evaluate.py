"""Evaluate trained detectors on the held-out TEST split and compare them.

For every weights file given it produces:
    * mAP@0.5, mAP@0.5:0.95, precision, recall (Ultralytics validator, split=test)
    * per-class AP table
    * confusion matrix PNGs (copied into results/<run>/)
    * parameter count and batch-1 inference latency / FPS on the current device
    * detection quality by defect size: test boxes are split into small / medium / large
      tertiles by relative area. For each size we report recall (share of true boxes found:
      same class, IoU >= --iou) and precision (share of predicted boxes of that size that are
      correct). This is the "do transformers miss small defects?" analysis.

      Scores are reported at two confidence thresholds:
        fixed     the same cut-off for every model (--conf, default 0.25)
        best_f1   each model's own F1-optimal threshold, which is where the Ultralytics
                  precision/recall in summary.csv are measured. Different detectors calibrate
                  their confidence differently (RT-DETR's scores run higher than YOLO's), so
                  this is the fairer comparison.

Outputs in --out:
    summary.csv, per_class_ap.csv, recall_by_size.csv, recall_by_size.png, <run>/confusion_matrix*.png

Usage:
    python src/evaluate.py --weights runs/yolov8m_seed0/weights/best.pt runs/rtdetr-l_seed0/weights/best.pt
    python src/evaluate.py --size-only --weights models/*.pt     # redo only the size analysis (any device)
"""
import argparse
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

SIZE_BUCKETS = ("small", "medium", "large")


def run_name(weights: Path) -> str:
    # runs/<name>/weights/best.pt -> <name>;  models/<name>.pt -> <name>
    return weights.parent.parent.name if weights.parent.name == "weights" else weights.stem


def device_name() -> str:
    import platform

    import torch
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({platform.processor() or 'unknown'})"


def load_model(weights: Path):
    from ultralytics import RTDETR, YOLO
    return (RTDETR if "rtdetr" in str(weights).lower() else YOLO)(str(weights))


def load_test_gt(data_yaml: Path):
    """Return {image_path: array[n, 5] of (cls, x1, y1, x2, y2) normalized}."""
    cfg = yaml.safe_load(data_yaml.read_text())
    root = Path(cfg["path"])
    gt = {}
    for img in sorted((root / cfg["test"]).glob("*")):
        lbl = root / "labels" / "test" / f"{img.stem}.txt"
        rows = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if line.strip():
                    c, cx, cy, w, h = map(float, line.split())
                    rows.append((c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        gt[img] = np.array(rows, dtype=float).reshape(-1, 5)
    names = [cfg["names"][i] for i in sorted(cfg["names"])]
    return gt, names


def iou_matrix(a, b):
    """IoU between boxes a[n,4] and b[m,4] in xyxy."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def match(gt, pred_boxes, pred_cls, pred_conf, iou_thr):
    """Greedy one-to-one matching by confidence.

    Returns (gt_found[bool n_gt], pred_correct[bool n_pred]).
    """
    found = np.zeros(len(gt), dtype=bool)
    correct = np.zeros(len(pred_boxes), dtype=bool)
    if len(gt) == 0 or len(pred_boxes) == 0:
        return found, correct
    ious = iou_matrix(pred_boxes, gt[:, 1:])
    for p in np.argsort(-pred_conf):
        cand = np.where((~found) & (gt[:, 0] == pred_cls[p]) & (ious[p] >= iou_thr))[0]
        if len(cand):
            found[cand[np.argmax(ious[p, cand])]] = True
            correct[p] = True
    return found, correct


def predict_all(model, gt, imgsz, warmup=10):
    """Predict every test image once at a very low threshold; thresholds are applied afterwards."""
    preds, latencies = {}, []
    for i, img in enumerate(gt):
        r = model.predict(str(img), imgsz=imgsz, conf=0.001, verbose=False)[0]
        if i >= warmup:
            latencies.append(r.speed["inference"])
        preds[img] = (r.boxes.xyxyn.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())
    ms = float(np.mean(latencies)) if latencies else float("nan")
    return preds, ms


def quality_by_size(gt, preds, conf, iou_thr, edges):
    """Recall per GT-size bucket and precision per predicted-size bucket at one threshold."""
    gt_found, gt_area, pr_correct, pr_area = [], [], [], []
    for img, boxes in gt.items():
        pb, pc, pf = preds[img]
        keep = pf >= conf
        pb, pc, pf = pb[keep], pc[keep], pf[keep]
        found, correct = match(boxes, pb, pc, pf, iou_thr)
        gt_found.append(found)
        gt_area.append((boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2]))
        pr_correct.append(correct)
        pr_area.append((pb[:, 2] - pb[:, 0]) * (pb[:, 3] - pb[:, 1]))
    gt_found, gt_area = np.concatenate(gt_found), np.concatenate(gt_area)
    pr_correct, pr_area = np.concatenate(pr_correct), np.concatenate(pr_area)
    gb, pbk = np.digitize(gt_area, edges), np.digitize(pr_area, edges)  # 0 small, 1 medium, 2 large
    rows = []
    for b, size in enumerate(SIZE_BUCKETS):
        g, p = gb == b, pbk == b
        rows.append({"size": size, "n_boxes": int(g.sum()),
                     "recall": round(float(gt_found[g].mean()), 4) if g.any() else np.nan,
                     "n_pred": int(p.sum()),
                     "precision": round(float(pr_correct[p].mean()), 4) if p.any() else np.nan})
    return rows


def best_f1_conf(box) -> float:
    """Confidence at which Ultralytics reports P and R (max of the smoothed mean F1 curve)."""
    from ultralytics.utils.metrics import smooth
    f1 = np.asarray(box.f1_curve)
    return float(box.px[smooth(f1.mean(0), 0.1).argmax()]) if f1.size else 0.25


def plot_size(size_df, out: Path):
    df = size_df[size_df["threshold"] == "best_f1"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metric in zip(axes, ("recall", "precision")):
        pivot = df.pivot(index="size", columns="model", values=metric).reindex(list(SIZE_BUCKETS))
        pivot.plot.bar(ax=ax, rot=0)
        ax.set_ylim(0, 1)
        ax.set_title(f"{metric.capitalize()} by defect size")
        ax.set_xlabel("")
    axes[0].set_ylabel("score at each model's best-F1 threshold")
    fig.suptitle("Detection quality by defect size (test set)")
    fig.tight_layout()
    fig.savefig(out / "recall_by_size.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--data", default="data/processed/yolo/data.yaml")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.25, help="fixed confidence threshold for the size analysis")
    ap.add_argument("--iou", type=float, default=0.5, help="IoU threshold for the size analysis")
    ap.add_argument("--out", default="results")
    ap.add_argument("--size-only", action="store_true",
                    help="only recompute recall_by_size.csv/png; keep summary.csv and per_class_ap.csv as they are")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gt, names = load_test_gt(Path(args.data))
    all_areas = np.concatenate([(b[:, 3] - b[:, 1]) * (b[:, 4] - b[:, 2]) for b in gt.values()])
    edges = np.quantile(all_areas, [1 / 3, 2 / 3])  # data-driven size tertiles
    print(f"Test set: {len(gt)} images, {len(all_areas)} boxes; "
          f"size tertile edges (fraction of image area): {edges.round(4).tolist()}")

    summary, per_class, size_rows = [], [], []
    for w in map(Path, args.weights):
        name = run_name(w)
        print(f"\n=== {name} ===")
        model = load_model(w)
        n_params = sum(p.numel() for p in model.model.parameters())

        m = model.val(data=args.data, split="test", imgsz=args.imgsz, batch=args.batch,
                      plots=not args.size_only, project=str((out / "_val").resolve()), name=name,
                      exist_ok=True, verbose=False)
        box = m.box
        conf_opt = best_f1_conf(box)

        preds, ms = predict_all(model, gt, args.imgsz)
        for label, conf in (("fixed", args.conf), ("best_f1", conf_opt)):
            for row in quality_by_size(gt, preds, conf, args.iou, edges):
                size_rows.append({"model": name, "threshold": label, "conf": round(conf, 3), **row})
        print(f"best-F1 confidence threshold: {conf_opt:.3f}")

        if args.size_only:
            continue
        for i, c in enumerate(box.ap_class_index):
            per_class.append({"model": name, "class": names[int(c)],
                              "AP50": round(float(box.ap50[i]), 4), "AP50_95": round(float(box.ap[i]), 4)})
        run_out = out / name
        run_out.mkdir(exist_ok=True)
        for png in Path(m.save_dir).glob("confusion_matrix*.png"):
            shutil.copy2(png, run_out / png.name)
        summary.append({
            "model": name, "params_M": round(n_params / 1e6, 2),
            "mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4),
            "precision": round(float(box.mp), 4), "recall": round(float(box.mr), 4),
            "best_f1_conf": round(conf_opt, 3),
            "latency_ms_bs1": round(ms, 2), "FPS_bs1": round(1000 / ms, 1) if ms == ms and ms > 0 else None,
            "device": device_name(),
        })
        print(summary[-1])

    size_df = pd.DataFrame(size_rows)
    size_df.to_csv(out / "recall_by_size.csv", index=False)
    plot_size(size_df, out)
    print("\n" + size_df.to_string(index=False))
    if not args.size_only:
        pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
        pd.DataFrame(per_class).to_csv(out / "per_class_ap.csv", index=False)
        print("\n" + pd.DataFrame(summary).to_string(index=False))
    print(f"\nResults written to {out.resolve()}")


if __name__ == "__main__":
    main()

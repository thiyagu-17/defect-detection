"""Train a YOLO or RT-DETR detector with identical settings, so the comparison is fair.

Both models come from Ultralytics, which means the same data loader, augmentation
pipeline, image size, epochs and evaluation code are shared. Only the network
architecture differs. The model family is picked from the weights name.

Examples:
    python src/train.py --model yolov8m.pt  --epochs 100
    python src/train.py --model rtdetr-l.pt --epochs 100
    python src/train.py --model yolov8m.pt  --fraction 0.25 --name yolov8m_frac25   # data-efficiency run
    python src/train.py --model rtdetr-l.pt --resume                                # after a Colab disconnect
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="yolov8m.pt", help="yolov8s.pt, yolov8m.pt, yolo11m.pt, rtdetr-l.pt, ...")
    ap.add_argument("--data", default="data/processed/yolo/data.yaml")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of the training set to use")
    ap.add_argument("--patience", type=int, default=30, help="early-stopping patience (epochs)")
    ap.add_argument("--project", default="runs")
    ap.add_argument("--name", default=None, help="run name (default: <model>_seed<seed>)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from its weights/last.pt (same --model/--seed/--name)")
    args = ap.parse_args()

    from ultralytics import RTDETR, YOLO

    is_detr = "rtdetr" in Path(args.model).stem.lower()
    cls = RTDETR if is_detr else YOLO
    name = args.name or f"{Path(args.model).stem}_seed{args.seed}"

    if args.resume:
        last = Path(args.project).resolve() / name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Nothing to resume: {last} not found")
        import torch
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        # A finished run's last.pt has its optimizer stripped; Ultralytics would then silently start a
        # NEW training on its demo dataset instead of failing, so refuse here.
        if ckpt.get("optimizer") is None or ckpt.get("epoch", -1) < 0:
            raise SystemExit(f"{name} already finished training - nothing to resume. "
                             f"Its weights are in {last.parent / 'best.pt'}")
        print(f"Resuming {last}")
        cls(str(last)).train(resume=True)  # all settings are restored from the checkpoint
        run_dir = Path(args.project).resolve() / name
        print(f"\nBest weights: {run_dir / 'weights' / 'best.pt'}")
        return

    model = cls(args.model)
    results = model.train(
        data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
        seed=args.seed, deterministic=True, fraction=args.fraction, patience=args.patience,
        # Absolute path: recent Ultralytics versions redirect relative projects to a global runs_dir.
        project=str(Path(args.project).resolve()), name=name, exist_ok=True, workers=args.workers,
        pretrained=True, plots=True,
    )

    run_dir = Path(results.save_dir) if results is not None and hasattr(results, "save_dir") else Path(args.project) / name
    (run_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"\nBest weights: {run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()

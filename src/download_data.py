"""Download the NEU-DET steel surface defect dataset into data/raw/.

Uses kagglehub. Public datasets usually download without login; if Kaggle asks
for credentials, set KAGGLE_USERNAME and KAGGLE_KEY (from kaggle.com > Settings >
API > Create New Token) or download the zip manually and extract it into
data/raw/NEU-DET.

Usage:
    python src/download_data.py
    python src/download_data.py --slug <owner>/<dataset> --out data/raw/NEU-DET
"""
import argparse
import shutil
import sys
from pathlib import Path

# A commonly used Kaggle mirror of NEU-DET (images + Pascal VOC XML boxes).
# If it moves, search Kaggle for "NEU surface defect database" and pass --slug.
DEFAULT_SLUG = "kaustubhdikshit/neu-surface-defect-database"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--slug", default=DEFAULT_SLUG, help="Kaggle dataset slug owner/name")
    ap.add_argument("--out", default="data/raw/NEU-DET", help="Destination folder")
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        print(f"[skip] {out} already contains files.")
        return

    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed: pip install kagglehub")

    print(f"Downloading {args.slug} ...")
    src = Path(kagglehub.dataset_download(args.slug))
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, out, dirs_exist_ok=True)

    n_img = sum(1 for p in out.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    n_xml = sum(1 for _ in out.rglob("*.xml"))
    print(f"Done: {out.resolve()}  ({n_img} images, {n_xml} XML annotations)")


if __name__ == "__main__":
    main()

"""Shared paths, loaders and helpers for the Streamlit site."""
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
# Overridable so the site can be previewed against other result folders (e.g. a smoke test).
FIGURES = Path(os.environ.get("DD_FIGURES_DIR", ROOT / "figures"))
RESULTS = Path(os.environ.get("DD_RESULTS_DIR", ROOT / "results"))
MODELS = Path(os.environ.get("DD_MODELS_DIR", ROOT / "models"))
SAMPLES = APP_DIR / "assets" / "samples"

KAGGLE_URL = "https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database"
# Set this to a public link (e.g. a GitHub Release asset) once the processed dataset zip is uploaded.
PROCESSED_DATA_URL = None
REPO_URL = None  # e.g. "https://github.com/<you>/defect-detection"

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLASS_INFO = {
    "crazing": ("Crazing", "A network of fine cracks across the surface, a bit like dried mud."),
    "inclusion": ("Inclusion", "Bits of foreign material, such as slag or oxide, trapped in the steel."),
    "patches": ("Patches", "Irregular blotches where the surface looks different from its surroundings."),
    "pitted_surface": ("Pitted surface", "Many small pits or craters spread over a large area."),
    "rolled-in_scale": ("Rolled-in scale", "Flakes of oxide that the rolling mill pressed into the steel."),
    "scratches": ("Scratches", "Long, straight marks running along the rolling direction."),
}
CLASS_COLORS = {  # RGB, used for drawing boxes
    "crazing": (31, 119, 180), "inclusion": (255, 127, 14), "patches": (44, 160, 44),
    "pitted_surface": (214, 39, 40), "rolled-in_scale": (148, 103, 189), "scratches": (140, 86, 75),
}

# One color per model family, used consistently in every chart.
FAMILY_COLORS = {"YOLO": "#2563eb", "RT-DETR": "#ea580c", "other": "#6b7280"}
PRETTY_BASE = {
    "yolov8n": "YOLOv8-n", "yolov8s": "YOLOv8-s", "yolov8m": "YOLOv8-m", "yolov8l": "YOLOv8-l",
    "yolo11s": "YOLO11-s", "yolo11m": "YOLO11-m", "rtdetr-l": "RT-DETR-L", "rtdetr-x": "RT-DETR-X",
}


def class_label(c: str) -> str:
    return CLASS_INFO.get(c, (c, ""))[0]


def model_base(run: str) -> str:
    """'yolov8m_seed0' -> 'yolov8m'."""
    return run.split("_")[0]


def model_family(run: str) -> str:
    """Works for run names ('rtdetr-l_seed0') and display names ('RT-DETR-L')."""
    r = run.lower().replace("-", "")
    if r.startswith("rtdetr"):
        return "RT-DETR"
    if r.startswith("yolo"):
        return "YOLO"
    return "other"


def run_fraction(run: str) -> float:
    """'yolov8m_frac25' -> 0.25; runs without a frac tag used all training data."""
    m = re.search(r"frac(\d+)", run)
    return int(m.group(1)) / 100 if m else 1.0


def run_seed(run: str):
    m = re.search(r"seed(\d+)", run)
    return int(m.group(1)) if m else None


def pretty_model(run: str) -> str:
    """Human-readable model name, e.g. 'yolov8m_frac25' -> 'YOLOv8-m (25% data)'."""
    base = PRETTY_BASE.get(model_base(run), model_base(run))
    tags = []
    if run_fraction(run) < 1:
        tags.append(f"{run_fraction(run):.0%} data")
    if "smoke" in run:
        tags.append("smoke test")
    return f"{base} ({', '.join(tags)})" if tags else base


def family_color(run: str) -> str:
    return FAMILY_COLORS[model_family(run)]


SHADES = {"YOLO": ["#2563eb", "#60a5fa", "#1e3a8a"], "RT-DETR": ["#ea580c", "#fb923c", "#9a3412"],
          "other": ["#6b7280", "#9ca3af", "#374151"]}


def color_map(names):
    """Stable color per model name: blues for YOLO variants, oranges for RT-DETR variants."""
    seen, out = {}, {}
    for n in names:
        fam = model_family(n)
        i = seen.get(fam, 0)
        out[n] = SHADES[fam][i % len(SHADES[fam])]
        seen[fam] = i + 1
    return out


@st.cache_data
def read_csv(path: str):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def read_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def load_results():
    """Return (summary, per_class, by_size) DataFrames, or Nones if evaluation has not run yet."""
    return (read_csv(str(RESULTS / "summary.csv")), read_csv(str(RESULTS / "per_class_ap.csv")),
            read_csv(str(RESULTS / "recall_by_size.csv")))


def full_data_mean(df: pd.DataFrame, keys=()) -> pd.DataFrame:
    """Keep full-data runs, average over seeds. Adds `name` (pretty), `n_runs` and `<col>_std`."""
    df = df[df["model"].map(run_fraction) == 1.0].copy()
    df["base"] = df["model"].map(model_base)
    group = ["base", *keys]
    num = [c for c in df.select_dtypes("number").columns if c not in keys]
    g = df.groupby(group, sort=False)
    out = g[num].mean()
    std = g[num].std().add_suffix("_std")
    out = out.join(std).reset_index()
    out["n_runs"] = g.size().values
    out["name"] = out["base"].map(pretty_model)
    return out


def best_conf(run: str, default: float = 0.25) -> float:
    """The model's own best-F1 confidence threshold from the evaluation results (see evaluate.py)."""
    for path, col in ((RESULTS / "recall_by_size.csv", "conf"), (RESULTS / "summary.csv", "best_f1_conf")):
        df = read_csv(str(path))
        if df is None or col not in df.columns:
            continue
        rows = df[df["model"] == run]
        if "threshold" in df.columns:
            rows = rows[rows["threshold"] == "best_f1"]
        if len(rows) and pd.notna(rows[col].iloc[0]):
            return float(rows[col].iloc[0])
    return default


def available_models():
    return sorted(MODELS.glob("*.pt")) if MODELS.exists() else []


@st.cache_resource(show_spinner="Loading model...")
def load_model(path: str):
    from ultralytics import RTDETR, YOLO
    return (RTDETR if "rtdetr" in Path(path).stem.lower() else YOLO)(path)


def read_gt(label_path: Path):
    """YOLO txt -> list of (class_name, cx, cy, w, h) normalized."""
    if not label_path.exists():
        return []
    rows = []
    for line in label_path.read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = line.split()
            rows.append((CLASSES[int(c)], float(cx), float(cy), float(w), float(h)))
    return rows


def draw_boxes(img: Image.Image, boxes, scale: int = 3) -> Image.Image:
    """Draw (class, x1, y1, x2, y2[, conf]) boxes given in normalized coords.

    NEU-DET images are only 200x200 px, so they are upscaled first to keep labels legible.
    """
    img = img.convert("RGB")
    W, H = img.width * scale, img.height * scale
    img = img.resize((W, H), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for b in boxes:
        cls, x1, y1, x2, y2 = b[:5]
        color = CLASS_COLORS.get(cls, (255, 255, 0))
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=color, width=3)
        text = class_label(cls) + (f" {b[5]:.2f}" if len(b) > 5 else "")
        tx, ty = x1 * W + 3, max(0, y1 * H - 14) if y1 * H > 14 else y1 * H + 3
        tw = d.textlength(text)
        d.rectangle([tx - 2, ty - 1, tx + tw + 2, ty + 12], fill=color)
        d.text((tx, ty), text, fill=(255, 255, 255))
    return img


def page_header(title: str, intro: str = ""):
    st.title(title)
    if intro:
        st.markdown(f"<p style='font-size:1.1rem;opacity:.85'>{intro}</p>", unsafe_allow_html=True)


def results_missing_notice():
    st.info(
        "The models are still being trained. This page fills in automatically once the "
        "evaluation results (`results/summary.csv` and friends) are added to the repository.",
        icon=":material/hourglass_top:",
    )

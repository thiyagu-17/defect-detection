"""Shared paths, loaders, formatting and drawing helpers for the Streamlit site."""
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw, ImageFont

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
# Overridable so the site can be previewed against other result folders.
FIGURES = Path(os.environ.get("DD_FIGURES_DIR", ROOT / "figures"))
RESULTS = Path(os.environ.get("DD_RESULTS_DIR", ROOT / "results"))
MODELS = Path(os.environ.get("DD_MODELS_DIR", ROOT / "models"))
SAMPLES = APP_DIR / "assets" / "samples"

TEAM = ["Thiyagu Rajendran", "Natarajan Krishnan"]
PROGRAM = "MS in Data Science, University of Colorado Boulder"
KAGGLE_URL = "https://www.kaggle.com/datasets/kaustubhdikshit/neu-surface-defect-database"
REPO_URL = "https://github.com/thiyagu-17/defect-detection"
PROCESSED_DATA_URL = f"{REPO_URL}/tree/main/data/processed"
FIG_ASSETS = APP_DIR / "assets" / "figures"


def code_url(path: str) -> str:
    """Link to a file in the project repository."""
    return f"{REPO_URL}/blob/main/{path}"

# Size groups used in the defect-size analysis (src/evaluate.py): the 620 test boxes split into
# equal thirds by area, as a fraction of the photo's area.
SIZE_EDGES = (0.0761, 0.1799)

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
CLASS_INFO = {
    "crazing": ("Crazing", "A network of fine cracks across the surface."),
    "inclusion": ("Inclusion", "Foreign material such as slag or oxide trapped in the steel."),
    "patches": ("Patches", "Irregular areas that look different from the surrounding surface."),
    "pitted_surface": ("Pitted surface", "Many small pits spread over a large area."),
    "rolled-in_scale": ("Rolled-in scale", "Oxide flakes pressed into the steel by the rolls."),
    "scratches": ("Scratches", "Long, straight marks along the rolling direction."),
}
CLASS_COLORS = {  # RGB, used for drawing boxes
    "crazing": (37, 99, 235), "inclusion": (234, 88, 12), "patches": (22, 163, 74),
    "pitted_surface": (220, 38, 38), "rolled-in_scale": (147, 51, 234), "scratches": (8, 145, 178),
}

# One color per model family, used in every chart.
FAMILY_COLORS = {"YOLO": "#2563eb", "RT-DETR": "#ea580c", "other": "#64748b"}
SHADES = {"YOLO": ["#2563eb", "#60a5fa", "#1e3a8a"], "RT-DETR": ["#ea580c", "#fb923c", "#9a3412"],
          "other": ["#64748b", "#94a3b8", "#334155"]}
PRETTY_BASE = {
    "yolov8n": "YOLOv8-n", "yolov8s": "YOLOv8-s", "yolov8m": "YOLOv8-m", "yolov8l": "YOLOv8-l",
    "yolo11s": "YOLO11-s", "yolo11m": "YOLO11-m", "rtdetr-l": "RT-DETR-L", "rtdetr-x": "RT-DETR-X",
}

# Metric definitions, shown on the Results page and as tooltips elsewhere.
METRICS = {
    "mAP50_95": ("mAP@0.5:0.95", "higher",
                 "Mean average precision, averaged over the six defect types and over box-overlap thresholds "
                 "from 50% to 95%. Rewards finding the defects and drawing tight boxes. Our main metric."),
    "mAP50": ("mAP@0.5", "higher",
              "The same, but a box counts as correct as soon as it overlaps the true box by 50%."),
    "precision": ("Precision", "higher",
                  "Of the boxes the model drew, the share that were real defects of the right type. "
                  "Low precision means false alarms."),
    "recall": ("Recall", "higher",
               "Of the real defects, the share the model found with the right type. "
               "Low recall means missed defects."),
    "latency_ms_bs1": ("Time per photo", "lower",
                       "Inference time for one photo on an NVIDIA T4 GPU, without pre- and post-processing."),
    "params_M": ("Parameters", "lower", "Number of trainable weights in the network, in millions."),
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


def pretty_model(run: str) -> str:
    """Display name, e.g. 'yolov8m_frac25' -> 'YOLOv8-m (25% data)'."""
    base = PRETTY_BASE.get(model_base(run), model_base(run))
    tags = []
    if run_fraction(run) < 1:
        tags.append(f"{run_fraction(run):.0%} data")
    if "smoke" in run:
        tags.append("smoke test")
    return f"{base} ({', '.join(tags)})" if tags else base


def color_map(names):
    """Stable color per model name: blues for YOLO variants, oranges for RT-DETR variants."""
    seen, out = {}, {}
    for n in names:
        fam = model_family(n)
        i = seen.get(fam, 0)
        out[n] = SHADES[fam][i % len(SHADES[fam])]
        seen[fam] = i + 1
    return out


def pct(x, digits: int = 1) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * x:.{digits}f}%"


def style_fig(fig, height: int = 380, legend: bool = True):
    """Consistent chart styling across the site."""
    fig.update_layout(
        height=height, margin=dict(t=10, b=10, l=10, r=10), font=dict(family="Inter, sans-serif", size=13),
        plot_bgcolor="white", paper_bgcolor="white", showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""),
        hoverlabel=dict(font_family="Inter, sans-serif"),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cbd5e1", ticks="outside", tickcolor="#cbd5e1")
    fig.update_yaxes(gridcolor="#eef2f6", zeroline=False, linecolor="#cbd5e1")
    return fig


PLOT_CFG = {"displayModeBar": False}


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
    """Keep full-data runs, average over seeds. Adds `name` (display), `n_runs` and `<col>_std`."""
    df = df[df["model"].map(run_fraction) == 1.0].copy()
    df["base"] = df["model"].map(model_base)
    group = ["base", *keys]
    num = [c for c in df.select_dtypes("number").columns if c not in keys]
    g = df.groupby(group, sort=False)
    out = g[num].mean().join(g[num].std().add_suffix("_std")).reset_index()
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
    """Trained weights, YOLO first (the same order as on the Results page)."""
    if not MODELS.exists():
        return []
    return sorted(MODELS.glob("*.pt"), key=lambda p: (model_family(p.stem) != "YOLO", p.stem))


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


def label_font(size: int = 13):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1
        return ImageFont.load_default()


def draw_box_labels(img: Image.Image, boxes, prefix=None):
    """Draw (class, x1, y1, x2, y2[, conf]) boxes in normalized coords onto an RGB image in place."""
    W, H = img.size
    d = ImageDraw.Draw(img)
    fs = max(13, round(min(W, H) / 26))  # label size scales with the image so it stays readable when shown small
    font, lw, pad = label_font(fs), max(3, round(min(W, H) / 150)), max(4, fs // 3)
    for i, b in enumerate(boxes):
        cls, x1, y1, x2, y2 = b[:5]
        color = CLASS_COLORS.get(cls, (250, 204, 21))
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=color, width=lw)
        text = (prefix[i] if prefix else "") + class_label(cls) + (f"  {b[5]:.2f}" if len(b) > 5 else "")
        tw, th = d.textlength(text, font=font), fs + pad
        tx = min(max(0, x1 * W), W - tw - 2 * pad)
        ty = y1 * H - th if y1 * H > th else y1 * H + lw
        d.rectangle([tx, ty, tx + tw + 2 * pad, ty + th], fill=color)
        d.text((tx + pad, ty + pad / 2), text, fill=(255, 255, 255), font=font)
    return img


def draw_boxes(img: Image.Image, boxes, scale: int = 3) -> Image.Image:
    """Upscale a (small) photo for legibility and draw boxes on it."""
    img = img.convert("RGB")
    img = img.resize((img.width * scale, img.height * scale), Image.BILINEAR)
    return draw_box_labels(img, boxes)


def page_header(title: str, lede: str = ""):
    st.title(title, anchor=False)
    if lede:
        st.markdown(f"<p class='lede'>{lede}</p>", unsafe_allow_html=True)


def page_footer():
    st.markdown(
        f"<div class='site-footer'>{' and '.join(TEAM)} · {PROGRAM}<br>"
        f"Steel surface defect detection with YOLOv8 and RT-DETR · Data: NEU-DET"
        + (f" · <a href='{REPO_URL}' target='_blank'>Source code</a>" if REPO_URL else "") + "</div>",
        unsafe_allow_html=True,
    )


def links_box(title: str, items):
    """A bordered box of (label, url, description) links."""
    with st.container(border=True):
        lines = [f"**{title}**"] + [f"[{label}]({url}): {text}" for label, url, text in items]
        st.markdown("  \n".join(lines))


def results_missing_notice():
    st.info("Results will appear here once the evaluation files are added to the repository.")

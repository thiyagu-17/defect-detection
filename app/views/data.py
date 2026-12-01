import pandas as pd
import plotly.express as px
import streamlit as st

from common import FIGURES, KAGGLE_URL, PROCESSED_DATA_URL, class_label, page_header, read_csv, read_json

page_header(
    "Data & preparation",
    "Where the photos come from, what is in them, and how we turned them into training material.",
)

report = read_json(str(FIGURES / "prep_report.json"))
splits = read_csv(str(FIGURES / "splits.csv"))

# ---------------------------------------------------------------- source
st.markdown("## The dataset: NEU-DET")
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.markdown(
        f"""
**NEU-DET** is a public collection of photos of hot-rolled steel strip, published by
Northeastern University (China) for research on automatic surface inspection.

- **1,800 greyscale photos**, each 200 × 200 pixels
- **6 defect types**, 300 photos of each
- Every defect is marked with a **bounding box** (a rectangle) and a label, drawn by experts
- Annotations are in *Pascal VOC* format: one XML file per photo

**Raw data:** [NEU surface defect database on Kaggle]({KAGGLE_URL})
"""
    )
    if PROCESSED_DATA_URL:
        st.markdown(f"**Processed data (after our preparation):** [download]({PROCESSED_DATA_URL})")
with c2:
    if report:
        boxes = report.get("boxes_kept", 0)
        m1, m2 = st.columns(2)
        m1.metric("Photos", f"{report.get('images_found', 0):,}", border=True)
        m2.metric("Defect boxes", f"{boxes:,}", border=True)
        m3, m4 = st.columns(2)
        m3.metric("Defect types", len(report.get("classes", [])), border=True)
        m4.metric("Boxes per photo", f"{boxes / max(report.get('images_found', 1), 1):.1f}", border=True,
                  help="On average; some photos contain one defect, others up to "
                       f"{splits['n_boxes'].max() if splits is not None else 'nine'}.")

# ---------------------------------------------------------------- preparation
st.markdown("## How we prepared it")
steps = [
    ("Pair photos with labels",
     "Each photo is matched to the XML file with the same name. All 1,800 photos had a label file; "
     "no duplicates were found."),
    ("Check every box",
     "Box coordinates are clipped to the photo edges and boxes with zero width or height are removed, "
     "so a broken annotation can never crash training."),
    ("Convert the format",
     "The VOC boxes are converted to the YOLO text format (used to train both models) and to the COCO "
     "JSON format (a common standard, kept for reuse)."),
    ("Split 70 / 15 / 15",
     "Photos are divided into **training** (the models learn from these), **validation** (used to pick "
     "the best moment to stop training) and **test** (kept aside and used once, for the final scores). "
     "The split is *stratified*: every defect type is equally represented in each part. A fixed random "
     "seed (42) makes it exactly reproducible."),
]
for i, (title, body) in enumerate(steps, 1):
    with st.container(border=True):
        st.markdown(f"**{i}. {title}**  \n{body}")

if report and report.get("images_with_multiple_classes"):
    n = report["images_with_multiple_classes"]
    st.info(
        f"**Data quality note.** Although NEU-DET is organised as 300 photos per defect type, "
        f"{n} photos ({n / report['images_found']:.0%}) also contain boxes of a *second* defect type, "
        "for example a crazing photo with one patch in it. Real steel can have several flaws at once, "
        "so we kept these labels as they are. Each photo is assigned to the split of its most common "
        "defect type.",
        icon=":material/info:",
    )

# ---------------------------------------------------------------- split table + chart
st.markdown("## What ended up in each part")
if report and "box_counts" in report:
    bc = report["box_counts"]
    rows = [{"split": s, "defect": class_label(c), "boxes": n} for s, d in bc.items() for c, n in d.items()]
    df = pd.DataFrame(rows)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig = px.bar(df, x="defect", y="boxes", color="split", barmode="group",
                     color_discrete_sequence=["#334155", "#64748b", "#cbd5e1"],
                     labels={"defect": "", "boxes": "defect boxes"})
        fig.update_layout(height=380, margin=dict(t=10, b=10), legend_title_text="")
        st.plotly_chart(fig, config={"displayModeBar": False})
    with c2:
        table = df.pivot(index="defect", columns="split", values="boxes")[["train", "val", "test"]]
        table.loc["Total boxes"] = table.sum()
        sizes = report.get("split_sizes", {})
        table.loc["Photos"] = [sizes.get(s, 0) for s in ("train", "val", "test")]
        st.dataframe(table, width="stretch")
else:
    st.warning("Run `python src/prepare_data.py` and `python src/export_for_app.py` to populate this section.")

# ---------------------------------------------------------------- EDA figures
st.markdown("## A closer look")
tab1, tab2, tab3 = st.tabs(["Defect sizes", "Defects per photo", "Examples"])
with tab1:
    if (FIGURES / "box_sizes.png").exists():
        st.image(str(FIGURES / "box_sizes.png"), width="stretch")
    st.markdown(
        "Defect sizes vary enormously. *Pitted surface* boxes often cover almost the whole photo, "
        "while *inclusions* and some *scratches* cover less than 1% of it. Scratches are typically "
        "long and thin. This spread is why we separately measure how well each model finds "
        "**small** defects (see Results)."
    )
with tab2:
    if splits is not None:
        counts = splits["n_boxes"].value_counts().sort_index().reset_index()
        counts.columns = ["defects in photo", "photos"]
        fig = px.bar(counts, x="defects in photo", y="photos", color_discrete_sequence=["#334155"])
        fig.update_layout(height=340, margin=dict(t=10, b=10))
        st.plotly_chart(fig, config={"displayModeBar": False})
        st.markdown(
            f"Most photos contain one to three defects; the maximum is {splits['n_boxes'].max()}. "
            "A detector therefore has to find *every* defect, not just decide whether a photo is faulty."
        )
with tab3:
    if (FIGURES / "samples_with_boxes.png").exists():
        st.image(str(FIGURES / "samples_with_boxes.png"), width="content")
    st.caption("Three training photos per defect type with their expert-drawn boxes.")

# ---------------------------------------------------------------- downloads
st.markdown("## Downloads")
d1, d2 = st.columns(2)
if splits is not None:
    d1.download_button("Split assignment (splits.csv)", splits.to_csv(index=False), "splits.csv",
                       "text/csv", icon=":material/download:")
if (FIGURES / "prep_report.json").exists():
    d2.download_button("Preparation report (JSON)", (FIGURES / "prep_report.json").read_text(),
                       "prep_report.json", "application/json", icon=":material/download:")
st.caption("The processed dataset can be regenerated exactly with `python src/prepare_data.py` (seed 42).")

st.markdown("##### Citation")
st.caption(
    "K. Song and Y. Yan, *A noise robust method based on completed local binary patterns for hot-rolled "
    "steel strip surface defects*, Applied Surface Science, 2013.  \n"
    "Y. He, K. Song, Q. Meng and Y. Yan, *An end-to-end steel surface defect detection approach via "
    "fusing multiple hierarchical features*, IEEE Trans. Instrumentation and Measurement, 2020."
)

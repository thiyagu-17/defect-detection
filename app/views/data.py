import pandas as pd
import plotly.express as px
import streamlit as st

from common import (FIGURES, KAGGLE_URL, PLOT_CFG, PROCESSED_DATA_URL, class_label, code_url, links_box,
                    page_footer, page_header, read_csv, read_json, style_fig)

page_header(
    "Data",
    "Where the photos come from, what they contain, and how we prepared them for training and testing.",
)

report = read_json(str(FIGURES / "prep_report.json")) or {}
splits = read_csv(str(FIGURES / "splits.csv"))
n_img, n_box = report.get("images_found", 1800), report.get("boxes_kept", 4189)

# ---------------------------------------------------------------- source
st.markdown("## The dataset")
c1, c2 = st.columns([3, 2], gap="large")
with c1:
    st.markdown(
        f"""
We used **NEU-DET**, a public research dataset of hot-rolled steel surface defects. It contains
{n_img:,} greyscale photos of 200 × 200 pixels, 300 for each of six
defect types. Every defect is marked with a rectangle (bounding box) and a label, stored as one
Pascal VOC XML file per photo.

The photos come from a real hot-rolled steel production line and were labelled by the researchers
cited at the bottom of this page. We chose this dataset because it is the most widely used benchmark for
steel defect detection, it covers the six most common defect types in equal numbers, and every defect
already has an expert-drawn box, which is exactly what a detector needs to learn from.
"""
    )
    links_box("Data and code", [
        ("Raw data", KAGGLE_URL, "the original NEU-DET download on Kaggle"),
        ("Cleaned data", PROCESSED_DATA_URL, "our processed photos, labels and split, ready for training"),
        ("Cleaning code", code_url("src/prepare_data.py"), "the script that turns the raw data into the cleaned data"),
        ("Chart code", code_url("src/eda.py"), "the script that draws the charts on this page"),
    ])
with c2:
    m1, m2 = st.columns(2)
    m1.metric("Photos", f"{n_img:,}", border=True)
    m2.metric("Defect boxes", f"{n_box:,}", border=True)
    m3, m4 = st.columns(2)
    m3.metric("Defect types", len(report.get("classes", [])) or 6, border=True)
    m4.metric("Boxes per photo", f"{n_box / n_img:.1f}", border=True,
              help="Average. The number ranges from 1 to "
                   f"{int(splits['n_boxes'].max()) if splits is not None else 9} per photo.")

# ---------------------------------------------------------------- preparation
st.markdown("## How we prepared it")
steps = [
    ("Matched photos and labels",
     "Each photo was paired with the XML file of the same name. All 1,800 photos had a label file "
     "and there were no duplicates."),
    ("Checked every box",
     "Box coordinates were clipped to the photo edges, and boxes with zero width or height were removed, "
     "so a faulty annotation could not affect training."),
    ("Converted the labels",
     "We converted the boxes to the YOLO text format, which both networks are trained on, and also saved "
     "them in the COCO JSON format."),
    ("Split the photos 70 / 15 / 15",
     "**Training** photos are what the networks learn from. **Validation** photos are used during training "
     "to pick the best version of each network. **Test** photos are kept aside and used only once, for the "
     "final scores. The split is stratified, so every defect type is equally represented in each part, "
     "and it uses a fixed random seed (42) so it can be reproduced exactly."),
]
cols = st.columns(2, gap="medium")
for i, (title, body) in enumerate(steps):
    with cols[i % 2]:
        with st.container(border=True):
            st.markdown(f"**{i + 1}. {title}**  \n{body}")

st.markdown("## Before and after")
st.markdown(
    "The two boxes below show the label of one photo (a crazing defect, `crazing_135.jpg`) as it arrives in the "
    "raw data and after our preparation. Both describe the same two defects."
)
b1, b2 = st.columns(2, gap="large")
with b1:
    st.markdown("**Raw: Pascal VOC XML** (shortened)")
    st.code(
        """<annotation>
  <filename>crazing_135.jpg</filename>
  <size>
    <width>200</width> <height>200</height>
    <depth>1</depth>
  </size>
  <object>
    <name>crazing</name>
    <bndbox>
      <xmin>13</xmin> <ymin>23</ymin>
      <xmax>158</xmax> <ymax>106</ymax>
    </bndbox>
  </object>
  <object>
    <name>crazing</name>
    <bndbox>
      <xmin>50</xmin> <ymin>117</ymin>
      <xmax>178</xmax> <ymax>191</ymax>
    </bndbox>
  </object>
</annotation>""",
        language="xml",
    )
    st.markdown(
        "<p class='small-note'>One file per photo. Each defect is given by its type and the pixel positions of "
        "its top-left and bottom-right corners.</p>", unsafe_allow_html=True)
with b2:
    st.markdown("**Processed: YOLO text format**")
    st.code("0 0.427500 0.322500 0.725000 0.415000\n0 0.570000 0.770000 0.640000 0.370000", language="text")
    st.markdown(
        "<p class='small-note'>One line per defect: the defect type as a number (0 = crazing), then the box "
        "centre, width and height as fractions of the photo size. Using fractions means the labels stay correct "
        "when the networks resize the photo to 640 × 640 pixels. The photo itself is copied unchanged into "
        "the train, validation or test folder.</p>", unsafe_allow_html=True)

if report.get("images_with_multiple_classes"):
    n = report["images_with_multiple_classes"]
    st.markdown(
        f"**A note on label quality.** The dataset is organised as 300 photos per defect type, but {n} photos "
        f"({n / n_img:.0%}) also contain boxes of a second type, for example a crazing photo with one patch "
        "in it. Real steel can have several flaws at once, so we kept these labels unchanged. Each photo was "
        "assigned to the split of its most common defect type."
    )

# ---------------------------------------------------------------- split table + chart
st.markdown("## The three parts")
if "box_counts" in report:
    split_names = {"train": "Train", "val": "Validation", "test": "Test"}
    rows = [{"Split": split_names.get(s, s), "Defect type": class_label(c), "Boxes": n}
            for s, d in report["box_counts"].items() for c, n in d.items()]
    df = pd.DataFrame(rows)
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig = px.bar(df, x="Defect type", y="Boxes", color="Split", barmode="group",
                     color_discrete_sequence=["#1e293b", "#64748b", "#cbd5e1"],
                     labels={"Defect type": "", "Boxes": "Defect boxes"})
        fig.update_xaxes(tickangle=0, tickfont_size=11)
        st.plotly_chart(style_fig(fig, 360), config=PLOT_CFG)
    with c2:
        table = df.pivot(index="Defect type", columns="Split", values="Boxes")[["Train", "Validation", "Test"]]
        table.loc["All boxes"] = table.sum()
        sizes = report.get("split_sizes", {})
        table.loc["Photos"] = [sizes.get(s, 0) for s in ("train", "val", "test")]
        st.dataframe(table, width="stretch")
        st.markdown("<p class='small-note'>Number of defect boxes per defect type in each part, "
                    "and the number of photos.</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------- EDA figures
st.markdown("## A closer look at the defects")
tab1, tab2, tab3 = st.tabs(["Defect sizes", "Defects per photo", "Examples"])
with tab1:
    if (FIGURES / "box_sizes.png").exists():
        st.image(str(FIGURES / "box_sizes.png"), width="stretch")
    st.markdown(
        "Defect sizes vary a lot. Pitted surface boxes often cover almost the whole photo, while inclusions "
        "and some scratches cover less than 1% of it, and scratches are typically long and thin. Because of "
        "this spread, we also measured how well each network finds small, medium and large defects separately "
        "(see Results)."
    )
with tab2:
    if splits is not None:
        counts = splits["n_boxes"].value_counts().sort_index().reset_index()
        counts.columns = ["Defects in photo", "Photos"]
        fig = px.bar(counts, x="Defects in photo", y="Photos", color_discrete_sequence=["#1e293b"])
        fig.update_xaxes(dtick=1)
        st.plotly_chart(style_fig(fig, 320, legend=False), config=PLOT_CFG)
        st.markdown(
            f"Most photos contain one to three defects, and the largest number in one photo is "
            f"{int(splits['n_boxes'].max())}. A detector therefore has to find every defect in a photo, "
            "not just decide whether the photo shows a faulty surface."
        )
with tab3:
    if (FIGURES / "samples_with_boxes.png").exists():
        st.image(str(FIGURES / "samples_with_boxes.png"), width=640)
    st.markdown("<p class='small-note'>Three training photos per defect type with their expert-drawn boxes.</p>",
                unsafe_allow_html=True)

# ---------------------------------------------------------------- downloads
st.markdown("## Downloads")
d1, d2, _ = st.columns([1, 1, 2])
if splits is not None:
    d1.download_button("Split assignment (CSV)", splits.to_csv(index=False), "splits.csv", "text/csv",
                       width="stretch")
if (FIGURES / "prep_report.json").exists():
    d2.download_button("Preparation report (JSON)", (FIGURES / "prep_report.json").read_text(),
                       "prep_report.json", "application/json", width="stretch")

st.markdown("#### Dataset citation")
st.markdown(
    "<p class='small-note'>K. Song and Y. Yan, “A noise robust method based on completed local binary patterns "
    "for hot-rolled steel strip surface defects,” <i>Applied Surface Science</i>, 2013.<br>"
    "Y. He, K. Song, Q. Meng and Y. Yan, “An end-to-end steel surface defect detection approach via fusing "
    "multiple hierarchical features,” <i>IEEE Transactions on Instrumentation and Measurement</i>, 2020.</p>",
    unsafe_allow_html=True,
)

page_footer()

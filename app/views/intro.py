import streamlit as st
from PIL import Image

from common import (CLASS_INFO, CLASSES, PROGRAM, SAMPLES, TEAM, draw_boxes, full_data_mean, load_results,
                    page_footer, page_header, pct, read_gt)

page_header(
    "Detecting surface defects in steel with neural networks",
    "We trained two neural networks to find and classify defects in photos of hot-rolled steel, "
    "and compared how accurately and how quickly they do it.",
)
st.markdown(f"<p class='byline'>{' and '.join(TEAM)} · {PROGRAM}</p>", unsafe_allow_html=True)

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown(
        """
### The problem

Steel sheet is produced by passing hot metal through heavy rollers at several metres per second.
Along the way, small flaws can form on the surface: fine cracks, scratches, trapped slag, or oxide
pressed into the metal. If they go unnoticed, the steel may be rejected by the customer or fail
later in use.

Inspecting the strip by eye at these speeds is slow and tiring, so many mills now photograph the
surface continuously and let software flag defects. This project covers the core of such a system:
given a photo of the surface, find every defect, draw a box around it and name its type.
This task is called *object detection*.

### Two neural networks

We compared two detectors that look at an image in different ways.

**YOLOv8** is a convolutional neural network. It scans the image with many small learned filters,
building up from edges and textures to whole defects. It is the established choice when speed matters.

**RT-DETR** adds a transformer, the architecture behind today's large language models. Its attention
mechanism lets every part of the image be compared with every other part, which gives it a more
global view.

Both networks were trained on the same photos with the same settings, so any difference in the
results comes from the networks themselves.
"""
    )
with right:
    st.markdown("### Questions we set out to answer")
    for title, text in [
        ("Accuracy", "Which network finds more defects and labels them correctly?"),
        ("Small defects", "Does the transformer miss small defects, as is often claimed?"),
        ("Speed", "Is the more accurate network fast enough for a production line?"),
        ("Learning", "How do they cope with only 1,260 training photos?"),
    ]:
        with st.container(border=True):
            st.markdown(f"**{title}**  \n{text}")

    summary = load_results()[0]
    if summary is not None and len(summary) >= 2:
        h = full_data_mean(summary).sort_values("mAP50_95", ascending=False)
        a, b = h.iloc[0], h.iloc[1]
        faster = h.sort_values("latency_ms_bs1").iloc[0]
        slower = h.sort_values("latency_ms_bs1").iloc[-1]
        st.markdown(
            f"**In short:** {a['name']} was more accurate ({pct(a['mAP50_95'])} vs {pct(b['mAP50_95'])} "
            f"mAP) and {faster['name']} was {slower['latency_ms_bs1'] / faster['latency_ms_bs1']:.1f} times "
            "as fast. The details are on the Results page."
        )

st.markdown("### The six defect types")
st.markdown("<p class='small-note'>Examples from the dataset: 200 × 200 pixel greyscale photos. "
            "The boxes were drawn by human experts.</p>", unsafe_allow_html=True)

cols = st.columns(3, gap="medium")
for i, cls in enumerate(CLASSES):
    name, desc = CLASS_INFO[cls]
    imgs = sorted(SAMPLES.glob(f"{cls}_*.jpg")) if SAMPLES.exists() else []
    with cols[i % 3]:
        with st.container(border=True):
            if imgs:
                gt = [(c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                      for c, cx, cy, w, h in read_gt(imgs[0].with_suffix(".txt"))]
                st.image(draw_boxes(Image.open(imgs[0]), gt, scale=2), width="stretch")
            st.markdown(f"**{name}**  \n{desc}")

st.markdown("### On this site")
links = [
    ("views/data.py", "Data & Prep", "The dataset and how we prepared it."),
    ("views/models.py", "Analysis", "How the two networks work and how we trained them."),
    ("views/results.py", "Results", "Accuracy, speed and the mistakes each network makes."),
    ("views/demo.py", "Try It", "Run both networks on test photos, your own image or a video."),
]
for row in (links[:2], links[2:]):
    cols = st.columns(2, gap="medium")
    for col, (page, label, text) in zip(cols, row):
        with col.container(border=True):
            st.page_link(page, label=f"**{label}**")
            st.markdown(f"<p class='small-note' style='margin:-0.5rem 0 0.3rem 0.6rem'>{text}</p>",
                        unsafe_allow_html=True)

page_footer()

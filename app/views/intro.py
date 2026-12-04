import streamlit as st
from PIL import Image

from common import (CLASS_INFO, CLASSES, FIG_ASSETS, PROGRAM, SAMPLES, TEAM, draw_boxes, full_data_mean, load_results,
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

Steel sheet is made by passing hot metal through heavy rollers at several metres per second. Along
the way, small flaws can form on the surface: fine cracks, scratches, trapped slag, or oxide pressed
into the metal. Most are only a few millimetres across, but they matter. A flawed sheet can be
rejected by the customer, and a crack that goes unnoticed can weaken a car body or a pipe years later.

Checking the surface by eye is slow and tiring at these speeds, and even a careful inspector misses
things after hours at the line. Many steel mills therefore mount cameras above the line that
photograph the surface continuously. The hard part is the software that looks at those photos and
decides, in a fraction of a second, whether something is wrong.

This project builds the core of that software. Given a photo of the steel surface, it has to find
every defect, draw a box around it and say what type of defect it is. The program that does this is
a neural network: instead of being told what a scratch looks like, it learns by studying hundreds of
photos in which experts have already marked the defects.

### Two neural networks

There are two main families of neural networks for this kind of task, and we trained one of each.
**YOLOv8** studies a photo the way you might read a map with a magnifying glass, looking at small
regions first and gradually piecing together the bigger picture. It is the well-established choice
in factories because it is fast.

**RT-DETR** is newer. It uses a *transformer*, the same kind of network behind today's chatbots,
which can relate every part of the photo to every other part at once. Transformers have taken over
many areas of artificial intelligence, so a natural question is whether they also do better here.

To make the comparison fair, both networks learned from exactly the same photos, with the same
settings and the same amount of training, and were tested on photos neither had seen before. Any
difference in the results therefore comes from the networks themselves.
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

fig_path = FIG_ASSETS / "compare_scratches_239.png"
if fig_path.exists():
    st.markdown("### What the networks do")
    st.image(str(fig_path), width="stretch")
    st.markdown(
        "<p class='small-note'>A test photo of a scratched surface. Left: the boxes drawn by a human expert. "
        "Middle and right: the boxes drawn by our two networks, with how confident each one is (0 to 1). "
        "Both networks also marked a faint scratch near the top that the expert left out.</p>",
        unsafe_allow_html=True,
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
                st.image(draw_boxes(Image.open(imgs[0]), gt, scale=2), width="content")
            st.markdown(f"**{name}**  \n{desc}")

st.markdown("### On this site")
links = [
    ("views/data.py", "Data", "The dataset and how we prepared it."),
    ("views/models.py", "Models", "How the two networks work and how we trained them."),
    ("views/results.py", "Results", "Accuracy, speed and the mistakes each network makes."),
    ("views/conclusions.py", "Conclusions", "What we found and what it means in practice."),
    ("views/demo.py", "Try It", "Run both networks on test photos, your own image or a video."),
]
for row in (links[:3], links[3:]):
    cols = st.columns(3, gap="medium")
    for col, (page, label, text) in zip(cols, row):
        with col.container(border=True):
            st.page_link(page, label=f"**{label}**")
            st.markdown(f"<p class='small-note' style='margin:-0.5rem 0 0.3rem 0.6rem'>{text}</p>",
                        unsafe_allow_html=True)

page_footer()

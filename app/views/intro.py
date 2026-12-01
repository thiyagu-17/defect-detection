import streamlit as st
from PIL import Image

from common import CLASS_INFO, CLASSES, REPO_URL, SAMPLES, draw_boxes, page_header, read_gt

page_header(
    "Finding defects in steel with AI",
    "Can a computer spot scratches, cracks and stains on steel as reliably as a trained inspector? "
    "And which kind of AI does it best?",
)

left, right = st.columns([3, 2], gap="large")
with left:
    st.markdown(
        """
### Why this matters
Steel sheet is made by squeezing hot metal between heavy rollers, at speeds of several metres
per second. Along the way, small flaws can appear on the surface: cracks, scratches, trapped
dirt, or flakes of oxide pressed into the metal. A flawed sheet that reaches a customer may be
rejected, or worse, fail later inside a car, a fridge or a building.

Factories have traditionally relied on **people watching the line** to catch these flaws.
That is tiring, hard to do consistently over a long shift, and simply too slow for a modern
mill. Many plants now point **cameras** at the steel and let **software** flag suspicious spots.

### What this project does
We teach a computer to look at a photo of a steel surface and **draw a box around every
defect it finds**, labelling each box with the kind of defect. This task is called
*object detection*.

We build the detector in two different ways and compare them fairly:

- **YOLO**, a well-established and very fast approach that scans the image in small
  neighbourhoods (a *convolutional neural network*, or CNN).
- **RT-DETR**, a newer approach based on *transformers*, the same family of technology behind
  modern chatbots, which can relate every part of the image to every other part.

Both are trained on exactly the same photos with the same settings, so any difference in the
results comes from how they "look" at the image.
"""
    )
with right:
    st.markdown("### The questions we ask")
    for q in [
        ("Accuracy", "Which approach finds more defects, and labels them correctly?"),
        ("Small flaws", "Does one of them miss small defects more often?"),
        ("Data hunger", "Which one copes better when we have fewer example photos?"),
        ("Speed", "Is the more accurate one fast enough to keep up with a production line?"),
    ]:
        with st.container(border=True):
            st.markdown(f"**{q[0]}**  \n{q[1]}")

st.divider()
st.markdown("### Six kinds of defect")
st.caption("Real examples from the dataset, 200 × 200 pixel greyscale photos of hot-rolled steel. "
           "Boxes show where a human expert marked the defect.")

cols = st.columns(3)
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

st.divider()
st.markdown("### Explore the site")
c1, c2, c3, c4 = st.columns(4)
c1.page_link("views/data.py", label="The data", icon=":material/dataset:")
c2.page_link("views/models.py", label="How the models work", icon=":material/account_tree:")
c3.page_link("views/results.py", label="Results", icon=":material/leaderboard:")
c4.page_link("views/demo.py", label="Try it yourself", icon=":material/photo_camera:")
if REPO_URL:
    st.caption(f"Source code, trained models and results: [GitHub repository]({REPO_URL})")

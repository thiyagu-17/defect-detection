import io

import streamlit as st
from PIL import Image

from common import (SAMPLES, available_models, class_label, color_map, draw_boxes, load_model, model_family,
                    page_header, pretty_model, read_gt)

page_header(
    "Try it yourself",
    "Pick a test photo (or upload your own) and watch both models look for defects.",
)

models = available_models()
if not models:
    st.info("The trained models have not been published yet. Once training is finished this page "
            "will run them live.", icon=":material/hourglass_top:")
    st.stop()


@st.cache_data(show_spinner=False, max_entries=200)
def predict(model_path: str, img_bytes: bytes, conf: float):
    """Returns ([(class, x1, y1, x2, y2, conf)], inference_ms). Cached per model/photo/threshold."""
    model = load_model(model_path)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    r = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
    boxes = [(r.names[int(c)], *xyxy, float(p))
             for xyxy, c, p in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return boxes, r.speed["inference"]


# ---------------------------------------------------------------- inputs
c1, c2, c3 = st.columns([2, 2, 3], gap="large")
with c1:
    source = st.segmented_control("Photo", ["Test photo", "Upload"], default="Test photo")
with c2:
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.25, 0.05,
                     help="Boxes the model is less sure about than this are hidden. Lower = more boxes, "
                          "including more false alarms.")
with c3:
    names = {str(p): pretty_model(p.stem) for p in models}
    default = [p for p in names][:3]
    chosen = st.multiselect("Models", list(names), default=default, format_func=names.get, max_selections=3)

img_bytes, gt, caption = None, None, ""
if source == "Upload":
    up = st.file_uploader("Steel surface photo", type=["jpg", "jpeg", "png", "bmp"])
    st.caption("The models were trained only on 200 × 200 greyscale photos of hot-rolled steel. "
               "On other kinds of pictures their output is meaningless. Uploaded photos are not stored.")
    if up:
        img_bytes = up.getvalue()
else:
    samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not samples:
        st.warning("No sample photos found.")
        st.stop()

    def sample_label(p):
        cls, num = p.stem.rsplit("_", 1)
        return f"{class_label(cls)} (photo {num})"

    pick = st.selectbox("Test photo", samples, format_func=sample_label)
    img_bytes = pick.read_bytes()
    gt = [(c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2) for c, cx, cy, w, h in read_gt(pick.with_suffix(".txt"))]
    caption = "These photos come from the test set: neither model saw them during training."

if not img_bytes or not chosen:
    st.stop()

image = Image.open(io.BytesIO(img_bytes))

# ---------------------------------------------------------------- outputs
panels = (1 if gt is not None else 0) + len(chosen)
cols = st.columns(panels)
i = 0
if gt is not None:
    with cols[0]:
        st.markdown("**Expert's answer**")
        st.image(draw_boxes(image, gt), width="stretch")
        st.caption(f"{len(gt)} defect{'s' if len(gt) != 1 else ''} marked")
    i = 1

cmap = color_map([names[m] for m in chosen])
for m in chosen:
    with cols[i]:
        st.markdown(f"<b style='color:{cmap[names[m]]}'>{names[m]}</b> "
                    f"<span style='opacity:.7'>({model_family(names[m])})</span>",
                    unsafe_allow_html=True)
        with st.spinner("Looking for defects..."):
            boxes, ms = predict(m, img_bytes, conf)
        st.image(draw_boxes(image, boxes), width="stretch")
        st.caption(f"{len(boxes)} defect{'s' if len(boxes) != 1 else ''} found in {ms:.0f} ms")
        if boxes:
            st.dataframe(
                [{"defect": class_label(b[0]), "confidence": round(b[5], 2)} for b in boxes],
                hide_index=True, width="stretch",
            )
    i += 1

if caption:
    st.caption(caption)
st.caption("Speed here is measured on the shared web server's CPU and is much slower than on the GPU "
           "used for the Results page.")

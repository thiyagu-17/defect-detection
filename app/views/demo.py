import hashlib
import io
import json

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

from common import (APP_DIR, FAMILY_COLORS, PLOT_CFG, SAMPLES, available_models, best_conf, class_label,
                    draw_boxes, load_model, model_family, page_footer, page_header, pretty_model, read_gt,
                    style_fig)

VIDEOS = APP_DIR / "assets" / "videos"
MAX_FRAMES = 150  # uploaded videos are evenly sub-sampled to this many frames (CPU time on the server)

page_header(
    "Try It",
    "Run the trained networks yourself, on a single photo or on a video of a moving steel strip.",
)

models = available_models()
if not models:
    st.info("The trained models will be available here once they are added to the repository.")
    page_footer()
    st.stop()
by_name = {p.stem: p for p in models}


@st.cache_resource(show_spinner=False)
def engine_error():
    """Check once per server process that the detection library loads.

    On Linux, Ultralytics imports OpenCV, which needs system libraries (see packages.txt). If they are
    missing, the page degrades gracefully instead of showing a traceback.
    """
    try:
        import ultralytics  # noqa: F401
        return None
    except Exception as e:  # ImportError / OSError from a missing shared library
        print(f"[try-it] detection library unavailable: {type(e).__name__}: {e}", flush=True)  # -> server logs
        return f"{type(e).__name__}: {e}"


UNAVAILABLE = ("Live detection is temporarily unavailable on this server, so the networks cannot run here right "
               "now. The pre-computed production line video below still works, and all scores are on the "
               "Results page.")


def threshold_for(name: str) -> float:
    return round(best_conf(name), 2)


@st.cache_data(show_spinner=False, max_entries=200)
def predict(model_path: str, img_bytes: bytes, conf: float):
    """Returns ([(class, x1, y1, x2, y2, conf)], inference_ms). Cached per model, photo and threshold."""
    model = load_model(model_path)
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    r = model.predict(img, imgsz=640, conf=conf, verbose=False)[0]
    boxes = [(r.names[int(c)], *xyxy, float(p))
             for xyxy, c, p in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
    return boxes, r.speed["inference"]


def name_html(name: str) -> str:
    return (f"<b style='color:{FAMILY_COLORS[model_family(name)]}'>{pretty_model(name)}</b>")


# ================================================================ photo
def photo_section():
    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        source = st.radio("Photo", ["Test photo", "Upload your own"], horizontal=True, key="ph_source")
    with c2:
        chosen = st.multiselect("Networks", list(by_name), default=list(by_name)[:3], format_func=pretty_model,
                                max_selections=3, key="ph_models")
    c3, c4 = st.columns([2, 3], gap="large")
    with c3:
        mode = st.radio("Confidence threshold", ["Each network's best", "Same for all"], horizontal=True,
                        key="ph_mode",
                        help="Boxes below the threshold are hidden. The networks score confidence on different "
                             "scales, so by default each one uses the threshold that worked best on the test set.")
    with c4:
        if mode == "Same for all":
            shared = st.slider("Threshold", 0.05, 0.95, 0.40, 0.05, key="ph_shared")
        else:
            shared = None
            st.markdown("<p class='small-note' style='margin-top:2rem'>Best thresholds: "
                        + ", ".join(f"{pretty_model(n)} {threshold_for(n):.2f}" for n in by_name) + "</p>",
                        unsafe_allow_html=True)

    gt = None
    if source == "Upload your own":
        up = st.file_uploader("Steel surface photo", type=["jpg", "jpeg", "png", "bmp"], key="ph_upload")
        st.markdown("<p class='small-note'>The networks were trained only on 200 × 200 greyscale close-ups of "
                    "hot-rolled steel. On other kinds of image the results are not meaningful. "
                    "Uploaded photos are processed in memory and not stored.</p>", unsafe_allow_html=True)
        if not up:
            return
        img_bytes = up.getvalue()
    else:
        samples = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
        if not samples:
            st.warning("No sample photos found.")
            return

        def label(p):
            cls, num = p.stem.rsplit("_", 1)
            return f"{class_label(cls)}, photo {num}"

        pick = st.selectbox("Test photo", samples, format_func=label, key="ph_pick")
        img_bytes = pick.read_bytes()
        gt = [(c, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
              for c, cx, cy, w, h in read_gt(pick.with_suffix(".txt"))]

    if not chosen:
        st.info("Select at least one network.")
        return

    if engine_error():
        st.warning(UNAVAILABLE)
        if gt is not None:
            col, _ = st.columns([1, 2])
            with col:
                st.markdown("**Expert's boxes**")
                st.image(draw_boxes(Image.open(io.BytesIO(img_bytes)), gt), width="stretch")
        return

    image = Image.open(io.BytesIO(img_bytes))
    cols = st.columns((1 if gt is not None else 0) + len(chosen), gap="medium")
    i = 0
    if gt is not None:
        with cols[0]:
            st.markdown("**Expert's boxes**")
            st.image(draw_boxes(image, gt), width="stretch")
            st.markdown(f"<p class='small-note'>{len(gt)} defect{'s' if len(gt) != 1 else ''} marked</p>",
                        unsafe_allow_html=True)
        i = 1
    for name in chosen:
        conf = shared if shared is not None else threshold_for(name)
        with cols[i]:
            st.markdown(f"{name_html(name)} <span class='small-note'>threshold {conf:.2f}</span>",
                        unsafe_allow_html=True)
            with st.spinner("Detecting..."):
                boxes, ms = predict(str(by_name[name]), img_bytes, conf)
            st.image(draw_boxes(image, boxes), width="stretch")
            st.markdown(f"<p class='small-note'>{len(boxes)} defect{'s' if len(boxes) != 1 else ''} found "
                        f"in {ms:.0f} ms</p>", unsafe_allow_html=True)
            if boxes:
                st.dataframe(pd.DataFrame([{"Defect": class_label(b[0]), "Confidence": round(b[5], 2)}
                                           for b in boxes]), hide_index=True, width="stretch")
        i += 1

    notes = []
    if gt is not None:
        notes.append("This photo is from the test set, so neither network saw it during training.")
    notes.append("Times are measured on this web server's CPU and are much slower than the GPU timings on the "
                 "Results page.")
    st.markdown(f"<p class='small-note'>{' '.join(notes)}</p>", unsafe_allow_html=True)


# ================================================================ video
def video_section():
    c1, c2, c3 = st.columns([3, 2, 3], gap="large")
    with c1:
        source = st.radio("Video", ["Production line simulation", "Upload your own"], horizontal=True,
                          key="v_source")
    with c2:
        name = st.selectbox("Network", list(by_name), format_func=pretty_model, key="v_model")
    with c3:
        default = threshold_for(name)
        conf = st.slider("Confidence threshold", 0.05, 0.95, default, 0.01, key=f"v_conf_{name}",
                         help=f"Starts at this network's best threshold ({default:.2f}).")
    model_path = by_name[name]

    meta = None
    if source == "Production line simulation":
        meta = json.loads((VIDEOS / "production_line.json").read_text())
        video_bytes = (VIDEOS / "production_line.mp4").read_bytes()
        st.markdown(
            f"We built this clip to imitate an inspection camera above a moving steel strip. It is made from "
            f"{len(meta['photos'])} test photos that neither network saw during training, joined into one long "
            f"strip that scrolls past the camera. It contains **{meta['true_total']} real defects**, marked by "
            "experts."
        )
    else:
        up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv", "webm"], key="v_upload")
        st.markdown(
            "<p class='small-note'>The networks were trained only on 200 × 200 greyscale close-ups of hot-rolled "
            f"steel, so results on other footage are not meaningful. Long videos are reduced to {MAX_FRAMES} evenly "
            "spaced frames. Uploaded videos are processed in memory and not stored.</p>", unsafe_allow_html=True)
        if not up:
            return
        video_bytes = up.getvalue()

    pre = VIDEOS / f"production_line__{name}.mp4"
    pre_stats = pre.with_suffix(".json")
    use_pre = meta is not None and pre.exists() and pre_stats.exists() and \
        round(json.loads(pre_stats.read_text())["conf"], 2) == round(conf, 2)

    key = (name, hashlib.md5(video_bytes).hexdigest(), round(conf, 3))
    result = st.session_state.get("video_result")
    if result is not None and result["key"] != key:
        result = None

    if use_pre:
        result = {"key": key, "video": pre.read_bytes(), "stats": json.loads(pre_stats.read_text())}
    elif result is None and engine_error():
        st.warning(UNAVAILABLE)
        return
    elif result is None:
        slot = st.empty()
        with slot.container():
            st.markdown("<p class='small-note'>Processing runs the network on every frame on the web server's "
                        "CPU, which takes roughly 0.3 to 1 second per frame.</p>", unsafe_allow_html=True)
            clicked = st.button("Run detection", type="primary", key="v_run")
        if not clicked:
            return
        slot.empty()
        from video_utils import detect_video, encode_mp4, read_video

        frames, fps, stride, total = read_video(video_bytes, MAX_FRAMES)
        if not frames:
            st.error("No frames could be read from this video.")
            return
        bar = st.progress(0.0, text="Starting...")
        preview = st.empty()

        def on_frame(i, img):
            bar.progress((i + 1) / len(frames), text=f"Frame {i + 1} of {len(frames)}")
            if i % 5 == 0:
                preview.image(img, width=360)

        annotated, stats = detect_video(str(model_path), frames, conf, on_frame=on_frame)
        stats.update({"stride": stride, "total_frames": total})
        result = {"key": key, "video": encode_mp4(annotated, fps), "stats": stats}
        st.session_state["video_result"] = result
        bar.empty()
        preview.empty()

    stats = result["stats"]
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Input**")
        st.video(video_bytes)
    with right:
        st.markdown(f"{name_html(name)} <span class='small-note'>threshold {stats['conf']:.2f}</span>",
                    unsafe_allow_html=True)
        st.video(result["video"])
    st.markdown("<p class='small-note'>Each box shows a track number, the defect type and the confidence. "
                "The same track number on consecutive frames means the defect was recognised as the same "
                "physical defect, so it is counted once.</p>", unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Frames analysed", stats["frames"], border=True,
              help=(f"Every {stats['stride']}th frame of {stats['total_frames']}."
                    if stats.get("stride", 1) > 1 else None))
    diff = stats["unique_total"] - meta["true_total"] if meta else 0
    m2.metric("Defects counted", stats["unique_total"], border=True,
              delta=f"{diff:+d} vs {meta['true_total']} real" if meta and diff else None, delta_color="off",
              help=f"The clip contains {meta['true_total']} real defects." if meta else None)
    if stats.get("ms_per_frame"):
        m3.metric("Time per frame", f"{stats['ms_per_frame']:.0f} ms", border=True,
                  help="Measured on a CPU, not on the GPU used for the Results page.")

    c1, c2 = st.columns([2, 3], gap="large")
    with c1:
        df = pd.DataFrame([{"Defect": class_label(c), "Counted": n} for c, n in stats["unique_defects"].items()],
                          columns=["Defect", "Counted"])
        if meta:
            truth = pd.DataFrame([{"Defect": class_label(c), "Real": n} for c, n in meta["true_defects"].items()])
            df = truth.merge(df, on="Defect", how="outer").fillna(0).astype({"Real": int, "Counted": int})
        st.markdown("**Defects by type**")
        st.dataframe(df.sort_values("Defect"), hide_index=True, width="stretch")
    with c2:
        per = pd.DataFrame({"Frame": range(1, len(stats["detections_per_frame"]) + 1),
                            "Boxes": stats["detections_per_frame"]})
        fig = px.area(per, x="Frame", y="Boxes", labels={"Boxes": "Boxes in frame"},
                      color_discrete_sequence=[FAMILY_COLORS[model_family(name)]])
        st.markdown("**Boxes per frame**")
        st.plotly_chart(style_fig(fig, 250, legend=False), config=PLOT_CFG)

    with st.expander("How the video analysis works"):
        st.markdown(
            """
1. The video is split into individual frames.
2. Every frame goes through the same trained network as a single photo. Nothing was retrained for video.
3. A tracker (ByteTrack) links boxes in consecutive frames by position and overlap, so a defect moving
   through the view keeps one track number and is counted once.
4. The frames are drawn with their boxes and joined back into a video.

The count can differ from the real number: a defect cut in two where two photos meet, or a large
area detected as two boxes, gets two tracks, and a missed defect gets none.
"""
        )


tab_photo, tab_video = st.tabs(["Photo", "Video"])
with tab_photo:
    photo_section()
with tab_video:
    video_section()

page_footer()

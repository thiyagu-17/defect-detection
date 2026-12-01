import hashlib
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from common import APP_DIR, available_models, best_conf, class_label, page_header, pretty_model

VIDEOS = APP_DIR / "assets" / "videos"
MAX_FRAMES = 150  # uploaded videos are evenly sub-sampled to this many frames (CPU time on the web server)

page_header(
    "Video",
    "The same trained models, applied frame by frame to a moving steel strip. No retraining: "
    "a video is just a sequence of photos.",
)

models = available_models()
if not models:
    st.info("The trained models have not been published yet.", icon=":material/hourglass_top:")
    st.stop()

# ---------------------------------------------------------------- inputs
c1, c2, c3 = st.columns([3, 2, 3], gap="large")
with c1:
    source = st.radio("Video", ["Production line (built in)", "Upload a video"], horizontal=True)
with c2:
    by_name = {p.stem: p for p in models}
    model_path = by_name[st.selectbox("Model", list(by_name), format_func=pretty_model)]
with c3:
    default_conf = round(best_conf(model_path.stem), 2)
    conf = st.slider("Confidence threshold", 0.05, 0.95, default_conf, 0.01, key=f"vconf_{model_path.stem}",
                     help=f"Starts at this model's best threshold ({default_conf:.2f}), measured on the test set. "
                          "The two models score confidence on different scales, so one shared value would be unfair.")

builtin = source == "Production line (built in)"
meta = None
if builtin:
    meta = json.loads((VIDEOS / "production_line.json").read_text())
    video_bytes = (VIDEOS / "production_line.mp4").read_bytes()
    st.caption(
        f"A simulated inspection camera over a moving steel strip, built from {len(meta['photos'])} **test** photos "
        f"that neither model saw during training. It contains **{meta['true_total']} real defects** marked by experts. "
        "The strip moves top to bottom, along the rolling direction."
    )
else:
    up = st.file_uploader("Video file", type=["mp4", "mov", "avi", "mkv", "webm"])
    st.caption(
        "The models only learned 200 × 200 greyscale close-ups of hot-rolled steel (NEU-DET). On other footage, "
        f"such as phone videos or other materials, the output is meaningless. Long videos are sampled down to "
        f"{MAX_FRAMES} evenly spaced frames. Uploaded videos are processed in memory and not stored."
    )
    if not up:
        st.stop()
    video_bytes = up.getvalue()

# ---------------------------------------------------------------- run or load
precomputed = VIDEOS / f"production_line__{model_path.stem}.mp4"
stats_file = precomputed.with_suffix(".json")
use_precomputed = builtin and precomputed.exists() and stats_file.exists() and \
    round(json.loads(stats_file.read_text())["conf"], 2) == round(conf, 2)

key = (model_path.stem, hashlib.md5(video_bytes).hexdigest(), round(conf, 3))
result = st.session_state.get("video_result")
if result is not None and result["key"] != key:
    result = None

if use_precomputed:
    result = {"key": key, "video": precomputed.read_bytes(), "stats": json.loads(stats_file.read_text())}
elif result is None:
    slot = st.empty()
    with slot.container():
        st.info("Running a model on every frame takes a while on the web server's CPU "
                "(roughly 0.3–1 s per frame, RT-DETR being the slower).", icon=":material/schedule:")
        clicked = st.button("Run detection", type="primary", icon=":material/play_arrow:")
    if clicked:
        slot.empty()
        from video_utils import detect_video, encode_mp4, read_video

        frames, fps, stride, total = read_video(video_bytes, MAX_FRAMES)
        if not frames:
            st.error("Could not read any frames from this video.")
            st.stop()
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
    else:
        st.stop()

# ---------------------------------------------------------------- show
stats = result["stats"]
left, right = st.columns(2, gap="large")
with left:
    st.markdown("**Input**")
    st.video(video_bytes)
with right:
    st.markdown(f"**{pretty_model(model_path.stem)} detections** (threshold {stats['conf']:.2f})")
    st.video(result["video"])
    st.caption("Each box shows a track number, the defect type and the confidence. The same number on "
               "consecutive frames means the tracker recognised it as the same physical defect.")

m1, m2, m3 = st.columns(3)
m1.metric("Frames analysed", stats["frames"], border=True,
          help=None if not stats.get("stride", 1) > 1 else f"Every {stats['stride']}th frame of {stats['total_frames']}.")
m2.metric("Unique defects tracked", stats["unique_total"], border=True,
          delta=(f"{stats['unique_total'] - meta['true_total']:+d} vs {meta['true_total']} real")
          if meta else None, delta_color="off")
if stats.get("ms_per_frame"):
    m3.metric("Inference per frame", f"{stats['ms_per_frame']:.0f} ms", border=True,
              help="Measured on a CPU, not the GPU used for the Results page." if use_precomputed else
                   "Measured on this web server's CPU, not the GPU used for the Results page.")

c1, c2 = st.columns([2, 3], gap="large")
with c1:
    rows = [{"defect": class_label(c), "tracked": n} for c, n in stats["unique_defects"].items()]
    df = pd.DataFrame(rows, columns=["defect", "tracked"])
    if meta:
        truth = pd.DataFrame([{"defect": class_label(c), "real": n} for c, n in meta["true_defects"].items()])
        df = truth.merge(df, on="defect", how="outer").fillna(0).astype({"real": int, "tracked": int})
    st.markdown("**Defects counted**")
    st.dataframe(df.sort_values("defect"), hide_index=True, width="stretch")
with c2:
    per = pd.DataFrame({"frame": range(1, len(stats["detections_per_frame"]) + 1),
                        "boxes": stats["detections_per_frame"]})
    fig = px.area(per, x="frame", y="boxes", labels={"boxes": "boxes in frame"},
                  color_discrete_sequence=["#2563eb" if "yolo" in model_path.stem else "#ea580c"])
    fig.update_layout(height=260, margin=dict(t=10, b=10))
    st.markdown("**Boxes per frame**")
    st.plotly_chart(fig, config={"displayModeBar": False})

with st.expander("How this works", icon=":material/help:"):
    st.markdown(
        """
1. **Frames.** The video is split into individual frames (photos).
2. **Detection.** Every frame goes through the trained model exactly like a photo on the *Try It* page.
   Nothing was retrained for video.
3. **Tracking.** *ByteTrack* links boxes in consecutive frames by their position and overlap, so a defect
   moving through the view keeps one track number and is **counted once**.
4. **Output.** The frames are drawn with their boxes and re-assembled into a video.

**Why the count can differ from the real number:** a defect cut in two at the edge between two photos, or a
large patch detected as two boxes, gets two tracks; a missed defect gets none. Comparing each model's
count with the real number is a quick, intuitive check of its accuracy in a production-like setting.
"""
    )

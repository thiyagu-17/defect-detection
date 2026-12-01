"""Frame-by-frame defect detection on videos.

Shared by the Video page (app/views/video.py) and src/precompute_video_demo.py.
No retraining is involved: every frame goes through the same trained model as a single photo
on the Try It page. ByteTrack (built into Ultralytics) links boxes across frames by position, so
each physical defect gets one track ID and is counted once.
"""
import math
import os
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:  # works both inside the app (sys.path = app/) and from src/ scripts
    from common import CLASS_COLORS, class_label
except ImportError:  # pragma: no cover
    from app.common import CLASS_COLORS, class_label

DISPLAY_MIN, DISPLAY_MAX = 600, 720  # output video size (px, longest side)


def read_video(data: bytes, max_frames: int):
    """Decode a video into RGB frames, evenly sub-sampled to at most `max_frames`.

    Returns (frames, fps_of_returned_frames, stride, total_frames_in_file).
    """
    import cv2

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(data)
        path = f.name
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        stride = max(1, math.ceil(total / max_frames)) if total > 0 else 1
        frames, i = [], 0
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if i % stride == 0:
                frames.append(np.ascontiguousarray(frame[:, :, ::-1]))  # BGR -> RGB
            i += 1
        cap.release()
    finally:
        os.unlink(path)
    return frames, fps / stride, stride, total or i


def _display_size(w: int, h: int):
    """Upscale tiny frames (NEU-DET is 200 px) and downscale large ones; keep even dimensions."""
    s = max(w, h)
    k = DISPLAY_MIN / s if s < DISPLAY_MIN else (DISPLAY_MAX / s if s > DISPLAY_MAX else 1.0)
    return int(round(w * k / 2) * 2), int(round(h * k / 2) * 2)


def annotate(frame: np.ndarray, dets) -> np.ndarray:
    """Draw (class, x1, y1, x2, y2, conf, track_id) boxes (normalized coords) on an RGB frame."""
    h, w = frame.shape[:2]
    W, H = _display_size(w, h)
    img = Image.fromarray(frame).convert("RGB").resize((W, H), Image.BILINEAR)
    d = ImageDraw.Draw(img)
    for cls, x1, y1, x2, y2, conf, tid in dets:
        color = CLASS_COLORS.get(cls, (255, 255, 0))
        d.rectangle([x1 * W, y1 * H, x2 * W, y2 * H], outline=color, width=3)
        text = (f"#{tid} " if tid is not None else "") + f"{class_label(cls)} {conf:.2f}"
        ty = y1 * H - 14 if y1 * H > 14 else y1 * H + 3
        d.rectangle([x1 * W + 1, ty - 1, x1 * W + 5 + d.textlength(text), ty + 12], fill=color)
        d.text((x1 * W + 3, ty), text, fill=(255, 255, 255))
    return np.asarray(img)


def detect_video(weights: str, frames, conf: float, imgsz: int = 640, on_frame=None):
    """Run detection + ByteTrack over `frames`.

    A fresh model instance is loaded per video so tracker state is never shared between visitors.
    `on_frame(i, annotated_frame)` is called after each frame (for progress / live preview).
    Returns (annotated_frames, stats).
    """
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if "rtdetr" in Path(weights).stem.lower() else YOLO)(weights)
    out, per_frame, ms = [], [], []
    track_classes = defaultdict(Counter)
    id_map = {}  # ByteTrack's IDs come from a process-wide counter; renumber 1, 2, 3... per video
    t0 = time.perf_counter()
    for i, frame in enumerate(frames):
        r = model.track(frame[:, :, ::-1], persist=i > 0, conf=conf, imgsz=imgsz,  # Ultralytics wants BGR arrays
                        tracker="bytetrack.yaml", verbose=False)[0]
        b = r.boxes
        ids = ([id_map.setdefault(t, len(id_map) + 1) for t in b.id.int().tolist()]
               if b.id is not None else [None] * len(b))
        dets = [(r.names[int(c)], *xyxy, float(p), tid)
                for xyxy, c, p, tid in zip(b.xyxyn.tolist(), b.cls.tolist(), b.conf.tolist(), ids)]
        for cls, *_, tid in dets:
            if tid is not None:
                track_classes[tid][cls] += 1
        per_frame.append(len(dets))
        ms.append(r.speed["inference"])
        out.append(annotate(frame, dets))
        if on_frame:
            on_frame(i, out[-1])
    # a track's class = the class it was labelled most often
    unique = Counter(c.most_common(1)[0][0] for c in track_classes.values())
    stats = {
        "frames": len(frames),
        "conf": round(conf, 3),
        "ms_per_frame": round(float(np.mean(ms)), 1) if ms else None,
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "detections_per_frame": per_frame,
        "unique_defects": dict(unique),
        "unique_total": int(sum(unique.values())),
    }
    return out, stats


def encode_mp4(frames, fps: float) -> bytes:
    """Encode RGB frames as browser-playable H.264 MP4 (via the ffmpeg bundled with imageio-ffmpeg)."""
    import imageio_ffmpeg

    h, w = frames[0].shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        path = f.name
    try:
        writer = imageio_ffmpeg.write_frames(
            path, (w, h), fps=max(1.0, float(fps)), codec="libx264", pix_fmt_out="yuv420p",
            macro_block_size=2, quality=7, output_params=["-movflags", "+faststart"])
        writer.send(None)
        for fr in frames:
            writer.send(np.ascontiguousarray(fr, dtype=np.uint8))
        writer.close()
        return Path(path).read_bytes()
    finally:
        os.unlink(path)

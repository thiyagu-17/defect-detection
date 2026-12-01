"""Entry point of the public site.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud -> main file path: app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `common` importable from views

st.set_page_config(
    page_title="Steel Defect Detection: YOLO vs RT-DETR",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)

VIEWS = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(VIEWS / "intro.py", title="Introduction", icon=":material/home:", default=True),
    st.Page(VIEWS / "data.py", title="Data & Prep", icon=":material/dataset:", url_path="data"),
    st.Page(VIEWS / "models.py", title="Analysis: Models", icon=":material/account_tree:", url_path="models"),
    st.Page(VIEWS / "results.py", title="Results", icon=":material/leaderboard:", url_path="results"),
    st.Page(VIEWS / "demo.py", title="Try It", icon=":material/photo_camera:", url_path="demo"),
    st.Page(VIEWS / "video.py", title="Video", icon=":material/movie:", url_path="video"),
    st.Page(VIEWS / "conclusions.py", title="Conclusions", icon=":material/flag:", url_path="conclusions"),
]
st.navigation(pages, position="top").run()

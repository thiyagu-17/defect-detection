"""Entry point of the site.

Run locally:   streamlit run app/streamlit_app.py
Deploy:        Streamlit Community Cloud, main file path app/streamlit_app.py
"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))  # make `common` importable from views

st.set_page_config(
    page_title="Steel Defect Detection | YOLOv8 vs RT-DETR",
    page_icon=":material/precision_manufacturing:",
    layout="wide",
)

st.markdown(
    """
<style>
.block-container {max-width: 1180px; padding-top: 3.5rem; padding-bottom: 2rem;}
h1 {font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.2rem;}
h2 {font-weight: 650; letter-spacing: -0.01em; margin-top: 2.2rem;}
h3 {font-weight: 600;}
p.lede {font-size: 1.12rem; color: #475569; max-width: 52rem; margin-bottom: 1.6rem;}
p.byline {font-size: 0.92rem; font-weight: 500; color: #334155; margin: -0.9rem 0 1.8rem 0;}
.small-note {color: #64748b; font-size: 0.88rem;}
.site-footer {margin-top: 3.5rem; padding-top: 1rem; border-top: 1px solid #e2e8f0;
              color: #64748b; font-size: 0.85rem;}
.site-footer a {color: #64748b;}
[data-testid="stMetricValue"] {font-weight: 650;}
table {font-size: 0.95rem;}
[data-testid="stMarkdownContainer"] table th, [data-testid="stMarkdownContainer"] table td {white-space: nowrap;}
[data-testid="stMarkdownContainer"] table td:nth-child(2):not(:last-child) {white-space: normal;}
</style>
""",
    unsafe_allow_html=True,
)

VIEWS = Path(__file__).resolve().parent / "views"
pages = [
    st.Page(VIEWS / "intro.py", title="Introduction", default=True),
    st.Page(VIEWS / "data.py", title="Data & Prep", url_path="data"),
    st.Page(VIEWS / "models.py", title="Analysis", url_path="analysis"),
    st.Page(VIEWS / "results.py", title="Results", url_path="results"),
    st.Page(VIEWS / "demo.py", title="Try It", url_path="try-it"),
    st.Page(VIEWS / "conclusions.py", title="Conclusions", url_path="conclusions"),
]
st.navigation(pages, position="top").run()

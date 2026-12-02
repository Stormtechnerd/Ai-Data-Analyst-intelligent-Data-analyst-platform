"""AI Data Analyst — entry point.

Run locally with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

from components.sidebar import render_brand, render_status
from utils.config import APP_NAME, ASSETS_DIR
from utils.state import init_state
from views import assistant, cleaning, dashboard, eda, export, insights, sales, upload, visualizations

st.set_page_config(page_title=APP_NAME, page_icon=str(ASSETS_DIR / "icon.svg"), layout="wide", initial_sidebar_state="expanded")


@st.cache_data(show_spinner=False)
def _load_css() -> str:
    return (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")


st.markdown(f"<style>{_load_css()}</style>", unsafe_allow_html=True)
init_state()
render_brand()

pages = {
    "Overview": [
        st.Page(dashboard.render, title="Dashboard", icon=":material/space_dashboard:", url_path="dashboard",
                default=True),
    ],
    "Data": [
        st.Page(upload.render, title="Upload Dataset", icon=":material/upload_file:", url_path="upload"),
        st.Page(cleaning.render, title="Data Cleaning", icon=":material/cleaning_services:", url_path="cleaning"),
        st.Page(eda.render, title="Exploratory Data Analysis", icon=":material/query_stats:", url_path="eda"),
    ],
    "Analyze": [
        st.Page(assistant.render, title="AI Data Assistant", icon=":material/smart_toy:", url_path="assistant"),
        st.Page(visualizations.render, title="Visualizations", icon=":material/bar_chart:",
                url_path="visualizations"),
        st.Page(sales.render, title="Sales Analytics", icon=":material/trending_up:", url_path="sales"),
        st.Page(insights.render, title="Business Insights", icon=":material/lightbulb:", url_path="insights"),
    ],
    "Share": [
        st.Page(export.render, title="Export Reports", icon=":material/download:", url_path="export"),
    ],
}

nav = st.navigation(pages)
render_status()
nav.run()

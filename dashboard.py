"""Dashboard: dataset KPIs, quick charts and a tour of the app."""
from __future__ import annotations

import streamlit as st

from components.charts import show
from components.dashboard_cards import demo_notice, feature_card, kpi_row, page_header, section
from modules.data_loader import dataset_overview
from modules.visualization import auto_charts
from utils.helpers import format_bytes, format_number
from utils.state import get_df, is_demo


@st.cache_data(show_spinner=False, max_entries=10)
def _overview(_df, ds_id):
    return dataset_overview(_df)


@st.cache_data(show_spinner=False, max_entries=5)
def _charts(_df, ds_id):
    return auto_charts(_df, limit=4)


def render() -> None:
    df = get_df()
    ds_id = st.session_state.dataset_id
    page_header("Dashboard", "A live overview of your dataset — size, quality and structure at a glance.",
                badge=st.session_state.file_name)
    if is_demo():
        demo_notice()
        st.write("")

    ov = _overview(df, ds_id)
    quality = 100 - ov["missing_pct"] - 100 * ov["duplicates"] / max(ov["rows"], 1)
    kpi_row([
        {"label": "Total Rows", "value": format_number(ov["rows"], 1), "icon": "🧾",
         "note": f"{ov['rows']:,} records"},
        {"label": "Total Columns", "value": str(ov["columns"]), "icon": "🧱",
         "note": f"{ov['datetime']} date column(s)"},
        {"label": "Missing Values", "value": format_number(ov["missing"], 1), "icon": "⚠️",
         "note": f"{ov['missing_pct']}% of all cells", "trend": "down" if ov["missing"] else "up"},
        {"label": "Duplicate Records", "value": format_number(ov["duplicates"], 1), "icon": "♊",
         "note": "Needs cleaning" if ov["duplicates"] else "None found", "trend": "down" if ov["duplicates"] else "up"},
        {"label": "Numerical Columns", "value": str(ov["numeric"]), "icon": "🔢", "note": "Measures & metrics"},
        {"label": "Categorical Columns", "value": str(ov["categorical"]), "icon": "🏷️", "note": "Labels & groups"},
        {"label": "Memory Usage", "value": format_bytes(ov["memory_bytes"]), "icon": "💾", "note": "In-memory size"},
        {"label": "Data Quality Score", "value": f"{max(quality, 0):.1f}%", "icon": "✅",
         "note": "Complete & unique cells", "trend": "up" if quality >= 95 else "down"},
    ])

    section("Quick look", "Charts picked automatically from your columns.")
    charts = _charts(df, ds_id)
    for i in range(0, len(charts), 2):
        cols = st.columns(2)
        for col, (name, fig) in zip(cols, charts[i:i + 2]):
            with col:
                show(fig, key=f"dash-{name}-{i}")

    section("Data preview", "First 10 rows of the working dataset.")
    st.dataframe(df.head(10), width="stretch", hide_index=True)

    section("What you can do")
    features = [
        ("🧹", "Clean", "Fix missing values, duplicates and outliers — preview before applying.", "cleaning"),
        ("🔎", "Explore", "Statistics, distributions, correlations and frequencies.", "eda"),
        ("🤖", "Ask AI", "Ask questions in plain English; answers are computed from your data.", "assistant"),
        ("📈", "Visualize", "Build interactive bar, line, pie, scatter, box and heatmap charts.", "visualizations"),
        ("💡", "Insights", "Grounded business insights and recommendations.", "insights"),
        ("📄", "Export", "Download cleaned data, statistics and a PDF report.", "export"),
    ]
    cols = st.columns(3)
    for i, (icon, title, text, _) in enumerate(features):
        with cols[i % 3]:
            st.markdown(feature_card(icon, title, text), unsafe_allow_html=True)
            st.write("")

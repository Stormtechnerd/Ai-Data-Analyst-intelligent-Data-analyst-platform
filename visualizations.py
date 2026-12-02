"""Visualizations: interactive chart builder and an automatic chart gallery."""
from __future__ import annotations

import streamlit as st

from components.charts import show
from components.dashboard_cards import page_header, section
from modules import visualization as viz
from utils.helpers import categorical_columns, datetime_columns, find_column, numeric_columns
from utils.state import get_df

ICONS = {"Bar": "📊", "Line": "📈", "Area": "🏔️", "Pie": "🥧", "Scatter": "✴️", "Histogram": "📶",
         "Box": "📦", "Heatmap": "🟪"}


@st.cache_data(show_spinner=False, max_entries=5)
def _gallery(_df, ds_id):
    return viz.auto_charts(_df, limit=6)


def _index(options, value):
    return options.index(value) if value in options else 0


def render() -> None:
    page_header("Visualizations", "Build interactive charts in a few clicks. Use the camera icon on any chart to "
                "download it as PNG.")
    df = get_df()
    nums, cats, dates = numeric_columns(df), categorical_columns(df), datetime_columns(df)
    groupable = [c for c in cats if df[c].nunique() <= 100]
    measure = find_column(df, "revenue", numeric=True) or (nums[0] if nums else None)

    tab_build, tab_auto = st.tabs(["🛠️ Chart builder", "✨ Auto-generated charts"])

    with tab_build:
        kind = st.segmented_control("Chart type", viz.CHART_TYPES, default="Bar",
                                    format_func=lambda k: f"{ICONS[k]} {k}", key="viz-kind") or "Bar"
        x = y = color = None
        agg, freq, bins, top_n = "sum", "MS", 30, 15
        error = None
        c = st.columns(4)

        if kind in {"Bar", "Pie"}:
            options = groupable + dates if kind == "Bar" else groupable
            if not options:
                error = f"A {kind.lower()} chart needs a categorical column with at most 100 distinct values."
            else:
                x = c[0].selectbox("Category (X)", options)
                y_opts = ["(count rows)"] + nums
                y = c[1].selectbox("Value (Y)", y_opts, index=_index(y_opts, measure))
                y = None if y == "(count rows)" else y
                agg = c[2].selectbox("Aggregation", list(viz.AGGREGATIONS), format_func=viz.AGGREGATIONS.get,
                                     disabled=y is None)
                if kind == "Bar":
                    color = c[3].selectbox("Color by", ["(none)"] + [g for g in groupable if g != x])
                    top_n = st.slider("Show top N categories", 3, 50, 15)
        elif kind in {"Line", "Area"}:
            x_opts = dates + nums
            if not x_opts:
                error = "Line and area charts need a date or numeric column for the X axis."
            else:
                x = c[0].selectbox("X axis (time)", x_opts)
                y_opts = ["(count rows)"] + nums
                y = c[1].selectbox("Value (Y)", y_opts, index=_index(y_opts, measure))
                y = None if y == "(count rows)" else y
                agg = c[2].selectbox("Aggregation", list(viz.AGGREGATIONS), format_func=viz.AGGREGATIONS.get,
                                     disabled=y is None)
                if x in dates:
                    freq = c[3].selectbox("Group dates by", list(viz.TIME_FREQS), index=2,
                                          format_func=viz.TIME_FREQS.get)
                color = st.selectbox("Split into lines by", ["(none)"] + [g for g in groupable if df[g].nunique() <= 12])
        elif kind == "Scatter":
            if len(nums) < 2:
                error = "A scatter plot needs two numeric columns."
            else:
                x = c[0].selectbox("X axis", nums)
                y = c[1].selectbox("Y axis", nums, index=_index(nums, measure) if measure != x else 1)
                color = c[2].selectbox("Color by", ["(none)"] + [g for g in groupable if df[g].nunique() <= 20])
        elif kind == "Histogram":
            if not nums:
                error = "A histogram needs a numeric column."
            else:
                x = c[0].selectbox("Column", nums, index=_index(nums, measure))
                bins = c[1].slider("Bins", 5, 100, 30)
                color = c[2].selectbox("Color by", ["(none)"] + [g for g in groupable if df[g].nunique() <= 10])
        elif kind == "Box":
            if not nums:
                error = "A box plot needs a numeric column."
            else:
                y = c[0].selectbox("Value", nums, index=_index(nums, measure))
                x = c[1].selectbox("Group by", ["(none)"] + [g for g in groupable if df[g].nunique() <= 30])
                x = None if x == "(none)" else x
        elif kind == "Heatmap":
            if len(nums) < 2:
                error = "A correlation heatmap needs at least two numeric columns."

        color = None if color in (None, "(none)") else color
        if error:
            st.info(error)
        else:
            title = st.text_input("Chart title (optional)", placeholder="Leave empty for an automatic title")
            try:
                fig = viz.build_chart(df, kind, x=x, y=y, color=color, agg=agg if y else "count", freq=freq,
                                      bins=bins, top_n=top_n, title=title or None)
                show(fig, key="viz-main")
            except Exception as exc:
                st.error(f"This combination could not be plotted: {exc}")

    with tab_auto:
        section("Suggested charts", "Generated automatically from the column types in your dataset.")
        charts = _gallery(df, st.session_state.dataset_id)
        if not charts:
            st.info("Not enough suitable columns to suggest charts.")
        for i in range(0, len(charts), 2):
            cols = st.columns(2)
            for col, (name, fig) in zip(cols, charts[i:i + 2]):
                with col:
                    show(fig, key=f"auto-{name}-{i}")

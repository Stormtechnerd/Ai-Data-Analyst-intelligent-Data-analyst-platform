"""Exploratory Data Analysis: statistics, distributions, correlations, missing values, outliers."""
from __future__ import annotations

import streamlit as st

from components.charts import show
from components.dashboard_cards import page_header, section
from modules import visualization as viz
from modules.data_cleaner import missing_summary, outlier_summary
from modules.eda import (
    categorical_stats,
    correlation_matrix,
    datetime_stats,
    descriptive_stats,
    distribution_summary,
    frequency_table,
    top_correlations,
)
from utils.helpers import categorical_columns, numeric_columns
from utils.state import get_df


@st.cache_data(show_spinner=False, max_entries=10)
def _stats(_df, ds_id):
    return descriptive_stats(_df), categorical_stats(_df), datetime_stats(_df), distribution_summary(_df)


def render() -> None:
    page_header("Exploratory Data Analysis", "Automatic statistics and charts that reveal the shape of your data.")
    df = get_df()
    num_stats, cat_stats, dt_stats, dist = _stats(df, st.session_state.dataset_id)
    nums, cats = numeric_columns(df), categorical_columns(df)

    tabs = st.tabs(["📋 Statistics", "📊 Distributions", "🔗 Correlations", "🕳️ Missing values",
                    "📍 Outliers", "🏷️ Categories"])

    with tabs[0]:
        section("Numeric columns", "Mean, median, mode, spread and shape for every numeric column.")
        if num_stats.empty:
            st.info("This dataset has no numeric columns.")
        else:
            st.dataframe(num_stats, width="stretch", hide_index=True)
        section("Categorical columns")
        if cat_stats.empty:
            st.info("This dataset has no text/categorical columns.")
        else:
            st.dataframe(cat_stats, width="stretch", hide_index=True)
        if not dt_stats.empty:
            section("Date columns")
            st.dataframe(dt_stats, width="stretch", hide_index=True)

    with tabs[1]:
        if not nums:
            st.info("Distributions need at least one numeric column.")
        else:
            c1, c2, c3 = st.columns([2, 1, 2])
            col = c1.selectbox("Column", nums, key="eda-dist-col")
            bins = c2.slider("Bins", 5, 100, 30, key="eda-bins")
            split = c3.selectbox("Split box plot by", ["(none)"] + [c for c in cats if df[c].nunique() <= 25],
                                 key="eda-split")
            a, b = st.columns(2)
            with a:
                show(viz.histogram(df, col, bins), key="eda-hist")
            with b:
                show(viz.box(df, col, None if split == "(none)" else split), key="eda-box")
            if not dist.empty:
                section("Shape of each distribution")
                st.dataframe(dist, width="stretch", hide_index=True)

    with tabs[2]:
        if len(nums) < 2:
            st.info("Correlations need at least two numeric columns.")
        else:
            method = st.segmented_control("Method", ["pearson", "spearman", "kendall"], default="pearson",
                                          key="eda-corr-method") or "pearson"
            corr = correlation_matrix(df, method)
            show(viz.heatmap(corr, f"{method.title()} correlation matrix"), key="eda-heat")
            section("Strongest relationships")
            st.dataframe(top_correlations(df, 10, method), width="stretch", hide_index=True)
            st.caption("Correlation shows how two columns move together; it does not prove that one causes the other.")

    with tabs[3]:
        miss = missing_summary(df)
        if miss.empty:
            st.success("No missing values in this dataset.")
        else:
            a, b = st.columns([1, 1])
            with a:
                st.dataframe(miss, width="stretch", hide_index=True)
            with b:
                show(viz.missing_bar(miss), key="eda-missing")
            rows_any = int(df.isna().any(axis=1).sum())
            st.caption(f"{rows_any:,} row(s) ({100 * rows_any / len(df):.1f}%) have at least one missing value.")

    with tabs[4]:
        method = st.segmented_control("Method", ["iqr", "zscore"], default="iqr", key="eda-out-method",
                                      format_func=lambda m: "IQR (1.5×)" if m == "iqr" else "Z-score (|z|>3)") or "iqr"
        summary = outlier_summary(df, method)
        if summary.empty:
            st.info("No numeric columns with enough variation.")
        else:
            st.dataframe(summary, width="stretch", hide_index=True)
            col = st.selectbox("Inspect column", summary["Column"], key="eda-out-col")
            show(viz.box(df, col), key="eda-out-box")

    with tabs[5]:
        if not cats:
            st.info("This dataset has no categorical columns.")
        else:
            c1, c2 = st.columns([2, 1])
            col = c1.selectbox("Column", cats, key="eda-cat-col")
            top_n = c2.slider("Show top", 5, 30, 10, key="eda-cat-top")
            a, b = st.columns([1, 1])
            with a:
                st.dataframe(frequency_table(df, col, top_n), width="stretch", hide_index=True)
            with b:
                show(viz.bar(df, col, None, "count", top_n=top_n, horizontal=True,
                             title=f"Most frequent {col}"), key="eda-cat-bar")

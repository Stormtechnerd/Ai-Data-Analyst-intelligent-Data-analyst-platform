"""Data Cleaning: detect problems, preview a cleaning plan, apply only on confirmation."""
from __future__ import annotations

import streamlit as st

from components.charts import show
from components.dashboard_cards import kpi_row, page_header, section
from modules import visualization as viz
from modules.data_cleaner import (
    CATEGORICAL_STRATEGIES,
    NORMALIZE_METHODS,
    NUMERIC_STRATEGIES,
    OUTLIER_ACTIONS,
    OUTLIER_METHODS,
    CleaningOptions,
    clean,
    missing_summary,
    outlier_summary,
)
from utils.helpers import numeric_columns
from utils.state import apply_cleaned, get_df, reset_to_original


def render() -> None:
    page_header("Data Cleaning", "Detect missing values, duplicates and outliers. Preview every change before "
                "it is applied — your original upload is always kept.")
    df = get_df()
    log = st.session_state.get("cleaning_log", [])

    if log:
        with st.container(border=True):
            st.markdown("**✅ Cleaning already applied to the working dataset:**")
            for step in log:
                st.markdown(f"- {step}")
            if st.button("Undo all cleaning (restore original upload)", icon=":material/undo:"):
                reset_to_original()
                st.session_state.pop("cleaning_preview", None)
                st.rerun()

    # ------------------------------------------------------------------ diagnosis
    miss = missing_summary(df)
    dups = int(df.duplicated().sum())
    out_iqr = outlier_summary(df, "iqr")
    n_out = int(out_iqr["Outliers"].sum()) if not out_iqr.empty else 0
    kpi_row([
        {"label": "Missing values", "value": f"{int(miss['Missing'].sum()):,}" if not miss.empty else "0",
         "icon": "⚠️", "note": f"in {len(miss)} column(s)", "trend": "down" if not miss.empty else "up"},
        {"label": "Duplicate rows", "value": f"{dups:,}", "icon": "♊",
         "note": "exact copies", "trend": "down" if dups else "up"},
        {"label": "Outlier values (IQR)", "value": f"{n_out:,}", "icon": "📍", "note": "across numeric columns"},
        {"label": "Rows", "value": f"{len(df):,}", "icon": "🧾", "note": "in working dataset"},
    ])

    c1, c2 = st.columns(2)
    with c1:
        section("Missing values by column")
        if miss.empty:
            st.success("No missing values 🎉")
        else:
            show(viz.missing_bar(miss, title=""), key="clean-missing")
    with c2:
        section("Outliers by column")
        method_view = st.segmented_control("Detection method", ["IQR", "Z-score"], default="IQR",
                                           key="outlier_view")
        summary = out_iqr if method_view != "Z-score" else outlier_summary(df, "zscore")
        if summary.empty:
            st.info("No numeric columns to check.")
        else:
            st.dataframe(summary, width="stretch", hide_index=True)
    if dups:
        with st.expander(f"Show the {dups} duplicate row(s)"):
            st.dataframe(df[df.duplicated(keep=False)].sort_values(list(df.columns[:2])), width="stretch")

    # ------------------------------------------------------------------ options
    section("Build a cleaning plan", "Choose what to fix, then preview the result.")
    nums = numeric_columns(df)
    with st.form("cleaning-options", border=True):
        a, b = st.columns(2)
        with a:
            remove_dups = st.checkbox("Remove duplicate rows", value=dups > 0)
            num_strategy = st.selectbox("Missing numeric values", list(NUMERIC_STRATEGIES),
                                        format_func=NUMERIC_STRATEGIES.get, index=1)
            cat_strategy = st.selectbox("Missing text values", list(CATEGORICAL_STRATEGIES),
                                        format_func=CATEGORICAL_STRATEGIES.get, index=1)
            drop_dates = st.checkbox("Drop rows with missing dates")
            drop_sparse = st.checkbox("Drop columns that are mostly empty")
            sparse_pct = st.slider("…when more than this % is missing", 30, 95, 60, disabled=False)
        with b:
            out_method = st.selectbox("Outlier treatment", list(OUTLIER_METHODS), format_func=OUTLIER_METHODS.get)
            out_action = st.radio("Outlier action", list(OUTLIER_ACTIONS), format_func=OUTLIER_ACTIONS.get)
            flagged = out_iqr[out_iqr["Outliers"] > 0]["Column"].tolist() if not out_iqr.empty else []
            out_cols = st.multiselect("Columns to treat for outliers", nums, default=flagged)
            norm_method = st.selectbox("Normalize numeric data", list(NORMALIZE_METHODS),
                                       format_func=NORMALIZE_METHODS.get)
            norm_cols = st.multiselect("Columns to normalize", nums)
        submitted = st.form_submit_button("Preview cleaning", type="primary", icon=":material/visibility:")

    if submitted:
        opts = CleaningOptions(
            remove_duplicates=remove_dups,
            drop_columns_missing_above=float(sparse_pct) if drop_sparse else None,
            numeric_strategy=num_strategy,
            categorical_strategy=cat_strategy,
            drop_missing_dates=drop_dates,
            outlier_method=out_method,
            outlier_action=out_action,
            outlier_columns=out_cols,
            normalize_method=norm_method,
            normalize_columns=norm_cols,
        )
        st.session_state.cleaning_preview = clean(df, opts)

    # ------------------------------------------------------------------ preview + confirm
    preview = st.session_state.get("cleaning_preview")
    if preview is None:
        return
    section("Preview", "Nothing has been changed yet. Review the result and confirm below.")
    kpi_row([
        {"label": "Rows", "value": f"{preview.rows_after:,}", "icon": "🧾",
         "note": f"{preview.rows_after - preview.rows_before:+,} vs now"},
        {"label": "Missing values", "value": f"{preview.missing_after:,}", "icon": "⚠️",
         "note": f"{preview.missing_after - preview.missing_before:+,} vs now"},
        {"label": "Duplicates", "value": f"{int(preview.df.duplicated().sum()):,}", "icon": "♊"},
        {"label": "Columns", "value": str(preview.df.shape[1]), "icon": "🧱",
         "note": f"{preview.df.shape[1] - df.shape[1]:+} vs now"},
    ])
    with st.container(border=True):
        st.markdown("**Planned steps**")
        for step in preview.log:
            st.markdown(f"- {step}")
    tab1, tab2 = st.tabs(["Cleaned data (preview)", "Current data"])
    with tab1:
        st.dataframe(preview.df.head(50), width="stretch", hide_index=True)
    with tab2:
        st.dataframe(df.head(50), width="stretch", hide_index=True)

    c1, c2, _ = st.columns([1, 1, 2])
    if c1.button("Apply changes", type="primary", icon=":material/check:", width="stretch"):
        apply_cleaned(preview.df, preview.log)
        st.session_state.pop("cleaning_preview", None)
        st.toast("Cleaning applied to the working dataset", icon="✅")
        st.rerun()
    if c2.button("Discard preview", icon=":material/close:", width="stretch"):
        st.session_state.pop("cleaning_preview", None)
        st.rerun()

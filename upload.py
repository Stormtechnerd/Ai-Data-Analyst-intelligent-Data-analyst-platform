"""Upload Dataset: drag-and-drop upload, validation, preview and schema."""
from __future__ import annotations

import streamlit as st

from components.dashboard_cards import kpi_row, page_header, section
from modules.data_loader import list_excel_sheets, read_file, schema_info
from utils.config import MAX_FILE_SIZE_MB, MAX_ROWS_WARNING, PREVIEW_ROWS
from utils.helpers import format_bytes, format_number
from utils.state import sample_dataset, get_df, set_dataset
from utils.validation import ValidationError


@st.cache_data(show_spinner=False, max_entries=5)
def _read(data: bytes, name: str, sheet):
    return read_file(data, name, sheet)


@st.cache_data(show_spinner=False, max_entries=5)
def _sheets(data: bytes, name: str):
    return list_excel_sheets(data, name)


@st.cache_data(show_spinner=False, max_entries=10)
def _schema(_df, ds_id):
    return schema_info(_df)


def render() -> None:
    page_header("Upload Dataset", "Bring your own CSV or Excel file — it is validated, typed and previewed "
                "automatically.")

    left, right = st.columns([2, 1])
    with left:
        uploaded = st.file_uploader(
            "Drag and drop a file here",
            type=["csv", "xlsx", "xls"],
            help=f"CSV, XLSX or XLS up to {MAX_FILE_SIZE_MB} MB. Dates are detected automatically.",
        )
    with right:
        st.markdown('<div class="card"><b>Tips</b><ul style="margin:6px 0 0 -10px;font-size:13px;color:#6B7280">'
                    "<li>First row should contain column names</li>"
                    "<li>One record per row</li>"
                    "<li>Use ISO dates (2025-01-31) when possible</li>"
                    "<li>Your data stays in this session only</li></ul></div>", unsafe_allow_html=True)
        if st.button("Use sample sales dataset", icon=":material/dataset:", width="stretch"):
            set_dataset(sample_dataset(), "sales_data.csv (sample)", is_demo=True)
            st.session_state.pop("last_upload_id", None)
            st.toast("Sample dataset loaded")
            st.rerun()

    if uploaded is not None:
        data = uploaded.getvalue()
        sheet = 0
        if uploaded.name.lower().endswith((".xlsx", ".xls")):
            try:
                sheets = _sheets(data, uploaded.name)
            except ValidationError as exc:
                st.error(f"**Upload failed:** {exc}")
                return
            if len(sheets) > 1:
                sheet = st.selectbox("This workbook has several sheets — choose one", sheets)
        upload_id = f"{uploaded.file_id}:{sheet}"

        if st.session_state.get("last_upload_id") != upload_id:
            with st.spinner(f"Reading {uploaded.name} ({format_bytes(len(data))})…"):
                try:
                    result = _read(data, uploaded.name, sheet)
                except ValidationError as exc:
                    st.error(f"**Upload failed:** {exc}")
                    return
                except Exception as exc:  # last-resort guard: never show a stack trace
                    st.error(f"**Upload failed:** unexpected error while reading the file ({exc.__class__.__name__}).")
                    return
            set_dataset(result.df, uploaded.name if sheet == 0 else f"{uploaded.name} [{sheet}]")
            st.session_state.last_upload_id = upload_id
            st.session_state.upload_warnings = result.warnings
            st.toast(f"Loaded {uploaded.name}", icon="✅")

        for w in st.session_state.get("upload_warnings", []):
            st.warning(w)

    df = get_df()
    if len(df) > MAX_ROWS_WARNING:
        st.warning(f"This dataset has {len(df):,} rows. Charts sample large data and some steps may be slower.")

    st.success(f"Active dataset: **{st.session_state.file_name}** — {len(df):,} rows × {df.shape[1]} columns",
               icon=":material/check_circle:")

    schema = _schema(df, st.session_state.dataset_id)
    counts = schema["Type"].value_counts()
    kpi_row([
        {"label": "Rows", "value": format_number(len(df), 1), "icon": "🧾"},
        {"label": "Columns", "value": str(df.shape[1]), "icon": "🧱"},
        {"label": "Numeric / Text", "value": f"{counts.get('Numeric', 0)} / {counts.get('Categorical', 0)}",
         "icon": "🔢"},
        {"label": "Date columns", "value": str(counts.get("Date/Time", 0)), "icon": "📅"},
    ])

    section(f"First {PREVIEW_ROWS} records")
    st.dataframe(df.head(PREVIEW_ROWS), width="stretch", hide_index=True)

    section("Columns and data types", "Detected type, missing values and an example for every column.")
    st.dataframe(
        schema, width="stretch", hide_index=True,
        column_config={"Missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100,
                                                                     format="%.1f%%")},
    )

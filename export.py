"""Export Reports: cleaned data, statistics, charts, insights and a PDF report."""
from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from components.dashboard_cards import page_header, section
from modules.business_insights import compute_facts, group_facts
from modules.report_generator import (
    build_pdf_report,
    report_charts,
    summary_tables,
    to_csv_bytes,
    to_excel_bytes,
)
from utils.state import get_df, is_demo


def _stem() -> str:
    name = st.session_state.get("file_name", "dataset")
    name = re.sub(r"\.(csv|xlsx|xls).*$", "", name, flags=re.I)
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "dataset"


@st.cache_data(show_spinner=False, max_entries=5)
def _excel(_df, ds_id):
    sheets = {"Data": _df}
    sheets.update(summary_tables(_df))
    return to_excel_bytes(sheets)


@st.cache_data(show_spinner=False, max_entries=5)
def _charts_zip(_df, ds_id) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, fig in enumerate(report_charts(_df), start=1):
            title = fig.axes[0].get_title() if fig.axes else f"chart_{i}"
            img = io.BytesIO()
            fig.savefig(img, format="png", dpi=160, bbox_inches="tight")
            plt.close(fig)
            zf.writestr(f"{i:02d}_{re.sub(r'[^A-Za-z0-9]+', '_', title).strip('_').lower()}.png", img.getvalue())
    return buf.getvalue()


def _insights_markdown(df: pd.DataFrame, ai_text: str | None) -> str:
    lines = [f"# Business insights — {st.session_state.file_name}", f"_Generated {datetime.now():%Y-%m-%d %H:%M}_", ""]
    for section_name, items in group_facts(compute_facts(df)).items():
        lines.append(f"## {section_name}")
        lines += [f"- {f['text']}" for f in items]
        lines.append("")
    if ai_text:
        lines += ["## AI executive summary", "", ai_text]
    return "\n".join(lines)


def render() -> None:
    page_header("Export Reports", "Download your cleaned data, statistics, charts and a complete PDF report.")
    df = get_df()
    ds_id = st.session_state.dataset_id
    stem = _stem()
    cleaned = bool(st.session_state.get("cleaning_log"))
    ai = st.session_state.get("ai_insights")
    ai_text = ai["text"] if ai and ai.get("dataset_id") == ds_id else None

    st.info(f"Exporting the **{'cleaned' if cleaned else 'original'}** working dataset "
            f"({len(df):,} rows × {df.shape[1]} columns)."
            + ("" if cleaned else " Use the Data Cleaning page first if you want a cleaned version."),
            icon=":material/info:")

    c1, c2, c3 = st.columns(3)
    with c1:
        section("📁 Dataset")
        st.download_button("Download CSV", to_csv_bytes(df), f"{stem}_{'cleaned' if cleaned else 'data'}.csv",
                           "text/csv", width="stretch", icon=":material/table:")
        st.download_button("Download Excel (data + statistics)", _excel(df, ds_id),
                           f"{stem}_{'cleaned' if cleaned else 'data'}.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           width="stretch", icon=":material/grid_on:")
    with c2:
        section("📊 Statistics & charts")
        stats = summary_tables(df)["Numeric statistics"]
        st.download_button("Summary statistics (CSV)", to_csv_bytes(stats), f"{stem}_summary_statistics.csv",
                           "text/csv", width="stretch", icon=":material/functions:", disabled=stats.empty)
        st.download_button("Charts (PNG, zip)", _charts_zip(df, ds_id), f"{stem}_charts.zip", "application/zip",
                           width="stretch", icon=":material/image:")
    with c3:
        section("💡 Insights")
        st.download_button("Insights (Markdown)", _insights_markdown(df, ai_text).encode("utf-8"),
                           f"{stem}_insights.md", "text/markdown", width="stretch", icon=":material/lightbulb:")
        if not ai_text:
            st.caption("Generate the AI summary on the Business Insights page to include it.")

    section("📄 PDF analysis report", "Overview, cleaning log, statistics, correlations, charts and insights.")
    with st.container(border=True):
        a, b = st.columns(2)
        include_charts = a.checkbox("Include charts", value=True)
        include_ai = b.checkbox("Include AI executive summary", value=bool(ai_text), disabled=not ai_text)
        if st.button("Build PDF report", type="primary", icon=":material/picture_as_pdf:"):
            with st.spinner("Building the report…"):
                try:
                    st.session_state.pdf_report = {
                        "dataset_id": ds_id,
                        "bytes": build_pdf_report(df, st.session_state.file_name,
                                                  st.session_state.get("cleaning_log"),
                                                  ai_text if include_ai else None, include_charts, is_demo()),
                    }
                except Exception as exc:
                    st.error(f"The PDF could not be created: {exc}")
        pdf = st.session_state.get("pdf_report")
        if pdf and pdf["dataset_id"] == ds_id:
            st.download_button("Download PDF report", pdf["bytes"], f"{stem}_report.pdf", "application/pdf",
                               type="primary", icon=":material/download:")

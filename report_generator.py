"""Exports: cleaned data (CSV / Excel), summary statistics and a PDF analysis report."""
from __future__ import annotations

import io
import re
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # headless backend for servers
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from fpdf import FPDF  # noqa: E402

from modules.business_insights import compute_facts, detect_roles, group_facts, monthly_series  # noqa: E402
from modules.data_loader import dataset_overview  # noqa: E402
from modules.eda import categorical_stats, correlation_matrix, descriptive_stats, top_correlations  # noqa: E402
from utils.config import APP_NAME, CHART_COLORS, COLORS  # noqa: E402
from utils.helpers import categorical_columns, format_bytes, format_number, numeric_columns  # noqa: E402

PRIMARY_RGB = (69, 39, 232)
TEXT_RGB = (23, 23, 23)
MUTED_RGB = (107, 114, 128)


# --------------------------------------------------------------------------- data exports
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")  # BOM so Excel opens UTF-8 correctly


def to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name[:31], index=False)
            ws = writer.sheets[name[:31]]
            for i, col in enumerate(frame.columns, start=1):
                width = min(max(len(str(col)), *(len(str(v)) for v in frame[col].head(200))) + 2, 50) \
                    if len(frame) else len(str(col)) + 2
                ws.column_dimensions[ws.cell(row=1, column=i).column_letter].width = width
    return buf.getvalue()


def summary_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ov = dataset_overview(df)
    overview = pd.DataFrame({
        "Metric": ["Rows", "Columns", "Missing values", "Duplicate rows", "Numeric columns",
                   "Categorical columns", "Date columns", "Memory usage"],
        "Value": [ov["rows"], ov["columns"], ov["missing"], ov["duplicates"], ov["numeric"],
                  ov["categorical"], ov["datetime"], format_bytes(ov["memory_bytes"])],
    })
    return {
        "Overview": overview,
        "Numeric statistics": descriptive_stats(df),
        "Categorical statistics": categorical_stats(df),
        "Top correlations": top_correlations(df, 10),
    }


# --------------------------------------------------------------------------- PDF helpers
_REPLACE = {"—": "-", "–": "-", "•": "-", "×": "x", "’": "'", "‘": "'", "“": '"', "”": '"', "…": "...",
            "≥": ">=", "≤": "<=", "→": "->"}


def _pdf_text(text) -> str:
    """Core PDF fonts only support Latin-1: map common symbols and drop the rest."""
    s = str(text)
    for k, v in _REPLACE.items():
        s = s.replace(k, v)
    return s.encode("latin-1", "replace").decode("latin-1")


def _strip_md(text: str) -> str:
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    return text


class ReportPDF(FPDF):
    def header(self):
        self.set_fill_color(*PRIMARY_RGB)
        self.rect(0, 0, self.w, 14, "F")
        self.set_xy(10, 4)
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 11)
        self.cell(0, 6, _pdf_text(f"{APP_NAME} - Analysis Report"))
        self.set_text_color(*TEXT_RGB)
        self.set_y(20)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED_RGB)
        self.cell(0, 6, f"Page {self.page_no()}", align="C")

    def h1(self, text):
        self.set_font("Helvetica", "B", 20)
        self.set_text_color(*TEXT_RGB)
        self.multi_cell(0, 10, _pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def h2(self, text):
        if self.get_y() > self.h - 40:
            self.add_page()
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(*PRIMARY_RGB)
        self.cell(0, 8, _pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(*PRIMARY_RGB)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(3)
        self.set_text_color(*TEXT_RGB)

    def para(self, text, size=10, color=TEXT_RGB):
        self.set_font("Helvetica", "", size)
        self.set_text_color(*color)
        self.multi_cell(0, 5.5, _pdf_text(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(1)

    def bullet(self, text):
        self.set_font("Helvetica", "", 10)
        self.set_x(self.l_margin + 2)
        self.multi_cell(0, 5.5, _pdf_text(f"-  {text}"), new_x="LMARGIN", new_y="NEXT")

    def table(self, frame: pd.DataFrame, max_rows: int = 25, col_widths: list[float] | None = None):
        if frame is None or frame.empty:
            self.para("No data.", color=MUTED_RGB)
            return
        frame = frame.head(max_rows)
        usable = self.w - self.l_margin - self.r_margin
        n = len(frame.columns)
        widths = col_widths or [usable / n] * n
        self.set_font("Helvetica", "B", 8)
        self.set_fill_color(238, 235, 255)
        for w, c in zip(widths, frame.columns):
            self.cell(w, 7, _pdf_text(str(c))[:28], border=0, fill=True)
        self.ln()
        self.set_font("Helvetica", "", 8)
        for i, (_, row) in enumerate(frame.iterrows()):
            if self.get_y() > self.h - 20:
                self.add_page()
            fill = i % 2 == 1
            self.set_fill_color(248, 249, 252)
            for w, v in zip(widths, row):
                if isinstance(v, float):
                    v = f"{v:,.3f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else format_number(v)
                self.cell(w, 6, _pdf_text(str(v))[: max(4, int(w / 1.7))], border=0, fill=fill)
            self.ln()
        self.ln(2)

    def image_from_fig(self, fig, width: float | None = None):
        fig_width_in = fig.get_figwidth()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        buf.seek(0)
        usable = self.w - self.l_margin - self.r_margin
        width = width or min(usable, fig_width_in * 21)   # keep small figures (e.g. heatmaps) small
        if self.get_y() > self.h - 90:
            self.add_page()
        self.image(buf, w=width)
        self.ln(3)


# --------------------------------------------------------------------------- static charts
def _mpl_style():
    sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#E5E7EB", "grid.color": "#F0F1F6",
                                         "axes.titleweight": "bold", "axes.titlesize": 12})


def report_charts(df: pd.DataFrame) -> list:
    """Matplotlib figures for the PDF (Plotly needs extra binaries for static export)."""
    _mpl_style()
    figs = []
    roles = detect_roles(df)
    rev = roles.get("revenue") or (numeric_columns(df)[0] if numeric_columns(df) else None)

    if roles.get("date") and roles.get("revenue"):
        m = monthly_series(df, roles)
        fig, ax = plt.subplots(figsize=(9, 3.4))
        ax.plot(m["Month"], m[rev], color=COLORS["primary"], linewidth=2.2, marker="o", markersize=3)
        ax.fill_between(m["Month"], m[rev], alpha=0.12, color=COLORS["primary"])
        ax.set_title(f"Monthly {rev}")
        ax.set_xlabel("")
        figs.append(fig)

    cats = [c for c in categorical_columns(df) if 1 < df[c].nunique() <= 20]
    for dim in [roles.get("category"), roles.get("region")] + cats:
        if dim and rev and dim in df.columns and len(figs) < 3:
            data = df.groupby(dim)[rev].sum().sort_values(ascending=True).tail(10)
            fig, ax = plt.subplots(figsize=(9, 3.2))
            ax.barh(data.index.astype(str), data.values, color=CHART_COLORS[len(figs) % len(CHART_COLORS)])
            ax.set_title(f"{rev} by {dim}")
            figs.append(fig)
            cats = [c for c in cats if c != dim]

    if rev:
        fig, ax = plt.subplots(figsize=(9, 3.0))
        sns.histplot(df[rev].dropna(), bins=30, color=COLORS["secondary"], ax=ax)
        ax.set_title(f"Distribution of {rev}")
        figs.append(fig)

    corr = correlation_matrix(df)
    if not corr.empty and len(corr) <= 12:
        fig, ax = plt.subplots(figsize=(6, 0.45 * len(corr) + 1.4))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap=sns.diverging_palette(10, 260, as_cmap=True),
                    vmin=-1, vmax=1, ax=ax, cbar=False, annot_kws={"size": 8})
        ax.set_title("Correlation matrix")
        figs.append(fig)
    return figs


# --------------------------------------------------------------------------- PDF report
def build_pdf_report(df: pd.DataFrame, dataset_name: str, cleaning_log: list[str] | None = None,
                     ai_summary: str | None = None, include_charts: bool = True,
                     is_demo: bool = False) -> bytes:
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.h1("Data Analysis Report")
    pdf.para(f"Dataset: {dataset_name}{' (demo data)' if is_demo else ''}", 11, MUTED_RGB)
    pdf.para(f"Generated: {datetime.now():%d %B %Y, %H:%M}", 9, MUTED_RGB)

    ov = dataset_overview(df)
    pdf.h2("1. Dataset overview")
    pdf.table(summary_tables(df)["Overview"], col_widths=[70, 60])

    pdf.h2("2. Data cleaning")
    if cleaning_log:
        for step in cleaning_log:
            pdf.bullet(step)
    else:
        pdf.para("No cleaning steps were applied; the data is analysed as uploaded.", color=MUTED_RGB)
    if ov["missing"] or ov["duplicates"]:
        pdf.para(f"Remaining issues: {ov['missing']} missing values, {ov['duplicates']} duplicate rows.",
                 color=MUTED_RGB)

    pdf.h2("3. Descriptive statistics")
    stats = descriptive_stats(df)
    if not stats.empty:
        cols = ["Column", "Count", "Mean", "Median", "Std Dev", "Min", "Max"]
        pdf.table(stats[cols], col_widths=[40, 18, 26, 26, 26, 26, 28])
    cat = categorical_stats(df)
    if not cat.empty:
        pdf.para("Categorical columns", 10)
        pdf.table(cat, col_widths=[36, 18, 18, 64, 22, 20])

    corr = top_correlations(df, 6)
    if not corr.empty:
        pdf.h2("4. Strongest correlations")
        pdf.table(corr, col_widths=[50, 50, 35, 45])

    if include_charts:
        figs = report_charts(df)
        if figs:
            pdf.h2("5. Visualizations")
            for fig in figs:
                pdf.image_from_fig(fig)

    pdf.h2("6. Key insights (calculated from the data)")
    for section, items in group_facts(compute_facts(df)).items():
        if section == "Dataset":
            continue
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _pdf_text(section), new_x="LMARGIN", new_y="NEXT")
        for f in items:
            pdf.bullet(_strip_md(f["text"]))
        pdf.ln(1)

    if ai_summary:
        pdf.h2("7. AI executive summary")
        pdf.para("Written by the AI from the calculated facts above.", 9, MUTED_RGB)
        for line in _strip_md(ai_summary).splitlines():
            line = line.strip()
            if not line:
                continue
            if line.startswith(("- ", "* ")):
                pdf.bullet(line[2:])
            else:
                pdf.set_font("Helvetica", "B", 10)
                pdf.multi_cell(0, 6, _pdf_text(line), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())

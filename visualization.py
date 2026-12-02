"""Plotly chart builders with one consistent visual style."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from utils.config import CHART_COLORS, COLORS
from utils.helpers import categorical_columns, datetime_columns, find_column, numeric_columns

CHART_TYPES = ["Bar", "Line", "Area", "Pie", "Scatter", "Histogram", "Box", "Heatmap"]
AGGREGATIONS = {"sum": "Total", "mean": "Average", "median": "Median", "count": "Count",
                "min": "Minimum", "max": "Maximum"}
TIME_FREQS = {"D": "Day", "W": "Week", "MS": "Month", "QS": "Quarter", "YS": "Year"}


def style(fig: go.Figure, title: str | None = None, height: int = 420) -> go.Figure:
    fig.update_layout(
        title=dict(text=title or "", font=dict(size=16, color=COLORS["text"], family="Inter"), x=0.01),
        template="plotly_white",
        colorway=CHART_COLORS,
        font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["text"], size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=10, r=24, t=56 if title else 24, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=0.99, title=None),
        hoverlabel=dict(bgcolor="white", font_size=12),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E5E7EB", title_font=dict(size=12, color=COLORS["muted"]))
    fig.update_yaxes(gridcolor="#F0F1F6", zeroline=False, title_font=dict(size=12, color=COLORS["muted"]))
    return fig


_PERIOD = {"D": "D", "W": "W", "MS": "M", "QS": "Q", "YS": "Y"}


def period_start(series: pd.Series, freq: str = "MS") -> pd.Series:
    """Map each timestamp to the start of its day/week/month/quarter/year."""
    return series.dt.to_period(_PERIOD.get(freq, "M")).dt.start_time


def aggregate(df: pd.DataFrame, by: str, value: str | None, agg: str = "sum",
              top_n: int | None = None, sort: bool = True, freq: str | None = None) -> pd.DataFrame:
    """Group ``df`` by ``by`` (bucketed by ``freq`` if it is a date) and aggregate ``value``."""
    data = df.dropna(subset=[by])
    key = by
    if freq and by in datetime_columns(df):
        key = period_start(data[by], freq).rename(by)
    if value is None or agg == "count":
        out = data.groupby(key).size().reset_index(name="Count")
        val_col = "Count"
    else:
        out = data.groupby(key)[value].agg(agg).reset_index()
        val_col = value
    if by in datetime_columns(df):
        out = out.sort_values(by)
    elif sort:
        out = out.sort_values(val_col, ascending=False)
    if top_n:
        out = out.head(top_n)
    return out


def _label(agg: str, value: str | None) -> str:
    return "Count of rows" if value is None or agg == "count" else f"{AGGREGATIONS.get(agg, agg)} {value}"


# --------------------------------------------------------------------------- charts
def bar(df, x, y=None, agg="sum", color=None, top_n=15, horizontal=False, title=None):
    if color and color != x:
        data = df.dropna(subset=[x, color])
        data = (data.groupby([x, color]).size().reset_index(name="Count") if y is None or agg == "count"
                else data.groupby([x, color])[y].agg(agg).reset_index())
        val = "Count" if y is None or agg == "count" else y
        keep = data.groupby(x)[val].sum().nlargest(top_n).index
        data = data[data[x].isin(keep)]
        fig = px.bar(data, x=val if horizontal else x, y=x if horizontal else val, color=color,
                     orientation="h" if horizontal else "v", barmode="group")
    else:
        data = aggregate(df, x, y, agg, top_n=top_n)
        val = data.columns[-1]
        fig = px.bar(data, x=val if horizontal else x, y=x if horizontal else val,
                     orientation="h" if horizontal else "v", text_auto=".3s")
        fig.update_traces(marker_color=COLORS["primary"], marker_line_width=0, textposition="outside",
                          cliponaxis=False)
        # leave headroom so the value labels outside the bars are not clipped
        top = data[val].max() if len(data) else 0
        if pd.notna(top) and top > 0 and data[val].min() >= 0:
            (fig.update_xaxes if horizontal else fig.update_yaxes)(range=[0, top * 1.15])
        if horizontal:
            fig.update_yaxes(autorange="reversed")
    return style(fig, title or f"{_label(agg, y)} by {x}")


def line(df, x, y=None, agg="sum", color=None, freq="MS", title=None, area=False):
    is_date = x in datetime_columns(df)
    if color:
        data = df.dropna(subset=[x, color]).copy()
        if is_date:
            data[x] = period_start(data[x], freq)
        data = (data.groupby([x, color]).size().reset_index(name="Count") if y is None or agg == "count"
                else data.groupby([x, color])[y].agg(agg).reset_index())
        val = data.columns[-1]
        fn = px.area if area else px.line
        fig = fn(data.sort_values(x), x=x, y=val, color=color, markers=not area)
    else:
        data = aggregate(df, x, y, agg, freq=freq if is_date else None, sort=False)
        if not is_date:
            data = data.sort_values(x)
        val = data.columns[-1]
        fn = px.area if area else px.line
        fig = fn(data, x=x, y=val, markers=not area)
        fig.update_traces(line=dict(color=COLORS["primary"], width=3))
        if area:
            fig.update_traces(fillcolor="rgba(69,39,232,0.15)")
    period = f" per {TIME_FREQS.get(freq, '').lower()}" if is_date else ""
    return style(fig, title or f"{_label(agg, y)}{period}")


def area(df, x, y=None, agg="sum", color=None, freq="MS", title=None):
    return line(df, x, y, agg, color, freq, title, area=True)


def pie(df, names, values=None, agg="sum", top_n=8, title=None):
    data = aggregate(df, names, values, agg)
    val = data.columns[-1]
    if len(data) > top_n:
        other = data.iloc[top_n:][val].sum()
        data = pd.concat([data.head(top_n), pd.DataFrame({names: ["Other"], val: [other]})])
    fig = px.pie(data, names=names, values=val, hole=0.55, color_discrete_sequence=CHART_COLORS)
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return style(fig, title or f"Share of {_label(agg, values).lower()} by {names}")


def scatter(df, x, y, color=None, size=None, trendline=True, title=None, max_points=5000):
    data = df.dropna(subset=[x, y])
    if len(data) > max_points:
        data = data.sample(max_points, random_state=0)
    fig = px.scatter(data, x=x, y=y, color=color, size=size, opacity=0.7,
                     color_discrete_sequence=CHART_COLORS)
    if not color:
        fig.update_traces(marker=dict(color=COLORS["secondary"]))
    if trendline and len(data) > 2 and data[x].nunique() > 1:
        slope, intercept = np.polyfit(data[x].astype(float), data[y].astype(float), 1)
        xs = np.linspace(data[x].min(), data[x].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name="Trend",
                                 line=dict(color=COLORS["danger"], dash="dash", width=2)))
    return style(fig, title or f"{y} vs {x}")


def histogram(df, col, bins=30, color=None, title=None):
    fig = px.histogram(df, x=col, nbins=bins, color=color, color_discrete_sequence=CHART_COLORS,
                       marginal="box")
    if not color:
        fig.update_traces(marker_color=COLORS["primary"], selector=dict(type="histogram"))
    fig.update_layout(bargap=0.05)
    return style(fig, title or f"Distribution of {col}")


def box(df, y, x=None, title=None):
    fig = px.box(df, x=x, y=y, color=x, points="outliers", color_discrete_sequence=CHART_COLORS)
    fig.update_layout(showlegend=False)
    return style(fig, title or (f"{y} by {x}" if x else f"Spread of {y}"))


def heatmap(corr: pd.DataFrame, title="Correlation matrix"):
    fig = px.imshow(corr, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
                    color_continuous_scale=[[0, "#DC2626"], [0.5, "#FFFFFF"], [1, COLORS["primary"]]])
    fig.update_xaxes(side="bottom")
    return style(fig, title, height=max(380, 60 * len(corr)))


def missing_bar(missing_df: pd.DataFrame, title="Missing values by column"):
    fig = px.bar(missing_df, x="Missing %", y="Column", orientation="h", text="Missing")
    fig.update_traces(marker_color=COLORS["warning"], textposition="outside")
    fig.update_yaxes(autorange="reversed")
    return style(fig, title, height=max(260, 34 * len(missing_df) + 80))


def build_chart(df: pd.DataFrame, kind: str, x=None, y=None, color=None, agg="sum", freq="MS",
                bins=30, top_n=15, title=None) -> go.Figure:
    """Single entry point used by the chart builder page and the AI assistant."""
    kind = kind.lower()
    if kind == "bar":
        return bar(df, x, y, agg, color, top_n, title=title)
    if kind == "line":
        return line(df, x, y, agg, color, freq, title)
    if kind == "area":
        return area(df, x, y, agg, color, freq, title)
    if kind == "pie":
        return pie(df, x, y, agg, title=title)
    if kind == "scatter":
        return scatter(df, x, y, color, title=title)
    if kind == "histogram":
        return histogram(df, x, bins, color, title)
    if kind == "box":
        return box(df, y, x, title)
    if kind == "heatmap":
        from modules.eda import correlation_matrix
        return heatmap(correlation_matrix(df), title or "Correlation matrix")
    raise ValueError(f"Unknown chart type: {kind}")


def auto_charts(df: pd.DataFrame, limit: int = 6) -> list[tuple[str, go.Figure]]:
    """Pick sensible charts for an arbitrary dataset."""
    charts: list[tuple[str, go.Figure]] = []
    nums = numeric_columns(df)
    cats = [c for c in categorical_columns(df) if 1 < df[c].nunique() <= 30]
    dates = datetime_columns(df)
    main = find_column(df, "revenue", numeric=True) or (nums[0] if nums else None)

    if dates and main:
        charts.append(("trend", line(df, dates[0], main, "sum", freq="MS")))
    if cats and main:
        charts.append(("bar", bar(df, cats[0], main, "sum", top_n=10, horizontal=True)))
    if len(cats) > 1 and main:
        charts.append(("pie", pie(df, cats[1], main, "sum")))
    elif cats:
        charts.append(("pie", pie(df, cats[0], None, "count")))
    if main:
        charts.append(("hist", histogram(df, main)))
    if len(nums) >= 2:
        other = next((n for n in nums if n != main), nums[1])
        charts.append(("scatter", scatter(df, other, main)))
    if cats and main:
        charts.append(("box", box(df, main, cats[0])))
    if not nums and cats:
        for c in cats[1:3]:
            charts.append((f"bar-{c}", bar(df, c, None, "count", top_n=10, horizontal=True)))
    return charts[:limit]

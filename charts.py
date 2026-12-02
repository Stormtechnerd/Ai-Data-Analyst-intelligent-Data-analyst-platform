"""Rendering helpers for Plotly charts inside Streamlit."""
from __future__ import annotations

import re

import plotly.graph_objects as go
import streamlit as st


def _filename(fig: go.Figure) -> str:
    title = (fig.layout.title.text or "chart") if fig.layout.title else "chart"
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")[:60] or "chart"


def show(fig: go.Figure | None, key: str | None = None) -> None:
    """Responsive chart with a PNG download button in the toolbar (camera icon)."""
    if fig is None:
        return
    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        config={
            "displaylogo": False,
            "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            "toImageButtonOptions": {"format": "png", "filename": _filename(fig), "scale": 2},
        },
    )

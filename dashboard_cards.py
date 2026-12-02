"""Reusable HTML building blocks: page headers, KPI cards, insight boxes."""
from __future__ import annotations

import html

import streamlit as st


def page_header(title: str, subtitle: str, badge: str | None = None) -> None:
    badge_html = f'<span class="badge">{html.escape(badge)}</span><br>' if badge else ""
    st.markdown(
        f'<div class="page-header">{badge_html}<h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, icon: str = "📊", note: str = "", trend: str | None = None) -> str:
    """Return the HTML for one KPI card. ``trend`` is 'up', 'down' or None."""
    note_cls = f"kpi-note {trend}" if trend in {"up", "down"} else "kpi-note"
    note_html = f'<div class="{note_cls}">{html.escape(note)}</div>' if note else ""
    return (
        f'<div class="kpi-card"><div class="kpi-top"><span class="kpi-label">{html.escape(label)}</span>'
        f'<span class="kpi-icon">{icon}</span></div>'
        f'<div class="kpi-value">{html.escape(value)}</div>{note_html}</div>'
    )


def kpi_row(cards: list[dict], per_row: int = 4) -> None:
    """Render KPI cards in responsive rows. Each dict: label, value, icon, note, trend."""
    for start in range(0, len(cards), per_row):
        chunk = cards[start:start + per_row]
        cols = st.columns(per_row)
        for col, card in zip(cols, chunk):
            col.markdown(kpi_card(**card), unsafe_allow_html=True)
        st.write("")


def section(title: str, subtitle: str | None = None) -> None:
    st.markdown(f'<div class="section-title">{html.escape(title)}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-sub">{html.escape(subtitle)}</div>', unsafe_allow_html=True)


def insight_box(text: str, kind: str = "") -> None:
    """kind: '', 'positive', 'negative', 'warning'. Text is escaped; **bold** is supported."""
    safe = html.escape(text)
    # allow simple **bold** markup produced by our own insight generators
    parts = safe.split("**")
    safe = "".join(f"<b>{p}</b>" if i % 2 else p for i, p in enumerate(parts))
    st.markdown(f'<div class="insight {kind}">{safe}</div>', unsafe_allow_html=True)


def feature_card(icon: str, title: str, text: str) -> str:
    return (
        f'<div class="feature-card"><div class="f-icon">{icon}</div>'
        f"<h4>{html.escape(title)}</h4><p>{html.escape(text)}</p></div>"
    )


def demo_notice() -> None:
    st.markdown(
        '<span class="badge badge-demo">Demo data</span> '
        '<span style="color:#6B7280;font-size:13px">These results come from the built-in sample '
        "sales dataset. Upload your own file on the <b>Upload Dataset</b> page.</span>",
        unsafe_allow_html=True,
    )

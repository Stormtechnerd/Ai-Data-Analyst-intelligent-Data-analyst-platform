"""Sidebar: brand, dataset status and AI status (navigation itself comes from st.navigation)."""
from __future__ import annotations

import html

import streamlit as st

from modules.llm_client import LLMClient
from utils.config import ASSETS_DIR
from utils.helpers import format_number


def render_brand() -> None:
    """Logo at the very top of the sidebar (and a compact icon when it is collapsed)."""
    st.logo(str(ASSETS_DIR / "logo.svg"), size="large", icon_image=str(ASSETS_DIR / "icon.svg"))


def render_status() -> None:
    df = st.session_state.get("df")
    with st.sidebar:
        if df is not None:
            name = html.escape(st.session_state.get("file_name", "dataset"))
            tag = " · demo" if st.session_state.get("is_demo") else ""
            cleaned = " · cleaned" if st.session_state.get("cleaning_log") else ""
            st.markdown(
                f'<div class="dataset-pill">📁 <b>{name}</b>'
                f'<div class="meta">{format_number(len(df))} rows · {df.shape[1]} columns{tag}{cleaned}</div></div>',
                unsafe_allow_html=True,
            )
        client = LLMClient()
        if client.available:
            st.markdown(f'<div class="dataset-pill">🟢 <b>AI connected</b><div class="meta">{html.escape(client.provider)} · '
                        f'{html.escape(client.model)}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="dataset-pill">⚪ <b>AI offline</b><div class="meta">Add OPENAI_API_KEY to '
                        'enable AI answers. Rule-based analysis still works.</div></div>',
                        unsafe_allow_html=True)

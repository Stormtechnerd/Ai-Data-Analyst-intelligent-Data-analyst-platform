"""Business Insights: grounded findings plus an optional AI executive summary."""
from __future__ import annotations

import streamlit as st

from components.dashboard_cards import demo_notice, insight_box, page_header, section
from modules.business_insights import ai_summary, compute_facts, group_facts
from modules.llm_client import AIServiceError, LLMClient
from utils.state import get_df, is_demo

SECTION_ICONS = {"Business performance": "📊", "Important patterns": "🔍", "Positive trends": "📈",
                 "Negative trends": "📉", "Potential opportunities": "🚀", "Unusual patterns": "⚠️",
                 "Recommendations": "✅", "Dataset": "🗂️"}


@st.cache_data(show_spinner=False, max_entries=10)
def _facts(_df, ds_id):
    return compute_facts(_df)


def render() -> None:
    page_header("Business Insights", "Patterns, trends, opportunities and recommendations — every statement is "
                "backed by a calculation on your data.", badge="Grounded insights")
    df = get_df()
    if is_demo():
        demo_notice()
        st.write("")
    facts = _facts(df, st.session_state.dataset_id)
    client = LLMClient()

    # ------------------------------------------------------------------ AI summary
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        c1.markdown("#### 🤖 AI executive summary")
        c1.caption("The AI receives only the calculated facts below (no raw rows) and is instructed not to add "
                   "any numbers of its own.")
        cached = st.session_state.get("ai_insights")
        if cached and cached.get("dataset_id") != st.session_state.dataset_id:
            cached = None
        if not client.available:
            c2.button("Generate", disabled=True, width="stretch", key="gen-ai")
            st.info("Add an `OPENAI_API_KEY` to generate an AI-written summary. The calculated insights below work "
                    "without it.", icon=":material/key_off:")
        elif c2.button("Regenerate" if cached else "Generate", type="primary", icon=":material/auto_awesome:",
                       width="stretch", key="gen-ai"):
            with st.spinner("Writing the summary…"):
                try:
                    text = ai_summary(facts, client)
                    st.session_state.ai_insights = {"dataset_id": st.session_state.dataset_id, "text": text}
                    cached = st.session_state.ai_insights
                except AIServiceError as exc:
                    st.error(f"AI summary failed: {exc}")
        if cached:
            st.markdown(cached["text"])

    # ------------------------------------------------------------------ computed insights
    grouped = group_facts(facts)
    left, right = st.columns(2)
    for i, (name, items) in enumerate(grouped.items()):
        with left if i % 2 == 0 else right:
            section(f"{SECTION_ICONS.get(name, '•')} {name}")
            for f in items:
                insight_box(f["text"], f["kind"])

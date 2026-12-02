"""AI Data Assistant: chat with your data."""
from __future__ import annotations

import json

import streamlit as st

from components.charts import show
from components.dashboard_cards import demo_notice, page_header
from modules.ai_assistant import ChatAnswer, answer_question
from modules.llm_client import LLMClient
from utils.state import get_df, is_demo

EXAMPLES = [
    "What is the average sales revenue?",
    "Which product generated the highest revenue?",
    "Show monthly sales trends.",
    "Which category has the highest profit?",
    "Are there any unusual patterns in this dataset?",
    "What are the top five performing products?",
    "Compare sales across different regions.",
    "Give me three important insights from this dataset.",
]


def _render_answer(ans: ChatAnswer, idx: int) -> None:
    badge = "🤖 AI" if ans.mode == "ai" else "⚙️ Rule-based (offline)"
    st.caption(badge)
    if ans.notice:
        st.warning(ans.notice, icon=":material/info:")
    st.markdown(ans.text)
    if ans.result is None:
        return
    show(ans.result.figure, key=f"chat-fig-{idx}")
    with st.expander("Data behind this answer"):
        if ans.result.value is not None:
            st.metric(ans.result.title, f"{ans.result.value:,}" if isinstance(ans.result.value, (int, float))
                      else str(ans.result.value))
        if ans.result.table is not None:
            st.dataframe(ans.result.table, width="stretch", hide_index=True)
        st.caption(f"Computed with pandas on {ans.result.rows_used:,} rows: {ans.result.description}")
    with st.expander("How this was calculated (validated query plan)"):
        st.code(json.dumps(ans.plan, indent=2, default=str), language="json")


def render() -> None:
    page_header("AI Data Assistant", "Ask questions in plain English. Every number is calculated from your data "
                "— the AI plans the analysis and explains it, but never invents results.", badge="Chat with your data")
    df = get_df()
    client = LLMClient()
    history: list[dict] = st.session_state.setdefault("chat_history", [])

    top = st.columns([3, 1.2, 1])
    with top[0]:
        if is_demo():
            demo_notice()
        if not client.available:
            st.info("**Offline mode** — no OpenAI API key found. Questions are answered by a built-in rule-based "
                    "engine (still computed from real data). Add `OPENAI_API_KEY` to `.env` or Streamlit secrets "
                    "for full natural-language understanding.", icon=":material/key_off:")
    with top[1]:
        share = st.toggle("Share category labels with AI", value=True, disabled=not client.available,
                          help="When on, up to 8 example values of low-cardinality text columns (e.g. region names) "
                               "are sent with the column list so the AI can build filters. Raw rows are never sent.")
    with top[2]:
        if st.button("Clear chat", icon=":material/delete_sweep:", width="stretch", disabled=not history):
            st.session_state.chat_history = []
            st.rerun()

    if not history:
        st.markdown("**Try one of these:**")
        cols = st.columns(4)
        for i, q in enumerate(EXAMPLES):
            if cols[i % 4].button(q, key=f"ex-{i}", width="stretch"):
                st.session_state.pending_question = q
                st.rerun()

    for i, turn in enumerate(history):
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(turn["question"])
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            _render_answer(turn["answer"], i)

    question = st.chat_input("Ask a question about your data…") or st.session_state.pop("pending_question", None)
    if question:
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(question)
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            with st.spinner("Analysing your data…"):
                ans = answer_question(
                    question, df,
                    history=[{"question": t["question"], "plan": t["answer"].plan} for t in history],
                    client=client if client.available else None,
                    share_values=share,
                )
            _render_answer(ans, len(history))
        history.append({"question": question, "answer": ans})

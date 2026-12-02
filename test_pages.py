"""Smoke tests: every page renders without raising, on the sample data, in offline mode."""
from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

PAGES = ["dashboard", "upload", "cleaning", "eda", "assistant", "visualizations", "sales", "insights", "export"]


def _page_script(page: str) -> None:
    import importlib

    from utils.state import init_state

    init_state()
    importlib.import_module(f"views.{page}").render()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_function(_page_script, args=(page,), default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def test_full_app_renders(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_file("../app.py", default_timeout=60)
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def test_assistant_answers_example_question(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_function(_page_script, args=("assistant",), default_timeout=60)
    at.run()
    at.chat_input[0].set_value("Which category has the highest profit?").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Electronics" in text


def test_cleaning_preview_and_apply(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    at = AppTest.from_function(_page_script, args=("cleaning",), default_timeout=60)
    at.run()
    rows_before = len(at.session_state.df)
    at.button(key="FormSubmitter:cleaning-options-Preview cleaning").click().run()
    assert not at.exception
    assert at.session_state.cleaning_preview is not None
    assert len(at.session_state.df) == rows_before          # nothing applied yet
    next(b for b in at.button if b.label == "Apply changes").click().run()
    assert not at.exception
    assert len(at.session_state.df) < rows_before           # duplicates removed after confirm
    assert len(at.session_state.df_original) == rows_before  # original untouched

"""Central configuration: theme colours, limits and secret lookup.

API keys are never hard-coded. They are read from (in order):
1. Streamlit secrets (``.streamlit/secrets.toml`` or the Streamlit Cloud dashboard)
2. Environment variables (optionally loaded from a local ``.env`` file)
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

# --------------------------------------------------------------------------- paths
ROOT_DIR = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT_DIR / "assets"
SAMPLE_DATA_PATH = ROOT_DIR / "sample_data" / "sales_data.csv"

APP_NAME = "AI Data Analyst"
APP_TAGLINE = "Turn raw data into decisions in seconds"

# --------------------------------------------------------------------------- theme
COLORS = {
    "primary": "#4527E8",
    "secondary": "#6C63FF",
    "background": "#F8F9FC",
    "card": "#FFFFFF",
    "text": "#171717",
    "muted": "#6B7280",
    "success": "#16A34A",
    "danger": "#DC2626",
    "warning": "#D97706",
}

# Categorical palette for charts (indigo/purple first, then distinguishable hues)
CHART_COLORS = [
    "#4527E8", "#6C63FF", "#22B8CF", "#F59F00", "#E64980",
    "#40C057", "#7950F2", "#FD7E14", "#15AABF", "#868E96",
]

# --------------------------------------------------------------------------- limits
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_MB = 200
MAX_ROWS_WARNING = 1_000_000      # warn the user above this many rows
PREVIEW_ROWS = 10
MAX_CHAT_RESULT_ROWS = 50         # rows of a computed result shown / sent to the LLM
MAX_CATEGORY_SAMPLES = 8          # example values per text column shared with the LLM

# --------------------------------------------------------------------------- AI
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
OPENAI_TIMEOUT_SECONDS = 45


def _read_secret(name: str) -> str | None:
    """Read a secret from Streamlit secrets first, then from the environment."""
    try:
        import streamlit as st

        if name in st.secrets:
            value = st.secrets[name]
            return str(value) if value else None
    except Exception:  # no secrets.toml, or not running inside Streamlit
        pass
    value = os.getenv(name)
    return value or None


def get_openai_api_key() -> str | None:
    return _read_secret("OPENAI_API_KEY")


def get_openai_model() -> str:
    return _read_secret("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL


def get_openai_base_url() -> str | None:
    """Optional: any OpenAI-compatible endpoint (e.g. Google Gemini, Groq, a local server)."""
    return _read_secret("OPENAI_BASE_URL")

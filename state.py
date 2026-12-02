"""Session-state helpers so every page reads the dataset the same way.

Keys
----
df_original : the dataset exactly as uploaded (never modified)
df          : the working dataset (original, or cleaned after the user confirms)
file_name   : display name of the dataset
is_demo     : True while the built-in sample dataset is in use
cleaning_log: list of cleaning steps that were applied to ``df``
dataset_id  : random id, renewed whenever the data changes (cache key, chat reset)
"""
from __future__ import annotations

import uuid

import pandas as pd
import streamlit as st

from modules.data_loader import load_sample


@st.cache_data(show_spinner=False)
def sample_dataset() -> pd.DataFrame:
    return load_sample()


def init_state() -> None:
    if "df" not in st.session_state:
        set_dataset(sample_dataset(), "sales_data.csv (sample)", is_demo=True)


def set_dataset(df: pd.DataFrame, file_name: str, is_demo: bool = False) -> None:
    st.session_state.df_original = df
    st.session_state.df = df.copy()
    st.session_state.file_name = file_name
    st.session_state.is_demo = is_demo
    st.session_state.cleaning_log = []
    st.session_state.dataset_id = uuid.uuid4().hex
    # results that belong to the previous dataset
    for key in ("chat_history", "ai_insights", "cleaning_preview"):
        st.session_state.pop(key, None)


def apply_cleaned(df: pd.DataFrame, log: list[str]) -> None:
    st.session_state.df = df
    st.session_state.cleaning_log = st.session_state.get("cleaning_log", []) + log
    st.session_state.dataset_id = uuid.uuid4().hex
    st.session_state.pop("ai_insights", None)


def reset_to_original() -> None:
    st.session_state.df = st.session_state.df_original.copy()
    st.session_state.cleaning_log = []
    st.session_state.dataset_id = uuid.uuid4().hex
    st.session_state.pop("ai_insights", None)


def get_df() -> pd.DataFrame:
    init_state()
    return st.session_state.df


def is_demo() -> bool:
    return bool(st.session_state.get("is_demo", False))

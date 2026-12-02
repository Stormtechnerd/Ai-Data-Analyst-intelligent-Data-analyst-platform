"""Small, dependency-free helpers shared across modules."""
from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd

# Keywords used to recognise common business columns (lower-case, matched on normalised names)
COLUMN_KEYWORDS: dict[str, list[str]] = {
    "date": ["order date", "date", "orderdate", "order_date", "timestamp", "time", "month", "day"],
    "revenue": ["revenue", "sales", "amount", "total", "turnover", "income", "price total"],
    "profit": ["profit", "margin", "earnings", "net income"],
    "quantity": ["quantity", "qty", "units", "volume", "count"],
    "unit_price": ["unit price", "unit_price", "price"],
    "category": ["category", "segment", "type", "department", "class"],
    "region": ["region", "state", "country", "city", "territory", "area", "location", "market"],
    "product": ["product", "item", "sku", "product name", "model"],
    "customer": ["customer", "client", "customer name", "buyer"],
    "order_id": ["order id", "order_id", "orderid", "invoice", "transaction id", "id"],
}


def normalise(name: str) -> str:
    """'Order_Date ' -> 'order date' for fuzzy matching."""
    return re.sub(r"[\s_\-]+", " ", str(name)).strip().lower()


def format_number(value: float | int | None, decimals: int = 2) -> str:
    """Compact human-readable number: 1234567 -> 1.23M."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "—"
    sign = "-" if value < 0 else ""
    value = abs(float(value))
    for unit, div in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if value >= div:
            return f"{sign}{value / div:.{decimals}f}{unit}"
    if value.is_integer():
        return f"{sign}{int(value):,}"
    return f"{sign}{value:,.{decimals}f}"


def format_bytes(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def datetime_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]


def categorical_columns(df: pd.DataFrame) -> list[str]:
    """Text / category / boolean columns (everything that is not numeric or datetime)."""
    num, dt = set(numeric_columns(df)), set(datetime_columns(df))
    return [c for c in df.columns if c not in num and c not in dt]


def parse_date_columns(df: pd.DataFrame, min_success: float = 0.9) -> pd.DataFrame:
    """Convert text columns that look like dates into datetime64 (returns a copy)."""
    df = df.copy()
    for col in df.columns:
        if not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
            continue
        sample = df[col].dropna().astype(str).head(200)
        if sample.empty:
            continue
        # cheap pre-check: must contain digits and a date separator
        if not sample.str.contains(r"\d{1,4}[-/.]\d{1,2}", regex=True).mean() > 0.8:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().sum() >= min_success * df[col].notna().sum():
            df[col] = parsed
    return df


def find_column(df: pd.DataFrame, role: str, numeric: bool | None = None) -> str | None:
    """Best guess for the column that plays ``role`` (e.g. 'revenue', 'region')."""
    keywords = COLUMN_KEYWORDS.get(role, [role])
    candidates = list(df.columns)
    if numeric is True:
        candidates = numeric_columns(df)
    elif numeric is False:
        candidates = [c for c in df.columns if c not in numeric_columns(df)]
    if role == "date":
        candidates = datetime_columns(df) or candidates

    norm = {c: normalise(c) for c in candidates}
    # 1) exact match, 2) column contains keyword as a whole word, in keyword priority order
    for kw in keywords:
        for col, n in norm.items():
            if n == kw:
                return col
    for kw in keywords:
        pattern = re.compile(rf"\b{re.escape(kw)}\b")
        for col, n in norm.items():
            if pattern.search(n):
                return col
    return None


def safe_mode(series: pd.Series):
    mode = series.mode(dropna=True)
    return mode.iloc[0] if not mode.empty else None


def to_python(value):
    """Convert numpy / pandas scalars into JSON-friendly Python values."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else round(float(value), 4)
    if isinstance(value, (pd.Timestamp,)):
        return value.strftime("%Y-%m-%d")
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NaT or (isinstance(value, float) and np.isnan(value)):
        return None
    return value


def df_to_records(df: pd.DataFrame, limit: int = 50) -> list[dict]:
    out = []
    for row in df.head(limit).to_dict(orient="records"):
        out.append({str(k): to_python(v) for k, v in row.items()})
    return out

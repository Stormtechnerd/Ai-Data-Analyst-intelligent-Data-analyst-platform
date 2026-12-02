"""Loading, validating and describing datasets.

Pure functions (no Streamlit calls) so they can be unit-tested; the app wraps the
expensive ones in ``st.cache_data``.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import pandas as pd

from utils.config import SAMPLE_DATA_PATH
from utils.helpers import (
    categorical_columns,
    datetime_columns,
    numeric_columns,
    parse_date_columns,
    to_python,
)
from utils.validation import ValidationError, validate_dataframe, validate_upload

_ENCODINGS = ("utf-8", "utf-8-sig", "cp1252", "latin-1")


@dataclass
class LoadResult:
    df: pd.DataFrame
    warnings: list[str] = field(default_factory=list)
    sheets: list[str] = field(default_factory=list)


def _clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    cols, seen = [], {}
    for i, c in enumerate(df.columns):
        name = str(c).strip() or f"Column {i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        cols.append(name)
    df.columns = cols
    return df


def _decode(data: bytes) -> str:
    for enc in _ENCODINGS:
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    raise ValidationError("Could not detect the text encoding of this CSV file.")


def _sniff_separator(text_sample: str) -> str:
    try:
        return csv.Sniffer().sniff(text_sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def list_excel_sheets(data: bytes, file_name: str) -> list[str]:
    engine = "xlrd" if file_name.lower().endswith(".xls") else "openpyxl"
    try:
        return list(pd.ExcelFile(io.BytesIO(data), engine=engine).sheet_names)
    except Exception as exc:  # corrupted workbook
        raise ValidationError(f"Could not open the Excel workbook: {exc}") from exc


def read_file(data: bytes, file_name: str, sheet: str | int | None = 0) -> LoadResult:
    """Parse uploaded bytes into a DataFrame, raising ``ValidationError`` with a clear message."""
    check = validate_upload(file_name, data)
    sheets: list[str] = []
    try:
        if check.extension == ".csv":
            text = _decode(data)
            sep = _sniff_separator(text[:65536])
            df = pd.read_csv(io.StringIO(text), sep=sep, low_memory=False)
        else:
            sheets = list_excel_sheets(data, file_name)
            engine = "xlrd" if check.extension == ".xls" else "openpyxl"
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet if sheet is not None else 0, engine=engine)
    except ValidationError:
        raise
    except pd.errors.EmptyDataError as exc:
        raise ValidationError("The file has no data.") from exc
    except pd.errors.ParserError as exc:
        raise ValidationError(f"The CSV file is malformed and could not be parsed ({exc}).") from exc
    except Exception as exc:
        raise ValidationError(f"The file could not be read. It may be corrupted. Details: {exc}") from exc

    df = _clean_column_names(df)
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    warnings = validate_dataframe(df)
    df = parse_date_columns(df)
    return LoadResult(df=df, warnings=warnings, sheets=sheets)


def load_sample() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_DATA_PATH)
    return parse_date_columns(df)


# --------------------------------------------------------------------------- descriptions
def dataset_overview(df: pd.DataFrame) -> dict:
    total_cells = int(df.shape[0] * df.shape[1]) or 1
    missing = int(df.isna().sum().sum())
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "missing": missing,
        "missing_pct": round(100 * missing / total_cells, 2),
        "duplicates": int(df.duplicated().sum()),
        "numeric": len(numeric_columns(df)),
        "categorical": len(categorical_columns(df)),
        "datetime": len(datetime_columns(df)),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
    }


def column_kind(df: pd.DataFrame, col: str) -> str:
    if col in datetime_columns(df):
        return "Date/Time"
    if col in numeric_columns(df):
        return "Numeric"
    if pd.api.types.is_bool_dtype(df[col]):
        return "Boolean"
    return "Categorical"


def schema_info(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df) or 1
    for col in df.columns:
        s = df[col]
        non_null = s.dropna()
        rows.append({
            "Column": col,
            "Type": column_kind(df, col),
            "Pandas dtype": str(s.dtype),
            "Non-null": int(s.notna().sum()),
            "Missing": int(s.isna().sum()),
            "Missing %": round(100 * s.isna().sum() / n, 2),
            "Unique": int(s.nunique(dropna=True)),
            "Example": str(to_python(non_null.iloc[0])) if not non_null.empty else "—",
        })
    return pd.DataFrame(rows)

"""Input validation for uploaded files and loaded data frames."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from utils.config import ALLOWED_EXTENSIONS, MAX_FILE_SIZE_MB

# Magic bytes used to detect files whose extension lies about their content
_XLSX_MAGIC = b"PK\x03\x04"                     # zip container
_XLS_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # OLE2 compound file


class ValidationError(ValueError):
    """Raised with a user-friendly message when input is not acceptable."""


@dataclass
class FileCheck:
    extension: str
    size_mb: float


def validate_upload(file_name: str, data: bytes) -> FileCheck:
    """Check extension, size and file signature before parsing."""
    ext = Path(file_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise ValidationError(
            f"Unsupported file type '{ext or 'none'}'. Please upload a CSV, XLSX or XLS file."
        )
    size_mb = len(data) / (1024 * 1024)
    if size_mb == 0:
        raise ValidationError("The file is empty.")
    if size_mb > MAX_FILE_SIZE_MB:
        raise ValidationError(
            f"The file is {size_mb:.1f} MB; the limit is {MAX_FILE_SIZE_MB} MB."
        )

    head = data[:8]
    if ext == ".xlsx" and not head.startswith(_XLSX_MAGIC):
        raise ValidationError("This .xlsx file appears to be corrupted or is not a real Excel file.")
    if ext == ".xls" and not head.startswith(_XLS_MAGIC):
        raise ValidationError("This .xls file appears to be corrupted or is not a real Excel 97-2003 file.")
    if ext == ".csv":
        if head.startswith(_XLSX_MAGIC) or head.startswith(_XLS_MAGIC):
            raise ValidationError("This file is an Excel workbook renamed to .csv. Upload it as .xlsx/.xls.")
        if b"\x00" in data[:4096] and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
            raise ValidationError("This CSV file contains binary data and cannot be read as text.")
    return FileCheck(extension=ext, size_mb=size_mb)


def validate_dataframe(df: pd.DataFrame) -> list[str]:
    """Raise for unusable data; return a list of non-fatal warnings."""
    if df is None or df.empty or df.shape[1] == 0:
        raise ValidationError("No data was found in the file (it has no rows or no columns).")
    if df.dropna(how="all").empty:
        raise ValidationError("Every cell in the file is empty.")

    warnings: list[str] = []
    unnamed = [c for c in df.columns if str(c).startswith("Unnamed")]
    if unnamed:
        warnings.append(f"{len(unnamed)} column(s) have no header and were named automatically.")
    if df.columns.duplicated().any():
        warnings.append("Some column names were duplicated and have been made unique.")
    if df.shape[1] == 1:
        warnings.append("Only one column was detected — check that the file uses commas or semicolons as separators.")
    return warnings

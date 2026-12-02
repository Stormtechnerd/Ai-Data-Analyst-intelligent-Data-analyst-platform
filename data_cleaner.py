"""Data cleaning: missing values, duplicates, outliers and normalisation.

``clean`` never mutates its input. The UI shows its output as a *preview* and only
replaces the working dataset after the user confirms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from utils.helpers import categorical_columns, datetime_columns, numeric_columns, safe_mode

NUMERIC_STRATEGIES = {
    "none": "Leave as is",
    "median": "Fill with median (robust to outliers)",
    "mean": "Fill with mean",
    "zero": "Fill with 0",
    "drop": "Drop rows with missing numbers",
}
CATEGORICAL_STRATEGIES = {
    "none": "Leave as is",
    "mode": "Fill with most frequent value",
    "unknown": "Fill with 'Unknown'",
    "drop": "Drop rows with missing text",
}
OUTLIER_METHODS = {"none": "Do not treat outliers", "iqr": "IQR rule (1.5 × IQR)", "zscore": "Z-score (|z| > 3)"}
OUTLIER_ACTIONS = {"cap": "Cap to the allowed range (winsorize)", "remove": "Remove rows containing outliers"}
NORMALIZE_METHODS = {"none": "No scaling", "minmax": "Min-Max scaling (0 to 1)", "standard": "Standardize (mean 0, std 1)"}


# --------------------------------------------------------------------------- detection
def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df) or 1
    miss = df.isna().sum()
    out = pd.DataFrame({
        "Column": miss.index,
        "Missing": miss.values.astype(int),
        "Missing %": (100 * miss.values / n).round(2),
        "Type": ["Numeric" if c in numeric_columns(df) else "Date/Time" if c in datetime_columns(df)
                 else "Categorical" for c in miss.index],
    })
    return out[out["Missing"] > 0].sort_values("Missing", ascending=False).reset_index(drop=True)


def iqr_bounds(series: pd.Series, k: float = 1.5) -> tuple[float, float]:
    s = series.dropna()
    if s.empty:
        return (np.nan, np.nan)
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def zscore_bounds(series: pd.Series, threshold: float = 3.0) -> tuple[float, float]:
    s = series.dropna()
    if s.empty or s.std(ddof=0) == 0:
        return (float(s.min()) if not s.empty else np.nan, float(s.max()) if not s.empty else np.nan)
    mu, sd = s.mean(), s.std(ddof=0)
    return float(mu - threshold * sd), float(mu + threshold * sd)


def outlier_mask(series: pd.Series, method: str = "iqr") -> pd.Series:
    lo, hi = iqr_bounds(series) if method == "iqr" else zscore_bounds(series)
    if np.isnan(lo):
        return pd.Series(False, index=series.index)
    return (series < lo) | (series > hi)


def outlier_summary(df: pd.DataFrame, method: str = "iqr") -> pd.DataFrame:
    rows = []
    for col in numeric_columns(df):
        s = df[col]
        if s.nunique(dropna=True) < 3:
            continue
        lo, hi = iqr_bounds(s) if method == "iqr" else zscore_bounds(s)
        mask = outlier_mask(s, method)
        rows.append({
            "Column": col,
            "Outliers": int(mask.sum()),
            "Outlier %": round(100 * mask.sum() / max(s.notna().sum(), 1), 2),
            "Lower bound": round(lo, 3),
            "Upper bound": round(hi, 3),
            "Min": round(float(s.min()), 3),
            "Max": round(float(s.max()), 3),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- cleaning
@dataclass
class CleaningOptions:
    remove_duplicates: bool = True
    drop_columns_missing_above: float | None = None   # percent, e.g. 60 -> drop cols with >60% missing
    numeric_strategy: str = "median"
    categorical_strategy: str = "mode"
    drop_missing_dates: bool = False
    outlier_method: str = "none"
    outlier_action: str = "cap"
    outlier_columns: list[str] = field(default_factory=list)
    normalize_method: str = "none"
    normalize_columns: list[str] = field(default_factory=list)


@dataclass
class CleaningResult:
    df: pd.DataFrame
    log: list[str]
    rows_before: int
    rows_after: int
    missing_before: int
    missing_after: int


def clean(df: pd.DataFrame, opts: CleaningOptions) -> CleaningResult:
    out = df.copy()
    log: list[str] = []
    rows_before, missing_before = len(out), int(out.isna().sum().sum())

    # 1) drop very sparse columns
    if opts.drop_columns_missing_above is not None:
        pct = out.isna().mean() * 100
        to_drop = pct[pct > opts.drop_columns_missing_above].index.tolist()
        if to_drop:
            out = out.drop(columns=to_drop)
            log.append(f"Dropped {len(to_drop)} column(s) with more than "
                       f"{opts.drop_columns_missing_above:.0f}% missing: {', '.join(to_drop)}")

    # 2) duplicates
    if opts.remove_duplicates:
        n_dup = int(out.duplicated().sum())
        if n_dup:
            out = out.drop_duplicates().reset_index(drop=True)
            log.append(f"Removed {n_dup} duplicate row(s).")

    # 3) missing numeric values
    num_cols = [c for c in numeric_columns(out) if out[c].isna().any()]
    if num_cols and opts.numeric_strategy != "none":
        if opts.numeric_strategy == "drop":
            before = len(out)
            out = out.dropna(subset=num_cols).reset_index(drop=True)
            log.append(f"Dropped {before - len(out)} row(s) with missing numeric values.")
        else:
            for c in num_cols:
                n_missing = int(out[c].isna().sum())
                if opts.numeric_strategy == "mean":
                    value = out[c].mean()
                elif opts.numeric_strategy == "median":
                    value = out[c].median()
                else:
                    value = 0
                if pd.api.types.is_integer_dtype(out[c]) and not float(value).is_integer():
                    value = round(float(value))
                out[c] = out[c].fillna(value)
                log.append(f"Filled {n_missing} missing value(s) in '{c}' with "
                           f"{opts.numeric_strategy} ({round(float(value), 4)}).")

    # 4) missing categorical values
    cat_cols = [c for c in categorical_columns(out) if out[c].isna().any()]
    if cat_cols and opts.categorical_strategy != "none":
        if opts.categorical_strategy == "drop":
            before = len(out)
            out = out.dropna(subset=cat_cols).reset_index(drop=True)
            log.append(f"Dropped {before - len(out)} row(s) with missing text values.")
        else:
            for c in cat_cols:
                n_missing = int(out[c].isna().sum())
                # For name/ID-like columns (many distinct values) the mode is meaningless,
                # e.g. filling missing customers with one real customer's name.
                high_cardinality = out[c].nunique(dropna=True) > max(50, 0.2 * len(out))
                use_mode = opts.categorical_strategy == "mode" and not high_cardinality
                value = safe_mode(out[c]) if use_mode else "Unknown"
                if value is None:
                    value = "Unknown"
                out[c] = out[c].fillna(value)
                note = " (too many distinct values for a meaningful mode)" if \
                    opts.categorical_strategy == "mode" and high_cardinality else ""
                log.append(f"Filled {n_missing} missing value(s) in '{c}' with '{value}'{note}.")

    # 5) missing dates
    if opts.drop_missing_dates:
        dt_cols = [c for c in datetime_columns(out) if out[c].isna().any()]
        if dt_cols:
            before = len(out)
            out = out.dropna(subset=dt_cols).reset_index(drop=True)
            log.append(f"Dropped {before - len(out)} row(s) with missing dates.")

    # 6) outliers
    if opts.outlier_method != "none":
        cols = [c for c in opts.outlier_columns if c in numeric_columns(out)]
        if opts.outlier_action == "remove":
            mask = pd.Series(False, index=out.index)
            for c in cols:
                mask |= outlier_mask(out[c], opts.outlier_method).fillna(False)
            if mask.any():
                out = out[~mask].reset_index(drop=True)
                log.append(f"Removed {int(mask.sum())} row(s) with outliers "
                           f"({opts.outlier_method.upper()}) in: {', '.join(cols)}.")
        else:
            for c in cols:
                lo, hi = (iqr_bounds(out[c]) if opts.outlier_method == "iqr" else zscore_bounds(out[c]))
                n_out = int(((out[c] < lo) | (out[c] > hi)).sum())
                if n_out:
                    clipped = out[c].clip(lower=lo, upper=hi)
                    if pd.api.types.is_integer_dtype(out[c]):
                        out[c] = clipped.astype(float)
                    else:
                        out[c] = clipped
                    log.append(f"Capped {n_out} outlier(s) in '{c}' to [{lo:,.2f}, {hi:,.2f}].")

    # 7) normalisation
    if opts.normalize_method != "none" and opts.normalize_columns:
        cols = [c for c in opts.normalize_columns if c in numeric_columns(out)]
        if cols:
            scaler = MinMaxScaler() if opts.normalize_method == "minmax" else StandardScaler()
            values = out[cols].astype(float)
            mask = values.notna().all(axis=1)
            if mask.any():
                scaled = scaler.fit_transform(values[mask])
                out[cols] = out[cols].astype(float)
                out.loc[mask, cols] = scaled
                log.append(f"Applied {NORMALIZE_METHODS[opts.normalize_method].lower()} to: {', '.join(cols)}.")

    if not log:
        log.append("No changes were needed with the selected options.")
    return CleaningResult(
        df=out, log=log, rows_before=rows_before, rows_after=len(out),
        missing_before=missing_before, missing_after=int(out.isna().sum().sum()),
    )

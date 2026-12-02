"""Chat-with-your-data: natural-language questions answered from real dataset values.

How it stays safe and truthful
------------------------------
1. PLAN  – The LLM (or the offline rule-based planner) turns the question into a small
           JSON *query plan* that may only use whitelisted operations, aggregations
           and filter operators. No code is generated or executed.
2. CHECK – ``validate_plan`` rejects unknown columns, operations and operators.
3. RUN   – ``execute_plan`` computes the answer with pandas on the actual data.
4. TELL  – The LLM explains ONLY the computed result; the result table is always shown
           next to the explanation so the user can verify it.

Only the schema (column names, types, ranges and a few category labels) is sent to the
model for planning — never the raw rows.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from modules import visualization as viz
from modules.business_insights import SECTION_ORDER, compute_facts, facts_as_text
from modules.data_cleaner import outlier_summary
from modules.eda import correlation_matrix, descriptive_stats, top_correlations
from modules.llm_client import AIServiceError, LLMClient
from utils.config import COLORS, MAX_CATEGORY_SAMPLES, MAX_CHAT_RESULT_ROWS
from utils.helpers import (
    COLUMN_KEYWORDS,
    categorical_columns,
    datetime_columns,
    df_to_records,
    find_column,
    format_number,
    normalise,
    numeric_columns,
    to_python,
)

# --------------------------------------------------------------------------- whitelist
OPERATIONS = {
    "aggregate": "One number for the whole (filtered) dataset: column + agg.",
    "group": "Aggregate a column per group: group_by + column + agg + sort + top_n.",
    "time_series": "Aggregate over time: date_column + column + agg + freq.",
    "value_counts": "How often each value of a column appears: column + top_n.",
    "top_rows": "Rows with the highest/lowest value of sort_by: sort_by + ascending + top_n.",
    "distribution": "Statistics and histogram of one numeric column: column.",
    "correlation": "Correlations between numeric columns (optional: columns).",
    "outliers": "Unusual values via the IQR rule (optional: column).",
    "describe": "Overview statistics of the whole dataset.",
    "insights": "Key insights, unusual patterns or a summary of the dataset.",
}
AGGS = {"sum", "mean", "median", "min", "max", "count", "nunique", "std"}
FREQS = {"D", "W", "MS", "QS", "YS"}
FILTER_OPS = {"==", "!=", ">", ">=", "<", "<=", "in", "not in", "contains", "between"}
CHARTS = {"bar", "line", "area", "pie", "scatter", "histogram", "box", "heatmap", "none"}
MAX_TOP_N = 100


class PlanError(ValueError):
    """The plan is invalid or cannot be answered with the available columns."""


@dataclass
class AnalysisResult:
    title: str
    description: str                     # what was computed, in words
    value: object = None                 # single-number answers
    table: pd.DataFrame | None = None
    figure: go.Figure | None = None
    facts_text: str = ""                 # extra grounded facts (insights / describe)
    rows_used: int = 0


@dataclass
class ChatAnswer:
    text: str
    result: AnalysisResult | None = None
    plan: dict = field(default_factory=dict)
    mode: str = "ai"                     # "ai" or "rules"
    notice: str | None = None
    answerable: bool = True


# --------------------------------------------------------------------------- schema context
def schema_context(df: pd.DataFrame, share_values: bool = True) -> str:
    """Compact description of the dataset for the planner (no raw rows)."""
    lines = [f"Rows: {len(df)}", "Columns:"]
    for col in df.columns:
        s = df[col]
        if col in datetime_columns(df):
            d = s.dropna()
            rng = f"{d.min():%Y-%m-%d} to {d.max():%Y-%m-%d}" if not d.empty else "empty"
            lines.append(f'- "{col}" (date) range {rng}')
        elif col in numeric_columns(df):
            d = s.dropna()
            rng = f"min {to_python(d.min())}, max {to_python(d.max())}" if not d.empty else "empty"
            lines.append(f'- "{col}" (numeric) {rng}')
        else:
            nunique = s.nunique(dropna=True)
            desc = f'- "{col}" (text) {nunique} unique values'
            if share_values and nunique <= 30:
                vals = [str(v) for v in s.dropna().value_counts().index[:MAX_CATEGORY_SAMPLES]]
                desc += f"; e.g. {json.dumps(vals, ensure_ascii=False)}"
            lines.append(desc)
    return "\n".join(lines)


PLANNER_PROMPT = """You convert a user's question about a dataset into a JSON query plan.
You never answer the question yourself and never write code.

DATASET SCHEMA
{schema}

ALLOWED OPERATIONS
{operations}

JSON FORMAT (return only this object)
{{
  "answerable": true | false,
  "reason": "why it cannot be answered (only if answerable is false)",
  "operation": one of {ops},
  "column": "numeric column to measure, or null for counting rows",
  "agg": one of {aggs},
  "group_by": "column to group by (group)",
  "date_column": "date column (time_series)",
  "freq": one of {freqs}  (D=day, W=week, MS=month, QS=quarter, YS=year),
  "sort": "desc" | "asc",
  "top_n": integer (default 10, max {max_n}),
  "sort_by": "column (top_rows)",
  "ascending": false,
  "columns": ["optional list of columns"],
  "filters": [{{"column": "...", "op": one of {filter_ops}, "value": ...}}],
  "chart": one of {charts},
  "title": "short title for the result"
}}

RULES
- Use column names EXACTLY as written in the schema.
- If the question needs data the schema does not contain, set "answerable": false and explain which data is missing.
- "highest / top / best / most" -> group with sort "desc"; "lowest / worst / least" -> sort "asc".
- For "which X has the highest/lowest ..." use top_n 10 so the answer has context; use a smaller top_n only when the user asks for a specific number (e.g. "top 5").
- "average" -> mean, "total" -> sum, "how many" -> count (column null) or nunique.
- Trends, "monthly", "over time" -> time_series with a suitable freq and a line chart.
- "compare X across Y" -> group by Y with a bar chart.
- Unusual patterns / anomalies -> outliers (or insights for a general question).
- "insights", "summary", "what stands out" -> insights.
- Filter values for text columns must match values from the schema examples where possible.
- Pick a chart that suits the result ("none" for a single number).
- For follow-up questions, use the conversation context to resolve references like "it" or "those"."""


def _planner_messages(question: str, schema: str, history: list[dict]) -> list[dict]:
    system = PLANNER_PROMPT.format(
        schema=schema,
        operations="\n".join(f"- {k}: {v}" for k, v in OPERATIONS.items()),
        ops=sorted(OPERATIONS), aggs=sorted(AGGS), freqs=sorted(FREQS), max_n=MAX_TOP_N,
        filter_ops=sorted(FILTER_OPS), charts=sorted(CHARTS),
    )
    messages = [{"role": "system", "content": system}]
    for turn in history[-3:]:   # short memory for follow-ups
        messages.append({"role": "user", "content": turn["question"]})
        messages.append({"role": "assistant", "content": json.dumps(turn.get("plan", {}))})
    messages.append({"role": "user", "content": question})
    return messages


# --------------------------------------------------------------------------- validation
def _resolve_column(df: pd.DataFrame, name) -> str | None:
    if name is None or name == "":
        return None
    if not isinstance(name, str):
        raise PlanError(f"Invalid column reference: {name!r}")
    if name in df.columns:
        return name
    target = normalise(name)
    for c in df.columns:
        if normalise(c) == target:
            return c
    raise PlanError(f"The dataset has no column called '{name}'.")


def validate_plan(plan: dict, df: pd.DataFrame) -> dict:
    """Return a cleaned copy of ``plan`` or raise ``PlanError``."""
    if not isinstance(plan, dict):
        raise PlanError("The plan is not a JSON object.")
    if plan.get("answerable") is False:
        raise PlanError(str(plan.get("reason") or "This question cannot be answered with the available columns."))

    op = plan.get("operation")
    if op not in OPERATIONS:
        raise PlanError(f"Unsupported operation '{op}'.")
    p: dict = {"operation": op, "title": str(plan.get("title") or "")[:120]}

    nums, dates = numeric_columns(df), datetime_columns(df)
    agg = plan.get("agg") or ("count" if plan.get("column") in (None, "") else "sum")
    if agg not in AGGS:
        raise PlanError(f"Unsupported aggregation '{agg}'.")
    column = _resolve_column(df, plan.get("column"))
    if agg in AGGS - {"count", "nunique"} and op in {"aggregate", "group", "time_series"}:
        if column is None:
            raise PlanError(f"The aggregation '{agg}' needs a numeric column.")
        if column not in nums:
            raise PlanError(f"'{column}' is not numeric, so its {agg} cannot be calculated.")
    p.update(agg=agg, column=column)

    try:
        top_n = int(plan.get("top_n") or 10)
    except (TypeError, ValueError):
        top_n = 10
    p["top_n"] = max(1, min(top_n, MAX_TOP_N))
    p["sort"] = "asc" if str(plan.get("sort", "desc")).lower() == "asc" else "desc"

    if op == "group":
        p["group_by"] = _resolve_column(df, plan.get("group_by"))
        if not p["group_by"]:
            raise PlanError("A 'group' operation needs a group_by column.")
    if op == "time_series":
        date_col = _resolve_column(df, plan.get("date_column")) or (dates[0] if dates else None)
        if date_col not in dates:
            raise PlanError("This question needs a date column, but the dataset has none that could be parsed.")
        p["date_column"] = date_col
        freq = plan.get("freq") or "MS"
        p["freq"] = freq if freq in FREQS else "MS"
    if op == "top_rows":
        p["sort_by"] = _resolve_column(df, plan.get("sort_by")) or column
        if p["sort_by"] is None:
            raise PlanError("'top_rows' needs a sort_by column.")
        p["ascending"] = bool(plan.get("ascending", False))
    if op in {"value_counts", "distribution"}:
        if column is None:
            raise PlanError(f"'{op}' needs a column.")
        if op == "distribution" and column not in nums:
            p["operation"] = "value_counts"   # distribution of text = frequencies
    if op == "outliers" and column is not None and column not in nums:
        raise PlanError(f"Outlier detection needs a numeric column; '{column}' is text.")
    cols = plan.get("columns") or []
    p["columns"] = [_resolve_column(df, c) for c in cols if c] if isinstance(cols, list) else []

    filters = []
    for f in plan.get("filters") or []:
        if not isinstance(f, dict):
            raise PlanError("Each filter must be an object.")
        fc = _resolve_column(df, f.get("column"))
        fop = f.get("op", "==")
        if fop not in FILTER_OPS:
            raise PlanError(f"Unsupported filter operator '{fop}'.")
        filters.append({"column": fc, "op": fop, "value": f.get("value")})
    p["filters"] = filters

    chart = str(plan.get("chart") or "none").lower()
    p["chart"] = chart if chart in CHARTS else "none"
    return p


# --------------------------------------------------------------------------- execution
def _coerce(df: pd.DataFrame, col: str, value):
    if col in datetime_columns(df):
        return pd.to_datetime(value, errors="raise")
    if col in numeric_columns(df):
        return float(value)
    return str(value)


def apply_filters(df: pd.DataFrame, filters: list[dict]) -> pd.DataFrame:
    out = df
    for f in filters:
        col, op, val = f["column"], f["op"], f["value"]
        s = out[col]
        is_text = col not in numeric_columns(out) and col not in datetime_columns(out)
        try:
            if op in {"in", "not in"}:
                vals = val if isinstance(val, list) else [val]
                if is_text:
                    vals_l = {str(v).lower() for v in vals}
                    m = s.astype(str).str.lower().isin(vals_l)
                else:
                    m = s.isin([_coerce(out, col, v) for v in vals])
                mask = m if op == "in" else ~m
            elif op == "contains":
                mask = s.astype(str).str.contains(str(val), case=False, regex=False, na=False)
            elif op == "between":
                if not isinstance(val, list) or len(val) != 2:
                    raise PlanError("'between' needs a list of two values.")
                lo, hi = _coerce(out, col, val[0]), _coerce(out, col, val[1])
                mask = (s >= lo) & (s <= hi)
            else:
                if is_text and op in {"==", "!="}:
                    m = s.astype(str).str.lower() == str(val).lower()
                    mask = m if op == "==" else ~m
                else:
                    v = _coerce(out, col, val)
                    mask = {"==": s == v, "!=": s != v, ">": s > v, ">=": s >= v,
                            "<": s < v, "<=": s <= v}[op]
        except PlanError:
            raise
        except (ValueError, TypeError) as exc:
            raise PlanError(f"The filter value {val!r} does not fit column '{col}'.") from exc
        out = out[mask.fillna(False)]
    return out


def _filters_text(filters: list[dict]) -> str:
    if not filters:
        return ""
    parts = [f"{f['column']} {f['op']} {f['value']}" for f in filters]
    return " where " + " and ".join(parts)


def _agg_label(agg: str, column: str | None) -> str:
    names = {"sum": "Total", "mean": "Average", "median": "Median", "min": "Minimum", "max": "Maximum",
             "count": "Number of rows", "nunique": "Number of distinct", "std": "Standard deviation of"}
    if agg == "count" or column is None:
        return "Number of rows"
    return f"{names[agg]} {column}"


_DATE_FMT = {"D": "%Y-%m-%d", "W": "Week of %Y-%m-%d", "MS": "%b %Y", "QS": "%Y-%m (quarter start)", "YS": "%Y"}


def _safe_chart(build, *args, **kwargs):
    try:
        return build(*args, **kwargs)
    except Exception:
        return None   # a chart failing must never break the answer


def execute_plan(plan: dict, df: pd.DataFrame) -> AnalysisResult:
    data = apply_filters(df, plan.get("filters", []))
    op, col, agg = plan["operation"], plan.get("column"), plan.get("agg", "sum")
    where = _filters_text(plan.get("filters", []))
    if data.empty and op not in {"describe", "insights"}:
        raise PlanError(f"No rows match the filters{where}.")
    chart = plan.get("chart", "none")
    title = plan.get("title")

    if op == "aggregate":
        if agg == "count" or col is None:
            value = len(data)
        else:
            value = data[col].agg(agg)
        value = to_python(value)
        return AnalysisResult(title=title or _agg_label(agg, col), value=value, rows_used=len(data),
                              description=f"{_agg_label(agg, col)} over {len(data):,} rows{where}.")

    if op == "group":
        gb = plan["group_by"]
        grp = data.dropna(subset=[gb]).groupby(gb)
        if agg == "count" or col is None:
            table = grp.size().reset_index(name="Count")
        else:
            table = grp[col].agg(agg).reset_index()
        val = table.columns[-1]
        table = table.sort_values(val, ascending=plan["sort"] == "asc")
        total = table[val].sum()
        if agg in {"sum", "count"} and total:
            table["Share %"] = (100 * table[val] / total).round(2)
        n_groups = len(table)
        table = table.head(plan["top_n"]).reset_index(drop=True)
        kind = chart if chart in {"bar", "pie"} else "bar"
        fig = None
        if kind == "pie" and n_groups <= 12:
            fig = _safe_chart(viz.pie, data, gb, col, agg if col else "count", title=title)
        else:
            fig = px.bar(table, x=gb, y=val, text_auto=".3s")
            fig.update_traces(marker_color=COLORS["primary"], textposition="outside", cliponaxis=False)
            fig = viz.style(fig, title or f"{_agg_label(agg, col)} by {gb}")
        order = "lowest" if plan["sort"] == "asc" else "highest"
        return AnalysisResult(
            title=title or f"{_agg_label(agg, col)} by {gb}", table=table, figure=fig, rows_used=len(data),
            description=f"{_agg_label(agg, col)} per {gb}{where}, sorted {order} first "
                        f"(showing {len(table)} of {n_groups} groups).")

    if op == "time_series":
        dc, freq = plan["date_column"], plan["freq"]
        table = viz.aggregate(data, dc, col, agg if col else "count", freq=freq, sort=False)
        val = table.columns[-1]
        table[dc] = table[dc].dt.strftime(_DATE_FMT[freq])
        if len(table) >= 2 and table[val].iloc[0]:
            change = (table[val].iloc[-1] - table[val].iloc[0]) / abs(table[val].iloc[0]) * 100
        else:
            change = None
        kind = chart if chart in {"line", "area", "bar"} else "line"
        builder = {"line": viz.line, "area": viz.area}.get(kind)
        if builder:
            fig = _safe_chart(builder, data, dc, col, agg if col else "count", freq=freq, title=title)
        else:
            fig = _safe_chart(viz.bar, data.assign(**{dc: viz.period_start(data[dc], freq)}), dc, col,
                              agg if col else "count", top_n=500, title=title)
        peak = table.loc[table[val].idxmax()]
        low = table.loc[table[val].idxmin()]
        facts = (f"Peak period: {peak[dc]} ({format_number(to_python(peak[val]))}). Lowest period: {low[dc]} "
                 f"({format_number(to_python(low[val]))}).")
        if change is not None:
            facts += f" Change from first to last period: {change:.1f}%."
        return AnalysisResult(
            title=title or f"{_agg_label(agg, col)} per {viz.TIME_FREQS[freq].lower()}", table=table,
            figure=fig, rows_used=len(data), facts_text=facts,
            description=f"{_agg_label(agg, col)} per {viz.TIME_FREQS[freq].lower()} using '{dc}'{where} "
                        f"({len(table)} periods).")

    if op == "value_counts":
        vc = data[col].astype("object").fillna("(missing)").astype(str).value_counts()
        table = vc.head(plan["top_n"]).rename_axis(col).reset_index(name="Count")
        table["Share %"] = (100 * table["Count"] / len(data)).round(2)
        fig = (_safe_chart(viz.pie, data, col, None, "count", title=title) if chart == "pie"
               else _safe_chart(viz.bar, data, col, None, "count", top_n=plan["top_n"], title=title))
        return AnalysisResult(title=title or f"Frequency of {col}", table=table, figure=fig, rows_used=len(data),
                              description=f"Count of rows for each {col}{where} ({vc.size} distinct values).")

    if op == "top_rows":
        sb = plan["sort_by"]
        cols = plan.get("columns") or list(data.columns)
        if sb not in cols:
            cols = [sb] + cols
        table = data.sort_values(sb, ascending=plan["ascending"]).head(plan["top_n"])[cols].reset_index(drop=True)
        return AnalysisResult(title=title or f"Rows with the {'lowest' if plan['ascending'] else 'highest'} {sb}",
                              table=table, rows_used=len(data),
                              description=f"Top {len(table)} rows sorted by {sb} "
                                          f"{'ascending' if plan['ascending'] else 'descending'}{where}.")

    if op == "distribution":
        s = data[col].dropna()
        stats = pd.DataFrame({"Statistic": ["Count", "Mean", "Median", "Std Dev", "Min", "25%", "75%", "Max",
                                            "Skewness"],
                              "Value": [s.count(), s.mean(), s.median(), s.std(), s.min(), s.quantile(.25),
                                        s.quantile(.75), s.max(), s.skew() if len(s) > 2 else np.nan]})
        stats["Value"] = stats["Value"].astype(float).round(3)
        fig = (_safe_chart(viz.box, data, col, None, title=title) if chart == "box"
               else _safe_chart(viz.histogram, data, col, title=title))
        return AnalysisResult(title=title or f"Distribution of {col}", table=stats, figure=fig, rows_used=len(data),
                              description=f"Summary statistics of {col}{where}.")

    if op == "correlation":
        cols = [c for c in (plan.get("columns") or []) if c in numeric_columns(data)]
        sub = data[cols] if len(cols) >= 2 else data
        corr = correlation_matrix(sub)
        if corr.empty:
            raise PlanError("At least two numeric columns are needed to compute correlations.")
        table = top_correlations(sub, 10)
        fig = _safe_chart(viz.heatmap, corr, title or "Correlation matrix")
        return AnalysisResult(title=title or "Correlations", table=table, figure=fig, rows_used=len(data),
                              description=f"Pearson correlations between numeric columns{where}.")

    if op == "outliers":
        summary = outlier_summary(data if col is None else data[[col]], "iqr")
        if summary.empty:
            raise PlanError("No numeric columns with enough variation to check for outliers.")
        summary = summary.sort_values("Outliers", ascending=False).reset_index(drop=True)
        focus = col or summary.iloc[0]["Column"]
        fig = _safe_chart(viz.box, data, focus, None, title=f"Outliers in {focus}")
        return AnalysisResult(title=title or "Unusual values (IQR rule)", table=summary, figure=fig,
                              rows_used=len(data),
                              description=f"Values outside 1.5 × IQR for each numeric column{where}.")

    if op == "describe":
        table = descriptive_stats(data)
        info = (f"{len(data):,} rows, {data.shape[1]} columns ({len(numeric_columns(data))} numeric, "
                f"{len(categorical_columns(data))} text, {len(datetime_columns(data))} date). "
                f"Missing values: {int(data.isna().sum().sum())}. Duplicate rows: {int(data.duplicated().sum())}.")
        return AnalysisResult(title=title or "Dataset overview", table=table, rows_used=len(data),
                              description="Descriptive statistics of all numeric columns.", facts_text=info)

    if op == "insights":
        order = {s: i for i, s in enumerate(SECTION_ORDER)}
        facts = sorted(compute_facts(data), key=lambda f: order.get(f["section"], 99))
        table = pd.DataFrame([{"Area": f["section"], "Finding": f["text"].replace("**", "")} for f in facts])
        return AnalysisResult(title=title or "Key insights", table=table, rows_used=len(data),
                              description="Insights computed from the dataset.", facts_text=facts_as_text(facts))

    raise PlanError(f"Unsupported operation '{op}'.")  # pragma: no cover


# --------------------------------------------------------------------------- explanation
EXPLAIN_PROMPT = """You are a friendly data analyst. Explain a computed result to a business user.

Rules:
- Use ONLY the numbers in RESULT. Do not invent, round differently than sensible, or add numbers.
- Directly answer the question in the first sentence, naming the key value(s).
- Then 1–3 short sentences of interpretation in plain language (no jargon, no code).
- If the result only partly answers the question, say what is missing.
- Format large values with thousands separators. Do NOT add currency symbols or units ($, €, %, kg ...) unless they appear in RESULT or a column name.
- Do not mention what the result is missing when the question was fully answered.
- Use **bold** for the key figure. Max ~120 words."""


def _result_payload(result: AnalysisResult) -> str:
    payload = {"computed": result.description, "rows_used": result.rows_used}
    if result.value is not None:
        payload["value"] = result.value
    if result.table is not None:
        payload["table"] = df_to_records(result.table, MAX_CHAT_RESULT_ROWS)
        if len(result.table) > MAX_CHAT_RESULT_ROWS:
            payload["note"] = f"table truncated to {MAX_CHAT_RESULT_ROWS} rows"
    if result.facts_text:
        payload["facts"] = result.facts_text
    return json.dumps(payload, default=str, ensure_ascii=False)


def explain_with_llm(question: str, result: AnalysisResult, client: LLMClient) -> str:
    return client.complete_text([
        {"role": "system", "content": EXPLAIN_PROMPT},
        {"role": "user", "content": f"QUESTION: {question}\n\nRESULT: {_result_payload(result)}"},
    ], temperature=0.2, max_tokens=400)


def explain_with_rules(result: AnalysisResult, plan: dict | None = None, question: str = "") -> str:
    """Deterministic explanation that only restates computed values (no AI involved)."""
    plan = plan or {}
    op = plan.get("operation")
    t = result.table
    if result.value is not None:
        return f"{result.title}: **{format_number(result.value)}**\n\n_{result.description}_"
    lines = [f"_{result.description}_"]

    if op == "group" and t is not None and not t.empty:
        key, val = t.columns[0], t.columns[1]
        word = "lowest" if plan.get("sort") == "asc" else "highest"
        first = t.iloc[0]
        share = f" ({first['Share %']:.1f}% of the total)" if "Share %" in t.columns else ""
        lines.insert(0, f"**{first[key]}** has the {word} {val.lower() if val == 'Count' else val}: "
                        f"**{format_number(first[val])}**{share}.")
        if len(t) > 1:
            ranking = ", ".join(f"{r[key]} ({format_number(r[val])})" for _, r in t.head(5).iterrows())
            lines.append(f"Ranking: {ranking}.")
    elif op == "time_series":
        lines.insert(0, f"**{result.title}** — {result.facts_text}")
    elif op == "outliers" and t is not None and not t.empty:
        flagged = t[t["Outliers"] > 0]
        if flagged.empty:
            lines.insert(0, "No unusual values were found with the IQR rule.")
        else:
            parts = [f"**{r['Column']}**: {r['Outliers']} values outside "
                     f"[{format_number(r['Lower bound'])}, {format_number(r['Upper bound'])}]"
                     for _, r in flagged.iterrows()]
            lines.insert(0, "Unusual values found (IQR rule):\n\n- " + "\n- ".join(parts))
    elif op == "insights" and t is not None:
        m = re.search(r"\b(\d+|three|five|ten)\b", question.lower())
        n = {"three": 3, "five": 5, "ten": 10}.get(m.group(1), None) if m else None
        n = n or (int(m.group(1)) if m and m.group(1).isdigit() else 8)
        findings = [f for a, f in zip(t["Area"], t["Finding"]) if a != "Dataset"][:n]
        lines = ["**Key insights from the data:**"] + [f"{i}. {f}" for i, f in enumerate(findings, 1)]
    elif op == "correlation" and t is not None and not t.empty:
        r = t.iloc[0]
        lines.insert(0, f"The strongest relationship is between **{r['Variable A']}** and **{r['Variable B']}** "
                        f"(r = {r['Correlation']:.2f}, {r['Strength'].lower()}).")
    elif op == "value_counts" and t is not None and not t.empty:
        r = t.iloc[0]
        lines.insert(0, f"The most common value is **{r.iloc[0]}** ({r['Count']} rows, {r['Share %']}%).")
    elif op == "distribution" and t is not None:
        s = dict(zip(t["Statistic"], t["Value"]))
        lines.insert(0, f"Mean **{format_number(s['Mean'])}**, median **{format_number(s['Median'])}**, "
                        f"range {format_number(s['Min'])} – {format_number(s['Max'])}.")
    elif op == "top_rows":
        lines.insert(0, f"**{result.title}** — see the table below.")
    else:
        lines.insert(0, f"**{result.title}**")
        if result.facts_text:
            lines.append(result.facts_text)
    return "\n\n".join(lines)


# --------------------------------------------------------------------------- rule-based planner
_FREQ_WORDS = {"daily": "D", "day": "D", "weekly": "W", "week": "W", "monthly": "MS", "month": "MS",
               "quarterly": "QS", "quarter": "QS", "yearly": "YS", "annual": "YS", "year": "YS"}


def _mentioned_columns(question: str, df: pd.DataFrame) -> list[str]:
    q = " " + normalise(question) + " "
    found = []
    for col in sorted(df.columns, key=lambda c: -len(str(c))):
        n = normalise(col)
        variants = {n, n + "s", n + "es", n[:-1] + "ies" if n.endswith("y") else n}
        if any(re.search(rf"\b{re.escape(v)}\b", q) for v in variants):
            found.append(col)
            q = q.replace(n, " ")
    # synonyms ("sales" -> revenue column, "products" -> product column ...)
    for role in ["revenue", "profit", "quantity", "category", "region", "product", "customer"]:
        for kw in COLUMN_KEYWORDS[role]:
            if re.search(rf"\b{re.escape(kw)}s?\b", q):
                col = find_column(df, role, numeric=True if role in {"revenue", "profit", "quantity"} else False)
                if col and col not in found:
                    found.append(col)
                break
    return found


def plan_with_rules(question: str, df: pd.DataFrame) -> dict:
    q = question.lower()
    cols = _mentioned_columns(question, df)
    nums = [c for c in cols if c in numeric_columns(df)]
    cats = [c for c in cols if c in categorical_columns(df)]
    dates = datetime_columns(df)
    m = re.search(r"\b(?:top|best|bottom|worst)\s+(\d+|three|five|ten)\b", q)
    word_n = {"three": 3, "five": 5, "ten": 10}
    top_n = (int(m.group(1)) if m.group(1).isdigit() else word_n[m.group(1)]) if m else 10
    measure = nums[0] if nums else find_column(df, "revenue", numeric=True)

    if re.search(r"insight|summar|overview|stand out|key finding", q):
        return {"operation": "insights"}
    if re.search(r"unusual|outlier|anomal|strange|weird", q):
        return {"operation": "outliers", "column": nums[0] if nums else None}
    if re.search(r"correlat|relationship|related", q):
        return {"operation": "correlation", "columns": nums, "chart": "heatmap"}
    if re.search(r"trend|over time|monthly|weekly|daily|quarterly|yearly|per month|by month|per year|growth", q):
        if not dates:
            return {"answerable": False, "reason": "Trends need a date column, and this dataset has none."}
        freq = next((f for w, f in _FREQ_WORDS.items() if re.search(rf"\b{w}\b", q)), "MS")
        return {"operation": "time_series", "date_column": dates[0], "column": measure,
                "agg": "sum" if measure else "count", "freq": freq, "chart": "line"}
    if re.search(r"distribution|spread|histogram", q) and (nums or cats):
        return {"operation": "distribution", "column": (nums or cats)[0], "chart": "histogram"}
    if re.search(r"describe|statistics|stats", q):
        return {"operation": "describe"}
    if not cols:
        if re.search(r"how many (orders|transactions|invoices)", q) and find_column(df, "order_id"):
            return {"operation": "aggregate", "column": find_column(df, "order_id"), "agg": "nunique",
                    "title": "Number of distinct orders"}
        if re.search(r"how many (rows|records|orders|transactions|entries|sales|items)", q):
            return {"operation": "aggregate", "column": None, "agg": "count"}
        names = ", ".join(f"'{c}'" for c in list(df.columns)[:8])
        return {"answerable": False,
                "reason": "the question doesn't mention any column in the data. "
                          f"Available columns include {names}."}

    agg = ("mean" if re.search(r"average|mean|avg", q) else
           "median" if "median" in q else
           "count" if re.search(r"how many|number of|count", q) else "sum")
    asc = bool(re.search(r"lowest|least|worst|bottom|minimum|smallest|fewest", q))
    if agg in {"mean", "median"} and not nums:
        # e.g. "average age of customers" when there is no age column: never substitute another measure
        return {"answerable": False,
                "reason": "the question asks for an average, but it doesn't name a numeric column in the data. "
                          f"Numeric columns are: {', '.join(numeric_columns(df)) or 'none'}."}
    if cats:
        return {"operation": "group", "group_by": cats[0], "column": None if agg == "count" else measure,
                "agg": agg if measure or agg == "count" else "count", "sort": "asc" if asc else "desc",
                "top_n": top_n, "chart": "pie" if re.search(r"share|proportion|percent|pie", q) else "bar"}
    if measure and re.search(r"highest|largest|biggest|maximum|max\b", q) and agg == "sum":
        return {"operation": "aggregate", "column": measure, "agg": "max"}
    if measure and asc and agg == "sum":
        return {"operation": "aggregate", "column": measure, "agg": "min"}
    if measure or agg == "count":
        return {"operation": "aggregate", "column": None if agg == "count" else measure, "agg": agg}
    return {"answerable": False,
            "reason": "I couldn't match this question to any columns. Try naming a column, e.g. "
                      f"“total {numeric_columns(df)[0] if numeric_columns(df) else 'value'} by ...”."}


# --------------------------------------------------------------------------- orchestration
def answer_question(question: str, df: pd.DataFrame, history: list[dict] | None = None,
                    client: LLMClient | None = None, share_values: bool = True) -> ChatAnswer:
    history = history or []
    question = question.strip()[:1000]
    use_ai = client is not None and client.available
    notice = None
    mode = "ai" if use_ai else "rules"

    # 1) plan
    raw_plan: dict
    if use_ai:
        try:
            raw_plan = client.complete_json(_planner_messages(question, schema_context(df, share_values), history))
        except AIServiceError as exc:
            notice = f"AI unavailable ({exc}) — answered with the offline rule-based engine."
            mode, use_ai = "rules", False
            raw_plan = plan_with_rules(question, df)
    else:
        raw_plan = plan_with_rules(question, df)

    # 2) validate + 3) execute
    try:
        plan = validate_plan(raw_plan, df)
        result = execute_plan(plan, df)
    except PlanError as exc:
        return ChatAnswer(text=f"I can't answer that from this dataset: {exc}", plan=raw_plan, mode=mode,
                          notice=notice, answerable=False)
    except Exception as exc:  # unexpected pandas error — report, never guess
        return ChatAnswer(text=f"Something went wrong while calculating the answer ({exc.__class__.__name__}). "
                               "Try rephrasing the question.", plan=raw_plan, mode=mode, notice=notice,
                          answerable=False)

    # 4) explain
    if use_ai:
        try:
            text = explain_with_llm(question, result, client)
        except AIServiceError as exc:
            notice = f"AI explanation unavailable ({exc}); showing the computed result."
            text, mode = explain_with_rules(result, plan, question), "rules"
    else:
        text = explain_with_rules(result, plan, question)
    return ChatAnswer(text=text, result=result, plan=plan, mode=mode, notice=notice)

"""Unit tests for loading, cleaning, EDA, insights, the AI execution layer and exports."""
from __future__ import annotations

import io
import json

import numpy as np
import pandas as pd
import pytest

from modules.ai_assistant import PlanError, answer_question, execute_plan, plan_with_rules, validate_plan
from modules.business_insights import compute_facts, detect_roles, sales_kpis
from modules.data_cleaner import CleaningOptions, clean, missing_summary, outlier_mask, outlier_summary
from modules.data_loader import dataset_overview, load_sample, read_file, schema_info
from modules.eda import correlation_matrix, descriptive_stats, frequency_table
from modules.llm_client import AIServiceError
from modules.report_generator import build_pdf_report, summary_tables, to_excel_bytes
from modules.visualization import auto_charts, build_chart
from utils.validation import ValidationError


# --------------------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def sales():
    return load_sample()


@pytest.fixture
def clean_df():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"a": rng.normal(10, 2, 200), "b": rng.integers(0, 100, 200),
                         "group": rng.choice(["x", "y", "z"], 200)})


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode()


# --------------------------------------------------------------------------- loading / validation
def test_sample_has_required_columns_and_500_rows(sales):
    for col in ["Order ID", "Order Date", "Customer Name", "Product", "Category", "Region", "Quantity",
                "Unit Price", "Revenue", "Profit"]:
        assert col in sales.columns
    assert len(sales) >= 500
    assert pd.api.types.is_datetime64_any_dtype(sales["Order Date"])


def test_read_csv_semicolon_and_dates():
    data = b"date;amount;city\n2025-01-01;10,5;Pune\n2025-01-02;3;Delhi\n"
    res = read_file(data, "x.csv")
    assert list(res.df.columns) == ["date", "amount", "city"]
    assert pd.api.types.is_datetime64_any_dtype(res.df["date"])


def test_read_excel_roundtrip(clean_df):
    buf = io.BytesIO()
    clean_df.to_excel(buf, index=False)
    res = read_file(buf.getvalue(), "data.xlsx")
    assert res.df.shape == clean_df.shape
    assert res.sheets == ["Sheet1"]


@pytest.mark.parametrize("name,data,msg", [
    ("data.txt", b"a,b\n1,2", "Unsupported file type"),
    ("data.csv", b"", "empty"),
    ("data.xlsx", b"not a zip file at all", "corrupted"),
    ("data.xls", b"PK\x03\x04 rest", "corrupted"),
    ("data.csv", b"PK\x03\x04" + b"\x00" * 100, "renamed"),
    ("data.csv", b"\n\n\n", "no data"),
])
def test_invalid_uploads_are_rejected(name, data, msg):
    with pytest.raises(ValidationError, match=msg):
        read_file(data, name)


def test_overview_and_schema(sales):
    ov = dataset_overview(sales)
    assert ov["rows"] == len(sales) and ov["duplicates"] == 8 and ov["missing"] > 0
    schema = schema_info(sales)
    assert set(schema["Type"]) >= {"Numeric", "Categorical", "Date/Time"}


def test_large_dataset_is_handled():
    n = 200_000
    rng = np.random.default_rng(1)
    big = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="min").strftime("%Y-%m-%d %H:%M"),
                        "sales": rng.gamma(2, 50, n), "region": rng.choice(list("NSEW"), n)})
    res = read_file(csv_bytes(big), "big.csv")
    assert len(res.df) == n
    ans = answer_question("total sales by region", res.df)
    assert ans.answerable and ans.result.table["sales"].sum() == pytest.approx(big["sales"].sum())


# --------------------------------------------------------------------------- cleaning
def test_cleaning_does_not_mutate_input(sales):
    before = sales.copy()
    result = clean(sales, CleaningOptions())
    pd.testing.assert_frame_equal(sales, before)
    assert result.rows_after == len(sales) - 8          # duplicates removed
    assert result.missing_after == 0


def test_missing_value_strategies():
    df = pd.DataFrame({"n": [1.0, np.nan, 3.0], "c": ["a", None, "a"]})
    assert clean(df, CleaningOptions(numeric_strategy="mean")).df["n"].tolist() == [1, 2, 3]
    assert clean(df, CleaningOptions(numeric_strategy="zero")).df["n"].tolist() == [1, 0, 3]
    assert clean(df, CleaningOptions(numeric_strategy="drop", categorical_strategy="none")).rows_after == 2
    assert clean(df, CleaningOptions(categorical_strategy="mode")).df["c"].tolist() == ["a", "a", "a"]
    assert clean(df, CleaningOptions(categorical_strategy="unknown")).df["c"].iloc[1] == "Unknown"
    assert missing_summary(df)["Missing"].tolist() == [1, 1]


def test_high_cardinality_text_is_not_filled_with_mode():
    df = pd.DataFrame({"name": [f"person {i}" for i in range(99)] + [None]})
    assert clean(df, CleaningOptions(categorical_strategy="mode")).df["name"].iloc[-1] == "Unknown"


def test_outliers_iqr_and_zscore():
    s = pd.Series([10, 11, 9, 10, 12, 11, 10, 500] * 5)
    assert outlier_mask(s, "iqr").sum() == 5
    df = pd.DataFrame({"v": s})
    capped = clean(df, CleaningOptions(remove_duplicates=False, outlier_method="iqr", outlier_action="cap",
                                       outlier_columns=["v"]))
    assert capped.df["v"].max() < 500 and capped.rows_after == len(df)
    removed = clean(df, CleaningOptions(remove_duplicates=False, outlier_method="iqr", outlier_action="remove",
                                        outlier_columns=["v"]))
    assert removed.rows_after == len(df) - 5
    assert outlier_summary(df, "zscore")["Outliers"].iloc[0] >= 0


def test_normalisation(clean_df):
    r = clean(clean_df, CleaningOptions(normalize_method="minmax", normalize_columns=["a", "b"]))
    assert r.df["a"].min() == pytest.approx(0) and r.df["a"].max() == pytest.approx(1)
    r = clean(clean_df, CleaningOptions(normalize_method="standard", normalize_columns=["a"]))
    assert r.df["a"].mean() == pytest.approx(0, abs=1e-9)


# --------------------------------------------------------------------------- EDA / charts on edge-case data
def test_numeric_only_dataset(clean_df):
    df = clean_df[["a", "b"]]
    assert not descriptive_stats(df).empty
    assert not correlation_matrix(df).empty
    assert auto_charts(df)
    assert compute_facts(df)
    assert answer_question("average a", df).result.value == pytest.approx(df["a"].mean(), rel=1e-3)


def test_categorical_only_dataset():
    df = pd.DataFrame({"color": list("rrgbbbx"), "size": list("SMLSMLS")})
    assert descriptive_stats(df).empty
    assert correlation_matrix(df).empty
    assert frequency_table(df, "color").iloc[0]["color"] == "b"
    assert auto_charts(df)
    assert compute_facts(df)
    ans = answer_question("how many rows per color", df)
    assert ans.answerable and ans.result.table.iloc[0]["Count"] == 3


@pytest.mark.parametrize("kind", ["bar", "line", "area", "pie", "scatter", "histogram", "box", "heatmap"])
def test_all_chart_types(sales, kind):
    args = {"bar": ("Region", "Revenue"), "pie": ("Category", "Revenue"), "box": ("Region", "Revenue"),
            "line": ("Order Date", "Revenue"), "area": ("Order Date", "Revenue"),
            "scatter": ("Quantity", "Revenue"), "histogram": ("Revenue", None), "heatmap": (None, None)}[kind]
    fig = build_chart(sales, kind, x=args[0], y=args[1])
    assert fig.data


# --------------------------------------------------------------------------- business insights
def test_sales_kpis_match_pandas(sales):
    roles = detect_roles(sales)
    assert roles["revenue"] == "Revenue" and roles["date"] == "Order Date" and roles["region"] == "Region"
    k = sales_kpis(sales, roles)
    assert k["revenue"] == pytest.approx(sales["Revenue"].sum())
    assert k["orders"] == sales["Order ID"].nunique()
    assert k["growth"].pct is not None


# --------------------------------------------------------------------------- AI execution layer
def test_rule_planner_answers_match_pandas(sales):
    a = answer_question("Which category has the highest profit?", sales)
    expected = sales.groupby("Category")["Profit"].sum().idxmax()
    assert a.result.table.iloc[0]["Category"] == expected
    a = answer_question("What is the average sales revenue?", sales)
    assert a.result.value == pytest.approx(sales["Revenue"].mean(), rel=1e-4)
    a = answer_question("What are the top five performing products?", sales)
    assert len(a.result.table) == 5


def test_unanswerable_question_is_refused(sales):
    a = answer_question("What will the weather be tomorrow?", sales)
    assert not a.answerable and a.result is None


@pytest.mark.parametrize("plan,msg", [
    ({"operation": "exec", "column": "Revenue"}, "Unsupported operation"),
    ({"operation": "aggregate", "column": "Salary", "agg": "sum"}, "no column"),
    ({"operation": "aggregate", "column": "Region", "agg": "mean"}, "not numeric"),
    ({"operation": "aggregate", "column": "Revenue", "agg": "__import__"}, "Unsupported aggregation"),
    ({"operation": "aggregate", "column": "Revenue", "agg": "sum",
      "filters": [{"column": "Region", "op": "eval", "value": "1"}]}, "Unsupported filter"),
    ({"answerable": False, "reason": "No customer age column"}, "No customer age"),
])
def test_unsafe_or_invalid_plans_are_rejected(sales, plan, msg):
    with pytest.raises(PlanError, match=msg):
        validate_plan(plan, sales)


def test_filters_are_applied(sales):
    plan = validate_plan({"operation": "aggregate", "column": "Revenue", "agg": "sum",
                          "filters": [{"column": "region", "op": "==", "value": "east"},
                                      {"column": "Order Date", "op": "between",
                                       "value": ["2025-01-01", "2025-12-31"]}]}, sales)
    r = execute_plan(plan, sales)
    m = (sales["Region"] == "East") & (sales["Order Date"].dt.year == 2025)
    assert r.value == pytest.approx(sales.loc[m, "Revenue"].sum(), rel=1e-6)


class FakeLLM:
    """Stands in for OpenAI: returns a fixed plan and records what it was sent."""
    available = True
    model = "fake"

    def __init__(self, plan=None, fail=False):
        self.plan, self.fail, self.sent = plan, fail, []

    def complete_json(self, messages, **_):
        self.sent.append(messages)
        if self.fail:
            raise AIServiceError("network down")
        return self.plan

    def complete_text(self, messages, **_):
        self.sent.append(messages)
        return "Explained: " + json.loads(messages[-1]["content"].split("RESULT: ", 1)[1])["computed"]


def test_llm_plan_is_executed_on_real_data(sales):
    llm = FakeLLM({"operation": "group", "group_by": "Region", "column": "Revenue", "agg": "sum",
                   "sort": "desc", "top_n": 4, "chart": "bar"})
    a = answer_question("Compare sales across regions", sales, client=llm)
    assert a.mode == "ai" and a.answerable
    assert a.result.table["Revenue"].sum() == pytest.approx(sales.dropna(subset=["Region"])["Revenue"].sum())
    planner_prompt = llm.sent[0][0]["content"]
    assert "ORD-10001" not in planner_prompt            # raw rows / IDs are never sent
    assert '"Region" (text)' in planner_prompt


def test_llm_failure_falls_back_to_rules(sales):
    a = answer_question("Which category has the highest profit?", sales, client=FakeLLM(fail=True))
    assert a.mode == "rules" and "network down" in a.notice and a.answerable


def test_llm_hallucinated_column_is_caught(sales):
    llm = FakeLLM({"operation": "aggregate", "column": "Customer Age", "agg": "mean"})
    a = answer_question("average customer age", sales, client=llm)
    assert not a.answerable and "Customer Age" in a.text


# --------------------------------------------------------------------------- exports
def test_exports(sales):
    xlsx = to_excel_bytes({"Data": sales, **summary_tables(sales)})
    assert xlsx[:2] == b"PK"
    pdf = build_pdf_report(sales, "sales_data.csv", ["Removed 8 duplicate row(s)."], "### Key patterns\n- test")
    assert pdf[:4] == b"%PDF" and len(pdf) > 20_000

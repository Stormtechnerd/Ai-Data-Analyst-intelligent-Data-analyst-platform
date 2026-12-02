"""Sales analytics and grounded business insights.

Every insight is built from numbers computed here with pandas. The optional AI summary
only rewrites these computed facts into prose; it is never given raw rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from modules.data_cleaner import outlier_mask
from modules.eda import top_correlations
from utils.helpers import categorical_columns, datetime_columns, find_column, format_number, numeric_columns

ROLES = ["date", "revenue", "profit", "quantity", "category", "region", "product", "customer", "order_id"]


# --------------------------------------------------------------------------- schema detection
def detect_roles(df: pd.DataFrame) -> dict[str, str | None]:
    roles: dict[str, str | None] = {
        "date": find_column(df, "date") if datetime_columns(df) else None,
        "revenue": find_column(df, "revenue", numeric=True),
        "profit": find_column(df, "profit", numeric=True),
        "quantity": find_column(df, "quantity", numeric=True),
        "category": find_column(df, "category", numeric=False),
        "region": find_column(df, "region", numeric=False),
        "product": find_column(df, "product", numeric=False),
        "customer": find_column(df, "customer", numeric=False),
        "order_id": find_column(df, "order_id"),
    }
    if roles["date"] and roles["date"] not in datetime_columns(df):
        roles["date"] = datetime_columns(df)[0] if datetime_columns(df) else None
    # avoid the same column playing two dimension roles
    used = set()
    for r in ["product", "category", "region", "customer"]:
        if roles[r] in used:
            roles[r] = None
        elif roles[r]:
            used.add(roles[r])
    return roles


def is_sales_data(roles: dict) -> bool:
    return bool(roles.get("revenue"))


def filter_data(df, roles, date_range=None, categories=None, regions=None) -> pd.DataFrame:
    out = df
    if date_range and roles.get("date"):
        start = pd.Timestamp(date_range[0])
        end = pd.Timestamp(date_range[1]) + pd.offsets.Day(1)
        out = out[(out[roles["date"]] >= start) & (out[roles["date"]] < end)]
    if categories and roles.get("category"):
        out = out[out[roles["category"]].isin(categories)]
    if regions and roles.get("region"):
        out = out[out[roles["region"]].isin(regions)]
    return out


# --------------------------------------------------------------------------- KPIs
@dataclass
class Growth:
    pct: float | None
    label: str


def revenue_growth(df: pd.DataFrame, roles: dict) -> Growth:
    """Compare the most recent period with the one before it (12 months if possible, else 3)."""
    date, rev = roles.get("date"), roles.get("revenue")
    if not date or not rev:
        return Growth(None, "Needs a date column")
    data = df.dropna(subset=[date, rev])
    if data.empty:
        return Growth(None, "No data")
    monthly = data.set_index(date)[rev].resample("MS").sum()
    if len(monthly) >= 24:
        window, label = 12, "last 12 months vs previous 12"
    elif len(monthly) >= 6:
        window, label = 3, "last 3 months vs previous 3"
    elif len(monthly) >= 2:
        window, label = 1, "last month vs previous month"
    else:
        return Growth(None, "Need at least 2 months of data")
    recent, previous = monthly.iloc[-window:].sum(), monthly.iloc[-2 * window:-window].sum()
    if previous == 0:
        return Growth(None, label)
    return Growth(float((recent - previous) / previous * 100), label)


def sales_kpis(df: pd.DataFrame, roles: dict) -> dict:
    rev = roles.get("revenue")
    total_revenue = float(df[rev].sum()) if rev else None
    orders = int(df[roles["order_id"]].nunique()) if roles.get("order_id") else int(len(df))
    profit = float(df[roles["profit"]].sum()) if roles.get("profit") else None
    units = float(df[roles["quantity"]].sum()) if roles.get("quantity") else None
    return {
        "revenue": total_revenue,
        "orders": orders,
        "aov": total_revenue / orders if total_revenue is not None and orders else None,
        "profit": profit,
        "margin": (profit / total_revenue * 100) if profit is not None and total_revenue else None,
        "units": units,
        "growth": revenue_growth(df, roles),
    }


def monthly_series(df: pd.DataFrame, roles: dict, value: str | None = None) -> pd.DataFrame:
    value = value or roles["revenue"]
    data = df.dropna(subset=[roles["date"]])
    m = data.set_index(roles["date"])[value].resample("MS").sum().reset_index()
    m.columns = ["Month", value]
    return m


def by_dimension(df: pd.DataFrame, dim: str, value: str, top_n: int | None = None) -> pd.DataFrame:
    out = df.groupby(dim, dropna=True)[value].sum().sort_values(ascending=False).reset_index()
    total = out[value].sum()
    out["Share %"] = (100 * out[value] / total).round(2) if total else 0
    return out.head(top_n) if top_n else out


# --------------------------------------------------------------------------- facts
def _pct(a, b):
    return 100 * a / b if b else 0


def compute_facts(df: pd.DataFrame) -> list[dict]:
    """Grounded facts. Each: {'section', 'kind' (positive/negative/warning/''), 'text'}."""
    facts: list[dict] = []

    def add(section, text, kind=""):
        facts.append({"section": section, "kind": kind, "text": text})

    roles = detect_roles(df)
    rev, profit, date = roles.get("revenue"), roles.get("profit"), roles.get("date")
    n = len(df)
    add("Dataset", f"The dataset has **{n:,} rows** and **{df.shape[1]} columns**.")

    # ---- data quality
    missing = int(df.isna().sum().sum())
    dups = int(df.duplicated().sum())
    if missing:
        worst = df.isna().sum().sort_values(ascending=False)
        add("Unusual patterns", f"There are **{missing:,} missing values**; the most affected column is "
            f"'{worst.index[0]}' ({int(worst.iloc[0])} missing).", "warning")
    if dups:
        add("Unusual patterns", f"**{dups} duplicate rows** were found ({_pct(dups, n):.1f}% of the data). "
            "Duplicates inflate totals and should be removed.", "warning")

    if rev:
        k = sales_kpis(df, roles)
        add("Business performance", f"Total {rev} is **{format_number(k['revenue'])}** across "
            f"**{k['orders']:,} orders** (average order value **{format_number(k['aov'])}**).")
        if k["margin"] is not None:
            add("Business performance", f"Total {profit} is **{format_number(k['profit'])}**, an overall "
                f"margin of **{k['margin']:.1f}%**.")
        g = k["growth"]
        if g.pct is not None:
            kind = "positive" if g.pct > 0 else "negative"
            word = "grew" if g.pct > 0 else "declined"
            add("Positive trends" if g.pct > 0 else "Negative trends",
                f"{rev} **{word} {abs(g.pct):.1f}%** ({g.label}).", kind)

        # dimension breakdowns
        for role in ["category", "region", "product"]:
            dim = roles.get(role)
            if not dim or df[dim].nunique() < 2:
                continue
            t = by_dimension(df, dim, rev)
            top, bottom = t.iloc[0], t.iloc[-1]
            add("Business performance", f"Top {dim}: **{top[dim]}** with {format_number(top[rev])} "
                f"({top['Share %']:.1f}% of {rev}).", "positive")
            if len(t) > 2:
                add("Negative trends", f"Lowest {dim}: **{bottom[dim]}** with only {format_number(bottom[rev])} "
                    f"({bottom['Share %']:.1f}% of {rev}).", "negative")
            if role == "product" and len(t) >= 5:
                k20 = max(1, int(np.ceil(len(t) * 0.2)))
                share = t.head(k20)["Share %"].sum()
                mix = ("highly concentrated" if share >= 60 else
                       "moderately concentrated" if share >= 40 else "evenly spread")
                add("Important patterns", f"The top {k20} of {len(t)} {dim} values (20%) generate "
                    f"**{share:.1f}%** of {rev} — a {mix} sales mix.")

        # margins by category
        cat = roles.get("category")
        if profit and cat and df[cat].nunique() >= 2:
            g2 = df.groupby(cat)[[rev, profit]].sum()
            g2 = g2[g2[rev] > 0]
            g2["margin"] = 100 * g2[profit] / g2[rev]
            best, worst = g2["margin"].idxmax(), g2["margin"].idxmin()
            add("Potential opportunities", f"**{best}** has the best margin (**{g2.loc[best, 'margin']:.1f}%**) "
                f"while **{worst}** has the lowest (**{g2.loc[worst, 'margin']:.1f}%**). Growing {best} "
                "volume would lift overall profitability.", "positive")
            top_rev_cat = g2[rev].idxmax()
            if top_rev_cat == worst:
                add("Recommendations", f"{worst} brings in the most {rev} but has the thinnest margin — review "
                    "pricing, discounts or supplier costs for this category.", "warning")

        if profit:
            losses = int((df[profit] < 0).sum())
            if losses:
                add("Unusual patterns", f"**{losses} orders ({_pct(losses, n):.1f}%) lost money** "
                    f"(negative {profit}).", "negative")

        # seasonality
        if date:
            m = monthly_series(df, roles)
            m = m[m[rev] > 0]
            if len(m) >= 3:
                peak, low = m.loc[m[rev].idxmax()], m.loc[m[rev].idxmin()]
                add("Important patterns", f"Best month: **{peak['Month']:%b %Y}** ({format_number(peak[rev])}); "
                    f"weakest month: **{low['Month']:%b %Y}** ({format_number(low[rev])}).")
            if len(m) >= 12:
                by_month = m.groupby(m["Month"].dt.month)[rev].mean()
                top_months = [pd.Timestamp(2000, i, 1).strftime("%b") for i in by_month.nlargest(2).index]
                ratio = by_month.max() / by_month.min() if by_month.min() else None
                if ratio and ratio > 1.3:
                    add("Important patterns", f"Sales are seasonal: **{' and '.join(top_months)}** are the "
                        f"strongest months on average, {ratio:.1f}× the weakest month.")
                    add("Recommendations", f"Plan inventory and marketing ahead of {top_months[0]} "
                        "to capture the seasonal peak.", "positive")

        # regional opportunity
        reg = roles.get("region")
        if reg and df[reg].nunique() >= 2:
            t = by_dimension(df, reg, rev)
            gap = t.iloc[0][rev] - t.iloc[-1][rev]
            add("Potential opportunities", f"Closing the gap between **{t.iloc[-1][reg]}** and "
                f"**{t.iloc[0][reg]}** would add up to {format_number(gap)} in {rev}.")

        # outliers in revenue
        mask = outlier_mask(df[rev], "iqr").fillna(False)
        if mask.sum():
            add("Unusual patterns", f"**{int(mask.sum())} unusually large or small** {rev} values were detected "
                f"(IQR rule); the largest is {format_number(df.loc[mask, rev].max())}.", "warning")

        # customers
        cust = roles.get("customer")
        known = df[cust][~df[cust].astype(str).isin(["Unknown", "nan", ""])] if cust else None
        if cust and known.nunique() >= 5:
            orders_per = known.value_counts()
            repeat = (orders_per > 1).mean() * 100
            add("Important patterns", f"{known.nunique():,} unique customers; **{repeat:.0f}%** of them "
                "ordered more than once.")
            if repeat < 40:
                add("Recommendations", "Fewer than 40% of customers come back — a loyalty or follow-up "
                    "programme could raise repeat purchases.", "warning")
    else:
        # generic datasets
        for col in numeric_columns(df)[:5]:
            s = df[col].dropna()
            if s.empty:
                continue
            add("Important patterns", f"{col}: average **{format_number(s.mean())}**, median "
                f"**{format_number(s.median())}**, range {format_number(s.min())} – {format_number(s.max())}.")
            m = outlier_mask(s, "iqr")
            if m.sum():
                add("Unusual patterns", f"{col} has **{int(m.sum())} outliers** (IQR rule).", "warning")
        for col in categorical_columns(df)[:4]:
            vc = df[col].value_counts(normalize=True)
            if 1 < len(vc) <= 50:
                add("Important patterns", f"Most common {col}: **{vc.index[0]}** ({vc.iloc[0] * 100:.1f}% of rows).")

    for _, r in top_correlations(df, 3).iterrows():
        if abs(r["Correlation"]) >= 0.5:
            direction = "rise together" if r["Correlation"] > 0 else "move in opposite directions"
            add("Important patterns", f"**{r['Variable A']}** and **{r['Variable B']}** {direction} "
                f"(correlation {r['Correlation']:.2f}, {r['Strength'].lower()}).")

    if dups or missing:
        add("Recommendations", "Clean the data (remove duplicates, fill missing values) on the Data Cleaning "
            "page before making decisions from these numbers.", "warning")
    return facts


SECTION_ORDER = ["Business performance", "Important patterns", "Positive trends", "Negative trends",
                 "Potential opportunities", "Unusual patterns", "Recommendations", "Dataset"]


def group_facts(facts: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {s: [] for s in SECTION_ORDER}
    for f in facts:
        grouped.setdefault(f["section"], []).append(f)
    return {k: v for k, v in grouped.items() if v}


def facts_as_text(facts: list[dict]) -> str:
    return "\n".join(f"- [{f['section']}] {f['text'].replace('**', '')}" for f in facts)


INSIGHTS_SYSTEM_PROMPT = """You are a senior business analyst writing an executive summary.
You are given a list of FACTS that were calculated exactly from the user's dataset.

Rules:
- Use ONLY numbers and names that appear in the FACTS. Never invent, estimate or extrapolate figures.
- If the facts do not support a section, write "Not enough evidence in the data." for that section.
- Every recommendation must cite the fact that supports it.
- Plain, confident business language. Short bullet points. Markdown.

Write these sections as level-3 markdown headings, in this order:
### Key patterns
### Business performance
### Positive trends
### Negative trends
### Opportunities
### Unusual patterns
### Recommendations"""


def ai_summary(facts: list[dict], client) -> str:
    """Ask the LLM to turn computed facts into an executive summary."""
    messages = [
        {"role": "system", "content": INSIGHTS_SYSTEM_PROMPT},
        {"role": "user", "content": "FACTS:\n" + facts_as_text(facts)},
    ]
    return client.complete_text(messages, temperature=0.3, max_tokens=900)

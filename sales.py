"""Sales Performance Analytics: KPIs, trends and breakdowns with interactive filters."""
from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from components.charts import show
from components.dashboard_cards import kpi_row, page_header, section
from modules import visualization as viz
from modules.business_insights import by_dimension, detect_roles, filter_data, monthly_series, sales_kpis
from utils.config import COLORS
from utils.helpers import categorical_columns, datetime_columns, format_number, numeric_columns
from utils.state import sample_dataset, get_df, is_demo

ROLE_LABELS = {"date": "Date", "revenue": "Revenue / sales", "profit": "Profit", "quantity": "Quantity",
               "category": "Category", "region": "Region", "product": "Product", "order_id": "Order ID"}


def _role_mapper(df, detected: dict) -> dict:
    """Let the user confirm or change which column plays each business role."""
    with st.expander("Column mapping — detected automatically, change if needed", icon=":material/tune:"):
        cols = st.columns(4)
        options = {
            "date": datetime_columns(df), "revenue": numeric_columns(df), "profit": numeric_columns(df),
            "quantity": numeric_columns(df), "category": categorical_columns(df),
            "region": categorical_columns(df), "product": categorical_columns(df),
            "order_id": list(df.columns),
        }
        roles = dict(detected)
        for i, (role, label) in enumerate(ROLE_LABELS.items()):
            opts = ["(none)"] + options[role]
            current = detected.get(role)
            choice = cols[i % 4].selectbox(label, opts, index=opts.index(current) if current in opts else 0,
                                           key=f"role-{role}")
            roles[role] = None if choice == "(none)" else choice
    return roles


def render() -> None:
    page_header("Sales Performance Analytics", "Revenue, orders and growth — filter by date, category and region.")
    df = get_df()
    demo = is_demo()
    roles = detect_roles(df)

    if not roles.get("revenue"):
        st.warning("Your dataset has no revenue/sales column we could recognise, so the sales dashboard is "
                   "showing **demo data** below. Map a numeric column as revenue to analyse your own data.")
        roles = _role_mapper(df, roles)
        if not roles.get("revenue"):
            df, demo = sample_dataset(), True
            roles = detect_roles(df)
    else:
        roles = _role_mapper(df, roles)

    if demo:
        st.markdown('<span class="badge badge-demo">Demo data</span> <span style="color:#6B7280;font-size:13px">'
                    "Sample sales dataset — results are illustrative.</span>", unsafe_allow_html=True)

    rev, date, cat, reg, prod, profit = (roles.get(k) for k in
                                         ["revenue", "date", "category", "region", "product", "profit"])

    # ------------------------------------------------------------------ filters
    with st.container(border=True):
        f = st.columns(3)
        date_range = None
        if date:
            dmin, dmax = df[date].min().date(), df[date].max().date()
            picked = f[0].date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
            if isinstance(picked, (list, tuple)) and len(picked) == 2:
                date_range = picked
        categories = f[1].multiselect(f"{cat}", sorted(df[cat].dropna().unique())) if cat else None
        regions = f[2].multiselect(f"{reg}", sorted(df[reg].dropna().unique())) if reg else None
    data = filter_data(df, roles, date_range, categories, regions)
    if data.empty:
        st.warning("No rows match these filters.")
        return

    # ------------------------------------------------------------------ KPIs
    k = sales_kpis(data, roles)
    g = k["growth"]
    cards = [
        {"label": "Total Revenue", "value": format_number(k["revenue"]), "icon": "💰",
         "note": f"{len(data):,} rows in view"},
        {"label": "Total Orders", "value": format_number(k["orders"], 1), "icon": "🛒",
         "note": "distinct order IDs" if roles.get("order_id") else "rows"},
        {"label": "Average Order Value", "value": format_number(k["aov"]), "icon": "🧾", "note": "revenue ÷ orders"},
        {"label": "Revenue Growth", "value": f"{g.pct:+.1f}%" if g.pct is not None else "—", "icon": "📈",
         "note": g.label, "trend": None if g.pct is None else ("up" if g.pct >= 0 else "down")},
    ]
    if k["profit"] is not None:
        cards += [
            {"label": "Total Profit", "value": format_number(k["profit"]), "icon": "🏦"},
            {"label": "Profit Margin", "value": f"{k['margin']:.1f}%", "icon": "📐", "note": "profit ÷ revenue"},
        ]
    if k["units"] is not None:
        cards.append({"label": "Units Sold", "value": format_number(k["units"], 1), "icon": "📦"})
    if roles.get("customer"):
        cards.append({"label": "Customers", "value": format_number(data[roles["customer"]].nunique(), 1),
                      "icon": "👥"})
    kpi_row(cards)

    # ------------------------------------------------------------------ trend
    if date:
        section("Monthly revenue trend")
        m = monthly_series(data, roles)
        fig = go.Figure()
        fig.add_bar(x=m["Month"], y=m[rev], name=rev, marker_color=COLORS["primary"], opacity=0.85)
        if profit:
            p = monthly_series(data, roles, profit)
            fig.add_scatter(x=p["Month"], y=p[profit], name=profit, mode="lines+markers",
                            line=dict(color="#F59F00", width=3))
        show(viz.style(fig, f"Monthly {rev}" + (f" and {profit}" if profit else "")), key="sales-trend")

    # ------------------------------------------------------------------ breakdowns
    a, b = st.columns(2)
    if cat:
        with a:
            show(viz.pie(data, cat, rev, "sum", title=f"Sales by {cat}"), key="sales-cat")
    if reg:
        with b if cat else a:
            show(viz.bar(data, reg, rev, "sum", title=f"Sales by {reg}"), key="sales-reg")

    if prod:
        section("Top performing products")
        c1, c2 = st.columns([3, 2])
        n = c2.slider("Number of products", 5, 25, 10, key="sales-topn")
        table = by_dimension(data, prod, rev, n)
        if profit:
            prof = data.groupby(prod)[profit].sum()
            table[profit] = table[prod].map(prof).round(2)
            table["Margin %"] = (100 * table[profit] / table[rev]).round(1)
        with c1:
            show(viz.bar(data, prod, rev, "sum", top_n=n, horizontal=True, title=f"Top {n} {prod} by {rev}"),
                 key="sales-prod")
        with c2:
            st.dataframe(table, width="stretch", hide_index=True,
                         column_config={rev: st.column_config.NumberColumn(format="%.2f")})

    if cat and reg:
        section(f"{cat} × {reg}", "Revenue for every combination — spot strong and weak segments.")
        pivot = data.pivot_table(index=cat, columns=reg, values=rev, aggfunc="sum", fill_value=0).round(0)
        st.dataframe(pivot.style.background_gradient(cmap="Purples", axis=None).format("{:,.0f}"),
                     width="stretch")

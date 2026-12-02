"""Generate the demo sales dataset (sample_data/sales_data.csv).

The data is synthetic but realistic: seasonality, year-over-year growth, category
margins and regional differences. A few data-quality issues are injected on purpose
(missing values, duplicate rows, outliers) so the cleaning module has work to do.

Run:  python sample_data/generate_sample.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_ORDERS = 620
OUT = Path(__file__).with_name("sales_data.csv")

PRODUCTS = {
    "Electronics": [("Laptop Pro 14", 1150), ("Wireless Earbuds", 89), ("4K Monitor", 329),
                    ("Smartphone X", 799), ("Bluetooth Speaker", 59)],
    "Furniture": [("Ergonomic Chair", 249), ("Standing Desk", 489), ("Bookshelf", 129),
                  ("Desk Lamp", 39)],
    "Office Supplies": [("Notebook Pack", 12), ("Gel Pens (12)", 9), ("Printer Paper", 28),
                        ("Stapler", 15), ("Desk Organizer", 22)],
    "Clothing": [("Running Shoes", 95), ("Winter Jacket", 140), ("Cotton T-Shirt", 19),
                 ("Denim Jeans", 55)],
}
MARGIN = {"Electronics": 0.18, "Furniture": 0.24, "Office Supplies": 0.35, "Clothing": 0.42}
CATEGORY_WEIGHT = {"Electronics": 0.32, "Furniture": 0.18, "Office Supplies": 0.30, "Clothing": 0.20}
REGIONS = {"North": 0.27, "South": 0.21, "East": 0.30, "West": 0.22}
REGION_BOOST = {"North": 1.0, "South": 0.92, "East": 1.08, "West": 1.0}

FIRST = ["Aarav", "Maya", "Liam", "Sofia", "Noah", "Zara", "Ethan", "Priya", "Lucas", "Amara",
         "Omar", "Chloe", "Ravi", "Hana", "Mateo", "Leah", "Yusuf", "Nina", "Kai", "Elena"]
LAST = ["Sharma", "Lopez", "Chen", "Patel", "Kim", "Nguyen", "Garcia", "Okafor", "Silva",
        "Khan", "Rossi", "Müller", "Haddad", "Ito", "Johnson"]


def build(seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    customers = [f"{f} {l}" for f in FIRST for l in LAST]
    customers = list(rng.choice(customers, size=140, replace=False))

    # Dates over 2 years with seasonality (Q4 peak) and ~15% growth in year 2
    days = pd.date_range("2024-01-01", "2025-12-31", freq="D")
    month_factor = np.array([0.8, 0.75, 0.9, 0.95, 1.0, 0.95, 0.9, 0.95, 1.05, 1.1, 1.35, 1.5])
    w = month_factor[days.month - 1] * np.where(days.year == 2025, 1.15, 1.0)
    dates = rng.choice(days, size=N_ORDERS, p=w / w.sum())
    dates = np.sort(dates)

    rows = []
    for i, date in enumerate(dates, start=1):
        cat = rng.choice(list(CATEGORY_WEIGHT), p=list(CATEGORY_WEIGHT.values()))
        product, base_price = PRODUCTS[cat][rng.integers(len(PRODUCTS[cat]))]
        region = rng.choice(list(REGIONS), p=list(REGIONS.values()))
        max_qty = 3 if base_price > 300 else 8 if base_price > 50 else 20
        qty = int(rng.integers(1, max_qty + 1))
        price = round(base_price * rng.uniform(0.93, 1.05) * REGION_BOOST[region], 2)
        revenue = round(qty * price, 2)
        margin = MARGIN[cat] + rng.normal(0, 0.06)
        profit = round(revenue * margin, 2)
        rows.append({
            "Order ID": f"ORD-{10000 + i}",
            "Order Date": pd.Timestamp(date).strftime("%Y-%m-%d"),
            "Customer Name": rng.choice(customers),
            "Product": product,
            "Category": cat,
            "Region": region,
            "Quantity": qty,
            "Unit Price": price,
            "Revenue": revenue,
            "Profit": profit,
        })
    df = pd.DataFrame(rows)

    # --- deliberate data-quality issues for the cleaning demo -------------------
    # 1) missing values
    for col, n in {"Customer Name": 9, "Region": 7, "Quantity": 5, "Profit": 8}.items():
        idx = rng.choice(df.index, size=n, replace=False)
        df.loc[idx, col] = np.nan
    # Quantity / Revenue consistency for rows with missing quantity is kept (revenue known)
    # 2) bulk-order outliers
    for idx in rng.choice(df.index, size=4, replace=False):
        df.loc[idx, "Quantity"] = 60
        df.loc[idx, "Revenue"] = round(60 * df.loc[idx, "Unit Price"], 2)
        df.loc[idx, "Profit"] = round(df.loc[idx, "Revenue"] * 0.2, 2)
    # 3) exact duplicate rows (double-submitted orders)
    dups = df.sample(n=8, random_state=seed)
    df = pd.concat([df, dups]).sort_values("Order Date", kind="stable").reset_index(drop=True)
    df["Quantity"] = df["Quantity"].astype("Int64")  # keep whole numbers despite NaNs
    return df


if __name__ == "__main__":
    data = build()
    data.to_csv(OUT, index=False)
    print(f"Wrote {len(data)} rows to {OUT}")

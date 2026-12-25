"""Workstream A: load the existing CSV, validate it and reconcile with published findings."""
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import save_table

DATA_PATH = Path(__file__).resolve().parents[2] / "Dataset" / "Retail_Sales_Dataset.csv"

NUMERIC_COLUMNS = ["Time for shipping", "sales", "quantity", "discount", "profit",
                   "shipping_cost", "year"]
TEXT_COLUMNS = ["order_id", "ship_mode", "customer_name", "segment", "state", "country",
                "market", "region", "product_id", "category", "sub_category",
                "product_name", "order_priority"]
DATE_COLUMNS = ["order_date", "ship_date"]

HIGH_DISCOUNT = 0.30  # the project standard is ABOVE 30%, not "30% or more"
TOLERANCE = 1e-9      # protects comparisons such as 0.3 > 0.3 from floating-point noise


# Published figures that this CSV cannot reproduce exactly, with the reason.
KNOWN_DIFFERENCES = {
    "margin % at zero discount":
        "The BRD counts 461 fewer lines at 0% and 461 more in the 0-10% band than the CSV. "
        "Likely cause (inferred): tiny discounts were rounded to 0 in the exported CSV. "
        "See published_discount_band_comparison.csv.",
}

# Discount-band table printed in the existing BRD: lines, sales, profit.
PUBLISHED_BANDS = {
    "0%": (29009, 6992734, 1770695), ">0-10%": (4679, 1962633, 339767),
    ">10-20%": (6274, 1757296, 173255), ">20-30%": (967, 382540, -21156),
    ">30%": (10361, 1547702, -793526),
}


def above(discount, threshold):
    """True where the discount is strictly above the threshold."""
    return discount > threshold + TOLERANCE


def parse_number(column):
    """Convert text such as '1,648' to 1648. Raises an error on anything unreadable."""
    cleaned = column.str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="raise")


def read_raw(path=DATA_PATH):
    """Read every column as text so that no value is silently converted."""
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str)


def load_data(path=DATA_PATH):
    """Return the typed dataset with the derived pricing columns."""
    raw = read_raw(path)
    missing = set(NUMERIC_COLUMNS + TEXT_COLUMNS + DATE_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    df = raw.copy()
    for column in NUMERIC_COLUMNS:
        df[column] = parse_number(df[column])
    for column in DATE_COLUMNS:
        df[column] = pd.to_datetime(df[column], format="%d-%m-%Y")

    if ((df["discount"] < 0) | (df["discount"] >= 1)).any():
        raise ValueError("Discount must be between 0 and 1 (1 excluded).")

    df["list_value"] = df["sales"] / (1 - df["discount"])  # price before discount
    df["implied_cost"] = df["sales"] - df["profit"]
    df["is_loss"] = (df["profit"] < 0).astype(int)
    # One line has sales rounded to 0, so its margin is left empty instead of infinite.
    df["margin"] = df["profit"] / df["sales"].where(df["sales"] > 0)
    return df


def quality_report(df, raw):
    """One row per check. WARN means: usable, but know about it."""
    rows = []

    def add(check, value, ok, note=""):
        rows.append({"check": check, "value": value,
                     "status": "PASS" if ok else "WARN", "note": note})

    add("missing values in raw file", int(raw.isna().sum().sum()), raw.isna().sum().sum() == 0)
    comma_values = int(raw["sales"].str.contains(",").sum())
    add("sales values with thousands separator", comma_values, comma_values == 0,
        "Parsed explicitly by parse_number()")
    add("fully duplicated rows", int(raw.duplicated().sum()), raw.duplicated().sum() == 0)
    repeated = int(df.duplicated(["order_id", "product_id"]).sum())
    add("repeated order_id + product_id lines", repeated, repeated == 0,
        "Kept: rows differ in other columns")
    shared = int((df.groupby("order_id")["customer_name"].nunique() > 1).sum())
    add("order_id shared by more than one customer", shared, shared == 0,
        "order_id is not a unique order key; kept together in bootstrap and splits")
    cross_year = int((df.groupby("order_id")["year"].nunique() > 1).sum())
    add("order_id spanning more than one year", cross_year, cross_year == 0)
    zero_sales = int((df["sales"] <= 0).sum())
    add("lines with zero or negative sales", zero_sales, zero_sales == 0,
        "Sales is rounded to whole units; margin left empty for these")
    add("quantity below 1 or not whole", int(((df["quantity"] < 1) | (df["quantity"] % 1 != 0)).sum()),
        ((df["quantity"] >= 1) & (df["quantity"] % 1 == 0)).all())
    add("ship date before order date", int((df["ship_date"] < df["order_date"]).sum()),
        (df["ship_date"] >= df["order_date"]).all())
    add("year column disagrees with order date", int((df["year"] != df["order_date"].dt.year).sum()),
        (df["year"] == df["order_date"].dt.year).all())
    add("negative implied cost", int((df["implied_cost"] < 0).sum()), (df["implied_cost"] >= 0).all())
    add("categories", df["category"].nunique(), df["category"].nunique() == 3)
    add("sub-categories", df["sub_category"].nunique(), df["sub_category"].nunique() == 17)
    add("distinct discount levels", df["discount"].nunique(), True)
    add("maximum discount", df["discount"].max(), df["discount"].max() < 1)
    return pd.DataFrame(rows)


def reconcile(df):
    """Compare Python results with figures published by the existing project."""
    high = df[above(df["discount"], HIGH_DISCOUNT)]
    total_sales, total_profit = df["sales"].sum(), df["profit"].sum()
    orders = df["order_id"].nunique()

    def margin_pct(mask):
        return 100 * df.loc[mask, "profit"].sum() / df.loc[mask, "sales"].sum()

    checks = [  # metric, expected, actual, allowed difference
        ("transaction lines", 51290, len(df), 0),
        ("unique order_id", 25035, orders, 0),
        ("customers", 795, df["customer_name"].nunique(), 0),
        ("total sales", 12642905, total_sales, 1),
        ("total profit", 1469034.82, total_profit, 0.01),
        ("profit margin %", 11.62, 100 * total_profit / total_sales, 0.005),
        ("average order value", 505.01, total_sales / orders, 0.005),
        ("lines with discount above 30%", 10361, len(high), 0),
        ("profit on discount above 30%", -793526.50, high["profit"].sum(), 0.05),
        ("margin % at zero discount", 25.32, margin_pct(df["discount"] == 0), 0.005),
        ("margin % above 30% discount", -51.27, margin_pct(above(df["discount"], 0.30)), 0.005),
        ("Tables margin %", -8.47, margin_pct(df["sub_category"] == "Tables"), 0.005),
        ("Southeast Asia margin %", 2.02, margin_pct(df["region"] == "Southeast Asia"), 0.005),
        ("sales 2014", 4.30e6, df.loc[df["year"] == 2014, "sales"].sum(), 5000),
    ]
    rows = []
    for metric, expected, actual, tolerance in checks:
        note = ""
        if abs(actual - expected) <= tolerance + 1e-9:
            status = "PASS"
        elif metric in KNOWN_DIFFERENCES:
            status, note = "EXPLAINED", KNOWN_DIFFERENCES[metric]
        else:
            status = "FAIL"
        rows.append({"metric": metric, "expected": expected, "actual": actual,
                     "difference": actual - expected, "tolerance": tolerance,
                     "status": status, "note": note})
    return pd.DataFrame(rows)


def band_comparison(df):
    """CSV results next to the BRD's discount-band table."""
    d = df["discount"]
    masks = {"0%": d == 0, ">0-10%": (d > 0) & ~above(d, 0.10),
             ">10-20%": above(d, 0.10) & ~above(d, 0.20),
             ">20-30%": above(d, 0.20) & ~above(d, 0.30), ">30%": above(d, 0.30)}
    rows = []
    for band, mask in masks.items():
        lines, sales, profit = PUBLISHED_BANDS[band]
        rows.append({"discount_band": band, "published_lines": lines, "csv_lines": int(mask.sum()),
                     "published_sales": sales, "csv_sales": df.loc[mask, "sales"].sum(),
                     "published_profit": profit, "csv_profit": df.loc[mask, "profit"].sum()})
    return pd.DataFrame(rows)


def threshold_definitions(df):
    """Show why 'above 30%' and '30% or more' must not be mixed up."""
    rows = []
    for label, mask in [("above 30% (project standard)", above(df["discount"], 0.30)),
                        ("30% or more (not used)", df["discount"] >= 0.30 - TOLERANCE)]:
        rows.append({"definition": label, "lines": int(mask.sum()),
                     "profit": df.loc[mask, "profit"].sum()})
    return pd.DataFrame(rows)


def run(df=None):
    df = load_data() if df is None else df
    tables = {"data_quality_report": quality_report(df, read_raw()),
              "reconciliation": reconcile(df),
              "discount_threshold_definitions": threshold_definitions(df),
              "published_discount_band_comparison": band_comparison(df)}
    for name, table in tables.items():
        save_table(table, name)
    return tables

"""Workstream C: re-price past lines under discount caps.

This is arithmetic on historical lines, NOT a forecast and NOT causal evidence:
  list value      = sales / (1 - discount)
  implied cost    = sales - profit
  scenario sales  = list value * (1 - new discount)
  scenario profit = scenario sales - implied cost
"Retention" is an assumption: the share of RE-PRICED lines that would still be bought.
A lost line removes both its sales and its profit (or loss).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .data import HIGH_DISCOUNT, above, load_data
from .utils import save_figure, save_table

CAPS = [0.0, 0.10, 0.20, 0.30]
RETENTION = [1.00, 0.75, 0.50, 0.25]


def price_lines(df, new_discount):
    """Sales and profit of each line at a new discount, holding cost and quantity fixed."""
    sales = df["list_value"] * (1 - new_discount)
    return sales, sales - df["implied_cost"]


def scenario_lines(df, cap, retention):
    """Apply a cap. Only lines above the cap are changed; discounts are never increased."""
    new_discount = np.minimum(df["discount"], cap)
    changed = above(df["discount"], cap)
    sales, profit = price_lines(df, new_discount)
    weight = np.where(changed, retention, 1.0)
    return pd.DataFrame({"new_discount": new_discount, "changed": changed,
                         "sales": sales * weight, "profit": profit * weight}, index=df.index)


def high_discount_only_countries(df):
    """Countries whose every line is discounted above 30%."""
    lowest = df.groupby("country")["discount"].min()
    return sorted(lowest[above(lowest, HIGH_DISCOUNT)].index)


def breakeven_discount(df):
    """Typical discount at which a line stops making money, per sub-category.

    Uses the median cost / list value ratio. Fit this on PAST data only when
    it is used as a prediction rule.
    """
    usable = df[df["list_value"] > 0]
    ratio = (usable["implied_cost"] / usable["list_value"]).groupby(usable["sub_category"]).median()
    return (1 - ratio).rename("breakeven_discount")


def summarise(df, group_column=None):
    """Actual vs scenario totals for every cap and retention level."""
    groups = df[group_column] if group_column else pd.Series("All lines", index=df.index)
    name = group_column or "scope"
    rows = []
    for cap in CAPS:
        full = scenario_lines(df, cap, 1.0)
        for retention in RETENTION:
            lines = scenario_lines(df, cap, retention)
            for group, index in df.groupby(groups, sort=True).groups.items():
                changed = full.loc[index, "changed"]
                actual_sales = df.loc[index, "sales"].sum()
                actual_profit = df.loc[index, "profit"].sum()
                scenario_sales = lines.loc[index, "sales"].sum()
                scenario_profit = lines.loc[index, "profit"].sum()
                affected_actual = df.loc[index, "profit"][changed].sum()
                affected_scenario = full.loc[index, "profit"][changed].sum()
                # Retention needed to match actual profit; 0 = better even if all are lost.
                needed = (max(affected_actual / affected_scenario, 0.0)
                          if affected_scenario > 0 else np.nan)
                rows.append({name: group, "discount_cap": cap, "retention": retention,
                             "lines_repriced": int(changed.sum()),
                             "actual_sales": actual_sales, "scenario_sales": scenario_sales,
                             "sales_difference": scenario_sales - actual_sales,
                             "actual_profit": actual_profit, "scenario_profit": scenario_profit,
                             "profit_difference": scenario_profit - actual_profit,
                             "retention_needed_to_match_actual_profit": needed})
    return pd.DataFrame(rows)


def reproduction_check(df):
    """Using each line's real discount must give back the real sales and profit."""
    sales, profit = price_lines(df, df["discount"])
    rows = []
    for metric, scenario, actual in [("sales", sales, df["sales"]), ("profit", profit, df["profit"])]:
        worst = (scenario - actual).abs().max()
        total_gap = scenario.sum() - actual.sum()
        rows.append({"metric": metric, "actual_total": actual.sum(), "scenario_total": scenario.sum(),
                     "largest_line_difference": worst,
                     "status": "PASS" if worst < 1e-6 and abs(total_gap) < 1e-4 else "FAIL"})
    return pd.DataFrame(rows)


def make_figures(totals, breakeven):
    grid = totals.pivot(index="discount_cap", columns="retention", values="profit_difference")
    grid = grid[RETENTION] / 1000
    grid.index = [f"{cap:.0%}" for cap in grid.index]
    grid.columns = [f"{r:.0%}" for r in grid.columns]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    sns.heatmap(grid, annot=True, fmt=",.0f", cmap="RdBu", center=0, ax=ax)
    ax.set(xlabel="retention of re-priced lines (assumed)", ylabel="discount cap",
           title="Hypothetical profit difference vs actual, thousands")
    save_figure(fig, "06_scenario_profit_difference")

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ordered = breakeven.sort_values("breakeven_discount")
    ax.barh(ordered["sub_category"], 100 * ordered["breakeven_discount"], color="steelblue")
    ax.set(xlabel="typical break-even discount %", title="Break-even discount by sub-category")
    save_figure(fig, "07_breakeven_discount")


def run(df=None):
    df = load_data() if df is None else df
    countries = high_discount_only_countries(df)
    grouped = df.assign(country_group=np.where(df["country"].isin(countries),
                                               "Never at 30% or below", "All other countries"))
    breakeven = breakeven_discount(df).reset_index()
    tables = {"scenario_totals": summarise(df),
              "scenario_by_subcategory": summarise(df, "sub_category"),
              "scenario_by_market": summarise(df, "market"),
              "scenario_by_country_group": summarise(grouped, "country_group"),
              "breakeven_by_subcategory": breakeven,
              "scenario_reproduction_check": reproduction_check(df),
              "high_discount_only_countries": (
                  df[df["country"].isin(countries)].groupby("country")
                  .agg(lines=("profit", "size"), minimum_discount=("discount", "min"),
                       sales=("sales", "sum"), profit=("profit", "sum")).reset_index())}
    for name, table in tables.items():
        save_table(table, name)
    make_figures(tables["scenario_totals"], breakeven)
    return tables

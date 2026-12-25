"""Workstream B: how strong and how consistent is the discount-profit relationship?

All confidence intervals use a CLUSTER bootstrap: whole orders (order_id) are resampled,
because lines inside one order are not independent of each other.
Everything here describes association. Nothing here proves that discounts cause losses.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats as sps
from statsmodels.stats.multitest import multipletests

from .data import HIGH_DISCOUNT, above, load_data
from .utils import SEED, save_figure, save_table

BAND_ORDER = ["0%", ">0-10%", ">10-20%", ">20-30%", ">30%"]


def discount_band(discount):
    edges = [-1, 0, 0.10 + 1e-9, 0.20 + 1e-9, 0.30 + 1e-9, 1]
    return pd.cut(discount, bins=edges, labels=BAND_ORDER)


# ---------------------------------------------------------------- bootstrap
def resample_order_counts(n_orders, rng):
    """Draw n_orders orders with replacement; return how often each one was drawn."""
    return np.bincount(rng.integers(0, n_orders, n_orders), minlength=n_orders)


def lines_for_orders(order_codes, counts):
    """Line positions for a bootstrap draw: a drawn order brings ALL of its lines."""
    return np.repeat(np.arange(len(order_codes)), counts[order_codes])


def high_low_sums(df):
    """One row per order: totals needed for margin and loss rate, split high vs low."""
    high = above(df["discount"], HIGH_DISCOUNT).to_numpy()
    parts = {"order_id": df["order_id"].to_numpy()}
    for name, mask in [("high", high), ("low", ~high)]:
        parts[f"{name}_profit"] = df["profit"].to_numpy() * mask
        parts[f"{name}_sales"] = df["sales"].to_numpy() * mask
        parts[f"{name}_losses"] = df["is_loss"].to_numpy() * mask
        parts[f"{name}_lines"] = mask.astype(int)
    return pd.DataFrame(parts).groupby("order_id").sum()


def _differences(t):
    """High-minus-low differences, in percentage points. t maps column name to total."""
    margin = 100 * (t["high_profit"] / t["high_sales"] - t["low_profit"] / t["low_sales"])
    loss = 100 * (t["high_losses"] / t["high_lines"] - t["low_losses"] / t["low_lines"])
    return margin, loss


def bootstrap_differences(df, n_boot=2000, seed=SEED):
    """Margin and loss-rate differences (high vs low discount) with 95% intervals."""
    sums = high_low_sums(df)
    values, names = sums.to_numpy(dtype=float), list(sums.columns)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        for i in range(n_boot):
            totals = resample_order_counts(len(values), rng) @ values
            draws[i] = _differences(dict(zip(names, totals)))
    point = _differences(dict(zip(names, values.sum(axis=0))))
    low, high = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return {"margin_diff_pp": point[0], "margin_diff_low": low[0], "margin_diff_high": high[0],
            "loss_rate_diff_pp": point[1], "loss_rate_diff_low": low[1],
            "loss_rate_diff_high": high[1]}


def spearman_with_interval(df, n_boot=500, seed=SEED):
    """Rank correlation between discount and line margin, resampling whole orders."""
    data = df.dropna(subset=["margin"])
    codes, orders = pd.factorize(data["order_id"])
    x, y = data["discount"].to_numpy(), data["margin"].to_numpy()
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        counts = resample_order_counts(len(orders), rng)
        chosen = lines_for_orders(codes, counts)
        draws.append(sps.spearmanr(x[chosen], y[chosen]).statistic)
    low, high = np.percentile(draws, [2.5, 97.5])
    return pd.DataFrame([{"pair": "discount vs line margin", "rho": sps.spearmanr(x, y).statistic,
                          "ci_low": low, "ci_high": high, "lines": len(data),
                          "bootstrap_samples": n_boot}])


# ---------------------------------------------------------------- tests
def mann_whitney(df):
    """Mann-Whitney U on line margins, with Cliff's delta as the effect size (-1 to 1)."""
    data = df.dropna(subset=["margin"])
    mask = above(data["discount"], HIGH_DISCOUNT)
    a, b = data.loc[mask, "margin"], data.loc[~mask, "margin"]
    result = sps.mannwhitneyu(a, b, alternative="two-sided")
    return {"n_high": len(a), "n_low": len(b), "u_statistic": result.statistic,
            "p_value": result.pvalue,
            "cliffs_delta": 2 * result.statistic / (len(a) * len(b)) - 1,
            "median_margin_high_pct": 100 * a.median(), "median_margin_low_pct": 100 * b.median()}


def chi_square_bands(df):
    """Is the share of loss lines the same in every discount band?"""
    table = pd.crosstab(discount_band(df["discount"]), df["is_loss"])
    chi2, p, dof, _ = sps.chi2_contingency(table)
    cramers_v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
    return pd.DataFrame([{"chi_square": chi2, "degrees_of_freedom": dof, "p_value": p,
                          "cramers_v": cramers_v}])


def holm_adjust(p_values):
    """Holm correction: protects against false positives when running many tests."""
    return multipletests(p_values, method="holm")[1]


def compare_within(df, group_column, min_lines, n_boot=1000):
    """Repeat the high-vs-low comparison inside each sub-category or country."""
    rows = []
    for number, (name, part) in enumerate(df.groupby(group_column, sort=True)):
        high = above(part["discount"], HIGH_DISCOUNT)
        if high.sum() < min_lines or (~high).sum() < min_lines:
            continue
        test = mann_whitney(part)
        rows.append({group_column: name, "lines_high": int(high.sum()),
                     "lines_low": int((~high).sum()),
                     "margin_high_pct": 100 * part.loc[high, "profit"].sum() / part.loc[high, "sales"].sum(),
                     "margin_low_pct": 100 * part.loc[~high, "profit"].sum() / part.loc[~high, "sales"].sum(),
                     **bootstrap_differences(part, n_boot, SEED + number),
                     "cliffs_delta": test["cliffs_delta"], "p_value": test["p_value"]})
    result = pd.DataFrame(rows)
    result["p_holm"] = holm_adjust(result["p_value"])
    return result


# ---------------------------------------------------------------- description
def descriptives(df):
    quantiles = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    columns = df[["sales", "profit", "discount", "margin", "quantity"]]
    table = columns.describe(percentiles=quantiles).T.reset_index()
    return table.rename(columns={"index": "variable"})


def band_summary(df):
    grouped = df.groupby(discount_band(df["discount"]), observed=False)
    table = grouped.agg(lines=("profit", "size"), orders=("order_id", "nunique"),
                        sales=("sales", "sum"), profit=("profit", "sum"),
                        loss_rate_pct=("is_loss", "mean"), median_line_margin_pct=("margin", "median"))
    table["margin_pct"] = 100 * table["profit"] / table["sales"]
    table[["loss_rate_pct", "median_line_margin_pct"]] *= 100
    return table.rename_axis("discount_band").reset_index()


def outliers(df):
    """IQR rule. Outliers are reported, NOT removed: large losses are real records."""
    rows = []
    for column in ["sales", "profit", "margin"]:
        values = df[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        flagged = df.loc[values.index][(values < low) | (values > high)]
        rows.append({"variable": column, "lower_fence": low, "upper_fence": high,
                     "outlier_lines": len(flagged), "share_pct": 100 * len(flagged) / len(values),
                     "profit_of_outliers": flagged["profit"].sum()})
    return pd.DataFrame(rows)


def confounding(df):
    """How much of the variation in discount is explained by country, market, sub-category?"""
    total = ((df["discount"] - df["discount"].mean()) ** 2).sum()
    rows = []
    for column in ["country", "market", "sub_category"]:
        group_mean = df.groupby(column)["discount"].transform("mean")
        levels = df.groupby(column)["discount"].nunique()
        rows.append({"grouping": column,
                     "discount_variance_explained_pct": 100 * (1 - ((df["discount"] - group_mean) ** 2).sum() / total),
                     "groups": len(levels), "groups_with_one_discount_level": int((levels == 1).sum())})
    return pd.DataFrame(rows)


def make_figures(df, subcategory, country, correlations):
    bands = band_summary(df)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, column, title in [(axes[0], "margin_pct", "Profit margin % by discount band"),
                              (axes[1], "loss_rate_pct", "Share of loss-making lines %")]:
        ax.bar(bands["discount_band"].astype(str), bands[column], color="steelblue")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(title)
    save_figure(fig, "01_discount_bands")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    # Bins spaced to match the symmetric-log axis (equal-width bins would mislead near zero).
    steps = np.logspace(1, 4, 40)
    bins = np.concatenate([-steps[::-1], np.linspace(-10, 10, 11)[1:-1], steps])
    axes[0].hist(df["profit"], bins=bins)
    axes[0].set_xscale("symlog", linthresh=10)
    axes[0].set_yscale("log")
    axes[0].set_title("Line profit distribution (log scales)")
    sns.boxplot(x=discount_band(df["discount"]), y=100 * df["margin"], ax=axes[1], showfliers=False)
    axes[1].set_title("Line margin % by band (outliers hidden)")
    axes[1].set_xlabel("discount band")
    axes[1].set_ylabel("margin %")
    save_figure(fig, "02_distributions")

    fig, ax = plt.subplots(figsize=(6.5, 5))
    sns.heatmap(correlations.set_index("variable"), annot=True, fmt=".2f", cmap="RdBu_r",
                vmin=-1, vmax=1, ax=ax)
    ax.set_ylabel("")
    ax.set_title("Spearman correlation (line level)")
    save_figure(fig, "03_spearman_heatmap")

    for table, column, name in [(subcategory, "sub_category", "04_within_subcategory"),
                                (country, "country", "05_within_country")]:
        ordered = table.sort_values("margin_diff_pp")
        fig, ax = plt.subplots(figsize=(8, 6))
        errors = [ordered["margin_diff_pp"] - ordered["margin_diff_low"],
                  ordered["margin_diff_high"] - ordered["margin_diff_pp"]]
        ax.errorbar(ordered["margin_diff_pp"], ordered[column], xerr=errors, fmt="o", capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("Margin difference, percentage points (above 30% minus 30% or less)")
        ax.set_title(f"High-discount margin gap within each {column.replace('_', '-')} (95% CI)")
        save_figure(fig, name)


def run(df=None):
    df = load_data() if df is None else df
    correlations = (df[["sales", "quantity", "discount", "profit", "margin", "shipping_cost"]]
                    .corr(method="spearman").rename_axis("variable").reset_index())
    overall = {"comparison": "above 30% vs 30% or less", **mann_whitney(df),
               **bootstrap_differences(df)}
    subcategory = compare_within(df, "sub_category", min_lines=30)
    country = compare_within(df, "country", min_lines=30)
    tables = {"descriptive_statistics": descriptives(df),
              "discount_band_summary": band_summary(df),
              "outlier_summary": outliers(df),
              "spearman_matrix": correlations,
              "spearman_discount_margin": spearman_with_interval(df),
              "overall_high_vs_low_discount": pd.DataFrame([overall]),
              "chi_square_loss_by_band": chi_square_bands(df),
              "within_subcategory_comparison": subcategory,
              "within_country_comparison": country,
              "discount_confounding": confounding(df)}
    for name, table in tables.items():
        save_table(table, name)
    make_figures(df, subcategory, country, correlations)
    return tables

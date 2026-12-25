import numpy as np
import pandas as pd
import pytest

from src import data, stats


def test_thousands_separators_are_parsed():
    assert data.parse_number(pd.Series(["1,648", " 22 ", "3,029,000"])).tolist() == [1648, 22, 3029000]


def test_unreadable_numbers_raise():
    with pytest.raises(ValueError):
        data.parse_number(pd.Series(["12", "abc"]))


def test_reconciliation_has_no_unexplained_failures(df):
    result = data.reconcile(df)
    assert not (result["status"] == "FAIL").any()
    assert result.loc[result["status"] == "EXPLAINED", "metric"].tolist() == ["margin % at zero discount"]


def test_above_30_is_strict(df):
    assert not data.above(pd.Series([0.30, 0.1 * 3]), 0.30).any()
    high = df[data.above(df["discount"], 0.30)]
    assert len(high) == 10361
    assert high["profit"].sum() == pytest.approx(-793526.47, abs=0.01)
    definitions = data.threshold_definitions(df)
    assert definitions["lines"].tolist() == [10361, 10701]


def test_derived_columns(df):
    np.testing.assert_allclose(df["list_value"] * (1 - df["discount"]), df["sales"])
    np.testing.assert_allclose(df["sales"] - df["implied_cost"], df["profit"])


def test_band_comparison_covers_every_line(df):
    bands = data.band_comparison(df)
    assert bands["csv_lines"].sum() == bands["published_lines"].sum() == len(df)


def test_bootstrap_keeps_orders_whole():
    codes = np.array([0, 0, 0, 1, 2, 2])
    counts = np.array([2, 0, 1])  # order 0 drawn twice, order 1 not at all
    chosen = stats.lines_for_orders(codes, counts)
    assert np.bincount(chosen, minlength=6).tolist() == [2, 2, 2, 0, 1, 1]


def test_bootstrap_sums_have_one_row_per_order(df):
    sums = stats.high_low_sums(df)
    assert len(sums) == df["order_id"].nunique()
    assert (sums["high_lines"] + sums["low_lines"]).sum() == len(df)
    counts = stats.resample_order_counts(len(sums), np.random.default_rng(0))
    assert counts.sum() == len(sums)


def test_holm_correction_known_example():
    np.testing.assert_allclose(stats.holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_all_subcategories_are_compared(df):
    table = stats.compare_within(df, "sub_category", min_lines=30, n_boot=50)
    assert len(table) == 17
    assert (table["p_holm"] >= table["p_value"]).all()

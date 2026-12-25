import numpy as np
import pandas as pd
import pytest

from src import scenarios


def two_lines():
    # Line 1: list 100, cost 70, discount 20%.  Line 2: list 50, cost 40, no discount.
    return pd.DataFrame({"list_value": [100.0, 50.0], "discount": [0.2, 0.0],
                         "sales": [80.0, 50.0], "profit": [10.0, 10.0],
                         "implied_cost": [70.0, 40.0]})


def test_hand_calculated_example():
    lines = scenarios.scenario_lines(two_lines(), cap=0.1, retention=1.0)
    np.testing.assert_allclose(lines["sales"], [90, 50])
    np.testing.assert_allclose(lines["profit"], [20, 10])


def test_retention_applies_only_to_repriced_lines():
    lines = scenarios.scenario_lines(two_lines(), cap=0.1, retention=0.5)
    np.testing.assert_allclose(lines["sales"], [45, 50])
    np.testing.assert_allclose(lines["profit"], [10, 10])


def test_cap_never_increases_a_discount(df):
    for cap in scenarios.CAPS:
        lines = scenarios.scenario_lines(df, cap, 1.0)
        assert (lines["new_discount"] <= df["discount"] + 1e-12).all()


def test_actual_discount_reproduces_actual_results(df):
    assert (scenarios.reproduction_check(df)["status"] == "PASS").all()
    lines = scenarios.scenario_lines(df, cap=1.0, retention=0.25)  # nothing is above 100%
    assert lines["sales"].sum() == pytest.approx(df["sales"].sum())
    assert lines["profit"].sum() == pytest.approx(df["profit"].sum())


def test_every_cap_and_retention_combination_is_reported(df):
    totals = scenarios.summarise(df)
    assert len(totals) == len(scenarios.CAPS) * len(scenarios.RETENTION)


def test_group_results_add_up_to_totals(df):
    totals = scenarios.summarise(df).groupby(["discount_cap", "retention"])["scenario_profit"].sum()
    for column in ["sub_category", "market"]:
        parts = scenarios.summarise(df, column).groupby(["discount_cap", "retention"])["scenario_profit"].sum()
        np.testing.assert_allclose(parts, totals)


def test_countries_never_at_30_or_below(df):
    countries = scenarios.high_discount_only_countries(df)
    assert len(countries) == 20
    assert df["country"].isin(countries).sum() == 5018

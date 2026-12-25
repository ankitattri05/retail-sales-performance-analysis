import pandas as pd
import pytest

from src import models
from src.features import FORBIDDEN, build_features, chronological_split, feature_columns
from src.scenarios import breakeven_discount


def corrupt_2014_outcomes(df):
    """Change every 2014 result while leaving quote-time information alone."""
    changed = df.copy()
    rows = changed["order_date"].dt.year == 2014
    changed.loc[rows, "profit"] = -changed.loc[rows, "profit"]
    changed.loc[rows, "is_loss"] = 1 - changed.loc[rows, "is_loss"]
    changed.loc[rows, "implied_cost"] = changed.loc[rows, "sales"] - changed.loc[rows, "profit"]
    changed.loc[rows, "shipping_cost"] = 0
    return changed


@pytest.mark.parametrize("include_country", [True, False])
def test_no_forbidden_feature(df, include_country):
    columns = list(build_features(df, include_country).columns)
    assert columns == feature_columns(include_country)
    assert not set(columns) & set(FORBIDDEN + ["sales"])
    assert ("country" in columns) == include_country


def test_features_ignore_outcome_columns(df):
    changed = df.assign(profit=0, margin=0, implied_cost=0, is_loss=0, shipping_cost=0)
    pd.testing.assert_frame_equal(build_features(df), build_features(changed))


def test_split_is_chronological_and_keeps_orders_together(df):
    parts = chronological_split(df)
    assert parts["train"]["order_date"].max() < parts["validation"]["order_date"].min()
    assert parts["development"]["order_date"].max() < parts["test"]["order_date"].min()
    assert not set(parts["development"]["order_id"]) & set(parts["test"]["order_id"])


def test_order_crossing_a_boundary_is_rejected(df):
    broken = df.copy()
    broken.loc[broken["order_date"].dt.year == 2014, "order_id"] = broken["order_id"].iloc[0]
    with pytest.raises(ValueError):
        chronological_split(broken)


def test_breakeven_rule_learns_from_history_only(df):
    before = breakeven_discount(chronological_split(df)["development"])
    after = breakeven_discount(chronological_split(corrupt_2014_outcomes(df))["development"])
    pd.testing.assert_series_equal(before, after)


def test_2014_outcomes_cannot_influence_training_or_thresholds(df, monkeypatch):
    """Future-outcome invariance check with a smaller deterministic model grid.

    Production model settings remain unchanged. The test reduces the grid and forest
    size because it runs the complete fitting workflow twice solely to perturb 2014 labels.
    """
    original_forest = models.RandomForestClassifier

    def fast_forest(**kwargs):
        kwargs.pop("n_estimators", None)
        return original_forest(n_estimators=20, **kwargs)

    monkeypatch.setattr(models, "RandomForestClassifier", fast_forest)
    monkeypatch.setattr(models, "GRIDS", {
        "Logistic Regression": [{"C": 1.0}],
        "Random Forest": [{"min_samples_leaf": 20}],
    })
    validation_a, _, predictions_a = models.fit_approaches(df)
    validation_b, _, predictions_b = models.fit_approaches(corrupt_2014_outcomes(df))
    pd.testing.assert_frame_equal(validation_a, validation_b)
    for key, (score, flag) in predictions_a.items():
        assert (score == predictions_b[key][0]).all(), key
        assert (flag == predictions_b[key][1]).all(), key

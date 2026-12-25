import pandas as pd
import pytest

from src import forecast


@pytest.fixture(scope="module")
def series(df):
    return forecast.monthly_sales(df)


def test_48_complete_months(df, series):
    assert len(series) == 48
    assert series.sum() == pytest.approx(df["sales"].sum())


@pytest.mark.parametrize("horizon,origins", [(3, 10), (6, 7)])
def test_backtest_windows(series, horizon, origins):
    result = forecast.backtest(series, horizon)
    assert (result["train_end"] < result["target_month"]).all()
    assert result["target_month"].max() <= pd.Timestamp("2013-12-01")
    assert result["train_end"].min() == pd.Timestamp("2012-12-01")  # 24 months
    assert result["train_end"].nunique() == origins


@pytest.mark.parametrize("model_name", list(forecast.MODELS))
def test_future_values_cannot_change_a_forecast(series, model_name):
    changed = series.copy()
    changed.iloc[30:] = changed.iloc[30:] * 100
    before, _ = forecast.forecast_from(series, 30, 6, model_name)
    after, _ = forecast.forecast_from(changed, 30, 6, model_name)
    assert (before == after).all()


@pytest.mark.parametrize("horizon", forecast.HORIZONS)
def test_2014_months_are_scored_once(series, horizon):
    result = forecast.evaluate_2014(series, horizon)
    assert (result["train_end"] < result["target_month"]).all()
    for _, part in result.groupby("model"):
        assert part["target_month"].tolist() == list(series.index[-12:])


@pytest.mark.parametrize("complex_wape,expected", [(9.5, "Seasonal naive"), (8.9, "Holt-Winters")])
def test_ten_percent_selection_rule(complex_wape, expected):
    scores = pd.DataFrame({"model": ["Seasonal naive", "Holt-Winters"], "wape_pct": [10.0, complex_wape]})
    assert forecast.select_model(scores)["selected"] == expected


def test_2014_cannot_change_model_selection(series):
    changed = series.copy()
    changed.iloc[36:] = 1.0
    pd.testing.assert_frame_equal(forecast.backtest(series, 3), forecast.backtest(changed, 3))

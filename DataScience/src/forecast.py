"""Workstream E: forecast total monthly sales.

Rolling-origin backtest: stand at a point in the past, forecast the next h months using
only earlier months, then move forward one month and repeat. Selection uses 2011-2013 only.
2014 was already seen in the existing dashboard, so it is a historical check, not a holdout.
"""
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .data import load_data
from .utils import save_figure, save_table

HORIZONS = [3, 6]
INITIAL_MONTHS = 24
REQUIRED_IMPROVEMENT = 0.10  # relative WAPE gain a complex model must show
NAIVE_MODELS = ["Seasonal naive", "Seasonal naive with growth"]


def monthly_sales(df):
    series = df.groupby(df["order_date"].dt.to_period("M"))["sales"].sum().sort_index()
    series.index = series.index.to_timestamp()
    series = series.asfreq("MS")
    if series.isna().any():
        raise ValueError("There is a month with no sales records.")
    return series.astype(float)


def seasonal_naive(history, h):
    """Next January = last January, and so on (h up to 12)."""
    return history.to_numpy()[-12:][:h]


def seasonal_naive_growth(history, h):
    """Last year's month, scaled by growth of the last 12 months over the 12 before."""
    values = history.to_numpy()
    growth = values[-12:].sum() / values[-24:-12].sum()
    return seasonal_naive(history, h) * growth


def holt_winters(history, h):
    """Exponential smoothing: level + additive trend + multiplicative season."""
    fit = ExponentialSmoothing(history, trend="add", seasonal="mul", seasonal_periods=12,
                               initialization_method="estimated").fit()
    return np.asarray(fit.forecast(h))


def _sarima(history, h, order, seasonal_order, trend):
    fit = SARIMAX(np.log(history), order=order, seasonal_order=seasonal_order,
                  trend=trend).fit(disp=False, maxiter=200)
    return np.exp(np.asarray(fit.forecast(h)))  # modelled on logs, converted back


def sarima_ar(history, h):
    return _sarima(history, h, (1, 0, 0), (0, 1, 0, 12), "c")


def sarima_airline(history, h):
    return _sarima(history, h, (0, 1, 1), (0, 1, 1, 12), None)


MODELS = {"Seasonal naive": seasonal_naive,
          "Seasonal naive with growth": seasonal_naive_growth,
          "Holt-Winters": holt_winters,
          "SARIMA (1,0,0)(0,1,0)12 with drift": sarima_ar,
          "SARIMA (0,1,1)(0,1,1)12": sarima_airline}


def forecast_from(series, origin, horizon, model_name):
    """Forecast using ONLY the first `origin` months. Returns values and warning count."""
    history = series.iloc[:origin]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = MODELS[model_name](history, horizon)
    return values, int(len(caught) > 0)


def run_origins(series, horizon, origins):
    rows = []
    for name in MODELS:
        for origin in origins:
            values, warned = forecast_from(series, origin, horizon, name)
            for step, value in enumerate(values, start=1):
                rows.append({"model": name, "horizon": horizon,
                             "train_end": series.index[origin - 1],
                             "target_month": series.index[origin + step - 1], "step": step,
                             "actual": series.iloc[origin + step - 1], "forecast": value,
                             "fit_warning": warned})
    return pd.DataFrame(rows)


def backtest(series, horizon):
    """Expanding-window backtest inside 2011-2013."""
    development = series[series.index.year <= 2013]
    origins = range(INITIAL_MONTHS, len(development) - horizon + 1)
    return run_origins(development, horizon, origins)


def evaluate_2014(series, horizon):
    """Non-overlapping forecasts that together cover the 12 months of 2014 once."""
    start = int((series.index.year <= 2013).sum())
    return run_origins(series, horizon, range(start, len(series) - horizon + 1, horizon))


def score(forecasts):
    """WAPE, MAE, RMSE and bias per model. Positive bias = forecasting too high."""
    rows = []
    for (horizon, name), part in forecasts.groupby(["horizon", "model"], sort=True):
        error = part["forecast"] - part["actual"]
        rows.append({"horizon": horizon, "model": name, "forecasts": len(part),
                     "wape_pct": 100 * error.abs().sum() / part["actual"].sum(),
                     "mae": error.abs().mean(), "rmse": np.sqrt((error ** 2).mean()),
                     "bias_pct": 100 * error.sum() / part["actual"].sum(),
                     "origins_with_fit_warning": int(part.groupby("train_end")["fit_warning"].max().sum())})
    return pd.DataFrame(rows)


def select_model(scores):
    """Apply the 10% rule to the scores of ONE horizon."""
    naive = scores[scores["model"].isin(NAIVE_MODELS)].sort_values("wape_pct").iloc[0]
    complex_ = scores[~scores["model"].isin(NAIVE_MODELS)].sort_values("wape_pct").iloc[0]
    improvement = 1 - complex_["wape_pct"] / naive["wape_pct"]
    chosen = complex_ if improvement >= REQUIRED_IMPROVEMENT else naive
    return {"best_naive": naive["model"], "best_naive_wape_pct": naive["wape_pct"],
            "best_complex": complex_["model"], "best_complex_wape_pct": complex_["wape_pct"],
            "relative_improvement_pct": 100 * improvement,
            "required_improvement_pct": 100 * REQUIRED_IMPROVEMENT, "selected": chosen["model"]}


def forward_forecast(series, selection, backtests):
    """Forecast beyond the data, with a rough range taken from past backtest errors."""
    rows = []
    for _, choice in selection.iterrows():
        horizon, name = int(choice["horizon"]), choice["selected"]
        values, _ = forecast_from(series, len(series), horizon, name)
        past = backtests[(backtests["horizon"] == horizon) & (backtests["model"] == name)]
        low, high = (past["actual"] / past["forecast"]).quantile([0.10, 0.90])
        months = pd.date_range(series.index[-1], periods=horizon + 1, freq="MS")[1:]
        for month, value in zip(months, values):
            rows.append({"horizon": horizon, "model": name, "month": month, "forecast": value,
                         "rough_low": value * low, "rough_high": value * high})
    return pd.DataFrame(rows)


def make_figures(series, backtest_scores, later, selection, forward):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, horizon in zip(axes, HORIZONS):
        part = backtest_scores[backtest_scores["horizon"] == horizon].sort_values("wape_pct")
        ax.barh(part["model"], part["wape_pct"], color="steelblue")
        ax.invert_yaxis()
        ax.set_title(f"Backtest WAPE %, {horizon}-month horizon (2011-2013)")
    save_figure(fig, "10_backtest_wape")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for ax, horizon in zip(axes, HORIZONS):
        chosen = selection.loc[selection["horizon"] == horizon, "selected"].iloc[0]
        part = later[later["horizon"] == horizon]
        actual = series[series.index.year == 2014]
        ax.plot(actual.index, actual / 1000, color="black", label="actual", linewidth=2)
        for name, lines in part.groupby("model"):
            ax.plot(lines["target_month"], lines["forecast"] / 1000, label=name,
                    linewidth=2.2 if name == chosen else 0.9, alpha=1 if name == chosen else 0.6)
        ax.set_title(f"2014 historical check, {horizon}-month forecasts (selected: {chosen})")
        ax.set_ylabel("sales, thousands")
    axes[0].legend(fontsize=8)
    save_figure(fig, "11_forecast_2014")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(series.index, series / 1000, color="black", label="actual")
    part = forward[forward["horizon"] == 6]
    ax.plot(part["month"], part["forecast"] / 1000, marker="o", label=f"forecast: {part['model'].iloc[0]}")
    ax.fill_between(part["month"], part["rough_low"] / 1000, part["rough_high"] / 1000, alpha=0.25,
                    label="rough range from past errors")
    ax.set(title="Illustrative forecast for the first half of 2015", ylabel="sales, thousands")
    ax.legend()
    save_figure(fig, "12_forecast_forward")


def run(df=None):
    df = load_data() if df is None else df
    series = monthly_sales(df)
    backtests = pd.concat([backtest(series, h) for h in HORIZONS], ignore_index=True)
    backtest_scores = score(backtests)
    selection = pd.DataFrame(
        [{"horizon": h, **select_model(backtest_scores[backtest_scores["horizon"] == h])}
         for h in HORIZONS])
    later = pd.concat([evaluate_2014(series, h) for h in HORIZONS], ignore_index=True)
    forward = forward_forecast(series, selection, backtests)
    tables = {"monthly_sales": series.rename("sales").rename_axis("month").reset_index(),
              "forecast_backtest_predictions": backtests,
              "forecast_backtest_scores": backtest_scores,
              "forecast_selection": selection,
              "forecast_2014_predictions": later,
              "forecast_2014_scores": score(later),
              "forecast_forward_2015": forward}
    for name, table in tables.items():
        save_table(table, name)
    make_figures(series, backtest_scores, later, selection, forward)
    return tables

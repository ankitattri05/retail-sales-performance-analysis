"""Numbers quoted in REPORT.md must match the generated CSV files."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORT = (ROOT / "REPORT.md").read_text(encoding="utf-8")


def table(name):
    return pd.read_csv(ROOT / "results" / "tables" / f"{name}.csv")


def money(value):
    return f"{'+' if value > 0 else '-'}${abs(value):,.0f}"


def test_discount_band_table():
    for _, row in table("discount_band_summary").iterrows():
        loss = row["loss_rate_pct"]
        loss_text = f"{loss:.2f}%" if loss < 1 else f"{loss:.1f}%"
        assert f"| {row['margin_pct']:.1f}% | {loss_text} |" in REPORT


def test_scenario_table():
    totals = table("scenario_totals").set_index(["discount_cap", "retention"])
    for cap in [0.1, 0.2, 0.3]:
        low = totals.loc[(cap, 0.25)]
        expected = (f"| {cap:.0%} | {money(totals.loc[(cap, 1.0), 'profit_difference'])} | "
                    f"{money(low['profit_difference'])} | {money(low['sales_difference'])} |")
        assert expected in REPORT


def test_loss_risk_table():
    results = table("loss_risk_test_2014").set_index(["approach", "country_feature"])
    for key in [("Rule: discount above 20%", "not used"), ("Rule: sub-category break-even", "not used"),
                ("Logistic Regression", "included"), ("Random Forest", "excluded")]:
        r = results.loc[key]
        expected = (f"| {r['precision']:.3f} | {r['recall']:.3f} | {r['f1']:.3f} | {r['pr_auc']:.3f} | "
                    f"{r['lines_flagged']:,.0f} | {100 * r['loss_value_captured_share']:.1f}% |")
        assert expected in REPORT, key


def test_forecast_table():
    back = table("forecast_backtest_scores").set_index(["horizon", "model"])["wape_pct"]
    later = table("forecast_2014_scores").set_index(["horizon", "model"])["wape_pct"]
    for model in sorted({m for _, m in back.index}):
        expected = " | ".join(f"{v:.1f}%" for v in
                              [back[3, model], back[6, model], later[3, model], later[6, model]])
        assert f"| {expected} |" in REPORT, model


def test_numbers_quoted_in_text():
    overall = table("overall_high_vs_low_discount").iloc[0]
    rho = table("spearman_discount_margin").iloc[0]["rho"]
    country = table("discount_confounding").set_index("grouping").loc["country"]
    breakeven = table("breakeven_by_subcategory").set_index("sub_category")["breakeven_discount"]
    groups = table("scenario_by_country_group").set_index(["country_group", "discount_cap", "retention"])
    never = groups.loc[("Never at 30% or below", 0.2, 1.0)]
    gap = table("loss_risk_f1_gap_2014").iloc[0]
    by_group = table("loss_risk_2014_by_country_group").set_index(
        ["approach", "country_feature", "country_group"])
    forward = table("forecast_forward_2015")
    six = forward[forward["horizon"] == 6]["forecast"]
    expected = [
        f"**{-overall['margin_diff_pp']:.1f} points**",
        f"95% interval {-overall['margin_diff_high']:.1f} to {-overall['margin_diff_low']:.1f}",
        f"**{overall['loss_rate_diff_pp']:.1f} points**",
        f"**{rho:.2f}**",
        f"**{country['discount_variance_explained_pct']:.1f}%**",
        f"**{100 * breakeven['Tables']:.1f}% (Tables)**",
        f"**{100 * breakeven['Paper']:.1f}% (Paper)**",
        f"**{money(never['actual_profit'])}**",
        f"**${never['scenario_profit']:,.0f}**",
        f"**{gap['f1_gap']:.3f}** (95% interval {gap['ci_low']:.3f} to {gap['ci_high']:+.3f})",
        f"{100 * by_group.loc[('Rule: discount above 20%', 'not used', 'all other countries'), 'recall']:.1f}% of loss lines",
        f"**${six.iloc[:3].sum():,.0f}**",
        f"**${six.sum():,.0f}**",
    ]
    text = " ".join(REPORT.split())  # ignore line breaks
    for piece in expected:
        assert piece in text, piece

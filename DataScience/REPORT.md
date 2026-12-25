# Discount Risk and Sales Planning: Findings

> Practice dataset (retail sample data, 2011-2014). These are not real business results.
> Figures describe association and arithmetic scenarios, not proven cause and effect.

## Summary

1. Lines discounted **above 30%** number 10,361 and lost **$793,526**. 92.5% of them lost money.
2. The pattern holds in all 17 sub-categories and all 18 countries with enough variation.
3. A simple **discount above 20%** flag is as good as machine learning for spotting loss lines.
4. For planning, **last year's month scaled by recent growth** was not materially beaten in the backtest.
5. Discount policy is strongly tied to country. Find out why before changing any policy.

## 1. Discounting and profit

| Discount band | Profit margin | Loss-making lines |
|---|---:|---:|
| 0% | 25.2% | 0.04% |
| above 0 to 10% | 16.6% | 21.0% |
| above 10 to 20% | 9.7% | 23.6% |
| above 20 to 30% | -5.6% | 62.2% |
| above 30% | -51.3% | 92.5% |

Lines above 30% had a margin **71.7 points** lower than the rest (95% interval 69.2 to 74.1)
and a loss rate **85.2 points** higher. The rank correlation between discount and line margin
is **-0.67**.

**Caution:** country explains **61.6%** of the variation in discount, and 103 of 147 countries
use only one discount level. The gap also appears inside countries that do vary, but other
differences between deals are not controlled.

Sources: `discount_band_summary`, `overall_high_vs_low_discount`, `spearman_discount_margin`,
`within_subcategory_comparison`, `within_country_comparison`, `discount_confounding`.

## 2. What a discount ceiling would have meant

Typical break-even discount ranges from **22.0% (Tables)** to **41.8% (Paper)**.

Re-pricing past lines, holding cost and quantity fixed:

| Cap | Profit change, all re-priced lines still bought | Profit change, only 25% still bought | Sales change at 25% |
|---|---:|---:|---:|
| 10% | +$1,591,924 | +$879,052 | -$2,367,672 |
| 20% | +$1,032,262 | +$868,631 | -$1,177,456 |
| 30% | +$673,518 | +$763,524 | -$992,397 |

At a 20% cap, the re-priced lines currently lose $814,087. Losing those customers would also
remove that loss, so much of the gain remains even if few of them stay. That is why profit can
rise while sales fall. At 30% the
re-priced lines still lose money, so losing more of them raises the total.

In the **20 countries that never discount at 30% or below**, actual profit is **-$336,142**.
At a 20% cap with every line retained it would be **$48,612**.

**These are not forecasts or savings.** Real customers may buy less, or stop buying other items.

Sources: `breakeven_by_subcategory`, `scenario_totals`, `scenario_by_country_group`.

## 3. Flagging risky quotes (2014)

| Approach | Precision | Recall | F1 | PR-AUC | Lines flagged | Loss value captured |
|---|---:|---:|---:|---:|---:|---:|
| Rule: discount above 20% | 0.899 | 0.817 | 0.856 | 0.912 | 3,918 | 92.2% |
| Rule: sub-category break-even | 0.910 | 0.797 | 0.850 | 0.931 | 3,775 | 91.4% |
| Logistic Regression (with country) | 0.908 | 0.803 | 0.852 | 0.939 | 3,814 | 91.3% |
| Random Forest (without country) | 0.870 | 0.837 | 0.853 | 0.944 | 4,150 | 93.1% |

The 20% rule was selected using 2013. On 2014, the best model minus the rule in F1 is
**-0.003** (95% interval -0.007 to +0.001). Machine learning orders lines by risk somewhat
better, which could matter if a team can review only a fixed number of quotes. It does not
make better yes/no calls here.

In countries that always discount above 30%, every approach flags all or almost all lines.
Elsewhere the rule finds 71.0% of loss lines, so it misses a meaningful share of losses
at 20% discount or less.

Sources: `loss_risk_test_2014`, `loss_risk_selection`, `loss_risk_f1_gap_2014`,
`loss_risk_2014_by_country_group`.

## 4. Sales forecast

Error is WAPE: total miss as a share of total sales (lower is better).

| Model | Backtest 3-month | Backtest 6-month | 2014, 3-month | 2014, 6-month |
|---|---:|---:|---:|---:|
| Seasonal naive with growth (selected) | 11.4% | 12.5% | 11.9% | 12.4% |
| SARIMA with drift | 11.4% | 12.3% | 10.2% | 10.3% |
| SARIMA airline | 14.2% | 13.4% | 7.2% | 7.6% |
| Holt-Winters | 15.3% | 13.6% | 10.2% | 11.6% |
| Seasonal naive | 21.3% | 22.7% | 20.8% | 20.8% |

The airline SARIMA looks best on 2014 but was weaker in the backtest and raised fitting
warnings, so it was not selected. It is worth re-testing when new data arrives.

The selected model **under-forecast** 2014 by about 3%. Illustrative first-quarter 2015
forecast: **$870,175**; first half: **$2,048,162**.

Sources: `forecast_backtest_scores`, `forecast_2014_scores`, `forecast_selection`,
`forecast_forward_2015`.

## Suggested actions

1. Require approval for quotes above 20% discount, as a screening step.
2. Ask why 20 countries only discount above 30%: local cost, pricing policy or data issue?
3. Run a controlled pricing test before promising any profit gain.
4. Plan sales with the seasonal-growth method and review its error every quarter.

## Data caveat for the existing dashboard

The BRD shows 25.32% margin at zero discount; this CSV gives 25.21%, with 461 more lines at
exactly 0%. A likely reason is that very small discounts were rounded away in the exported
CSV. This has not been confirmed against the Power BI model.

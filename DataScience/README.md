# Retail Data Science Extension

An add-on to the Retail Sales Analytics project. It reads `../Dataset/Retail_Sales_Dataset.csv`
directly and changes nothing outside this folder. The completed verification record is in
[VALIDATION.md](VALIDATION.md).

> **Practice dataset.** Every finding here describes retail sample data (2011-2014),
> not a real company, and nothing here proves cause and effect.

Business findings are in [REPORT.md](REPORT.md).

## Run it (from the repository root)

Developed against Python 3.12; see [VALIDATION.md](VALIDATION.md) for the environment used
for the completed verification in this package.

```bash
pip install -r DataScience/requirements.txt
python DataScience/run_all.py          # validates data, then rebuilds all tables and charts
python -m pytest DataScience/tests     # runs the tests
# optional: re-execute the notebooks
jupyter nbconvert --to notebook --execute --inplace DataScience/notebooks/*.ipynb
```

`run_all.py` stops if a published figure fails to reconcile without a written explanation.

## What is where

| Workstream | Code | Notebook | Main outputs (`results/tables/`) |
|---|---|---|---|
| A. Validation | `src/data.py` | 01 | `data_quality_report`, `reconciliation` |
| B. Statistics | `src/stats.py` | 01 | `overall_high_vs_low_discount`, `within_*_comparison` |
| C. Scenarios | `src/scenarios.py` | 02 | `scenario_*`, `breakeven_by_subcategory` |
| D. Loss risk | `src/features.py`, `src/models.py` | 03 | `loss_risk_*` |
| E. Forecast | `src/forecast.py` | 04 | `forecast_*` |

`src/utils.py` only saves tables and charts.

## Methods and why they were chosen

| Method | Plain meaning | Why here |
|---|---|---|
| Spearman correlation | Do the two values rise and fall together by rank? | Profit has extreme values |
| Mann-Whitney U, Cliff's delta | Are margins in one group usually lower, and by how much? | No bell-curve assumption |
| Chi-square, Cramer's V | Does the loss rate differ across bands? | Both variables are categories |
| Order bootstrap | Re-draw whole orders to see how much a result wobbles | Lines in one order are related |
| Holm correction | Stricter bar when running many tests | 17 sub-categories, 18 countries |
| Logistic Regression | Weighted checklist that outputs a probability | Readable first model |
| Random Forest | Many decision trees voting | Catches combinations, such as discount by product |
| Seasonal naive | "Same month last year" | The bar every forecast must clear |
| Holt-Winters, SARIMA | Model trend and season | Standard challengers for monthly data |

## Why each model was kept or rejected

| Candidate | Decision | Reason |
|---|---|---|
| Rule: discount above 20% | **Kept** | Matched the best model on F1 and is trivial to explain |
| Rule: sub-category break-even | Not selected | Slightly lower F1 than the 20% rule; its table is still useful for discussion |
| Logistic Regression | Rejected | No material gain in F1 over the rule |
| Random Forest | Rejected | Better ranking (PR-AUC), but F1 gain on 2013 was below the 0.02 bar |
| Seasonal naive with growth | **Kept** | No complex model improved WAPE by 10% in the backtest |
| Holt-Winters, two SARIMA | Rejected | Did not clear the 10% rule |

Settings tried: Logistic `C` in 0.1, 1, 10. Random Forest `min_samples_leaf` in 5, 20, 50,
with 200 trees. Each was picked by PR-AUC on 2013. Forecast model orders were fixed in advance.

## Leakage safeguards (each one is tested)

- Features are an explicit allow-list; profit, margin, cost and shipping fields are blocked.
- Splits are by date and no `order_id` crosses a boundary.
- Changing every 2014 outcome leaves all predictions and thresholds unchanged.
- The break-even rule is learned from earlier years only.
- Changing future months leaves a forecast unchanged.

## Data notes

- `sales` contains thousands separators in 2,630 rows; a naive import gets these wrong.
  If you loaded the CSV into MySQL, check that `SUM(sales)` is 12,642,905.
- "High discount" means **above** 30% (10,361 lines). "30% or more" would be 10,701.
- `order_id` is shared by different customers in 659 cases, so it is not a true order key.
- One line has sales rounded to 0. It stays in totals but has no margin.
- The BRD's 0% band has 461 fewer lines than the CSV (see `published_discount_band_comparison`).

## Limitations

- List value is reconstructed from rounded sales; small lines are noisy.
- Scenarios hold cost and quantity fixed and do not model customer response or basket effects.
- Discount is tied to country, so country policy and discount effect cannot be fully separated.
- The 20% threshold came from the existing analysis, which had already seen 2014.
  Its 2014 score is therefore somewhat favourable to it.
- 2014 had also been seen in the dashboard; it is a historical check, not an untouched holdout.
- The bootstrap treats `order_id` as the unit; customer or country clustering would widen intervals.
- Forecasts rest on 48 months. Ranges are rough.
- Results are reproducible with the pinned versions; other versions may differ slightly.

## Explaining it in an interview

**Why did a simple rule beat machine learning?** It did not beat it; they tied on F1.
Loss is driven mainly by discount, so the model had little left to add. A tie goes to the simpler option.

**Why is F1 high?** Full-price lines almost never lose money, so much of the task is easy.

**What is leakage?** Using information you would not have when deciding, such as final profit.

**Why not use the SARIMA that scored best on 2014?** Picking it after seeing 2014 would be
choosing with the answers in hand. It was worse in the backtest.

**Would a 20% cap add $1.03M?** Unknown. That is arithmetic assuming the same purchases.
A controlled pricing test would be needed.

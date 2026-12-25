# Validation record

**Verification date:** 25 December 2026  
**Scope:** the uploaded retail dataset, the complete Data Science extension, generated report,
all four notebooks, and the automated test suite.

## Execution results

- `python DataScience/run_all.py`: completed successfully.
  - Data reconciliation: 13 PASS, 1 EXPLAINED, 0 FAIL.
  - Statistics: completed.
  - Discount scenarios: completed; scenario reproduction checks passed.
  - Loss-risk modelling: completed using the production configuration (200-tree Random Forest).
  - Sales forecasting: completed.
- `pytest -q`: **42 passed**.
- All four notebooks were re-executed with `nbconvert`; all code cells completed and no notebook
  execution errors were recorded.
- `tests/test_report.py` and the scenario/data checks validate the report's published figures
  against generated tables.

The leakage-invariance test uses a reduced model grid and a 20-tree Random Forest to keep the
suite fast. This is test-only; it does not change the production modelling configuration used by
`run_all.py`.

## Verification environment

- Python 3.13.5
- pandas 2.2.3
- NumPy 2.3.5
- scikit-learn 1.8.0
- SciPy 1.17.0
- statsmodels 0.14.6
- matplotlib 3.10.8
- nbformat 5.10.4

`requirements.txt` retains the project's pinned target environment. The package versions above
are the versions actually used for this verification; the pinned target environment was not
installed separately during this run.

## Reconciled dataset facts

- 51,290 transaction lines
- 25,035 distinct order IDs
- 795 customers
- Sales: $12,642,905
- Profit: approximately $1,469,034.82
- Lines with discount **above** 30%: 10,361
- Profit on lines discounted above 30%: approximately -$793,526.50

All dataset reconciliation checks passed, except the known published-dashboard difference below,
which is explicitly marked EXPLAINED rather than silently overwritten.

## Model and forecast review

- On the 2013 validation period, the best Random Forest F1 was 0.8529 versus 0.8516 for the
  `discount > 20%` rule. The F1 gain (0.0013) did not meet the pre-set 0.02 improvement bar, so
  the simpler rule was retained. Random Forest had a higher PR-AUC, which may matter for ranking
  a limited number of quotes, but it did not clear the combined selection rule.
- On the 2014 historical evaluation, the rule's F1 was 0.8560 and Random Forest's was 0.8531.
  The paired F1-gap interval included zero. This is not evidence that the rule is universally
  superior; it supports preferring the simpler rule for this dataset and evaluation design.
- The 2013 model-selection period is separate from 2014 evaluation in the implemented workflow.
  However, the 20% rule threshold was already explored in the earlier project analysis, which had
  seen 2014. The report therefore retains this limitation and does not describe 2014 as an
  untouched holdout.
- In the rolling-origin backtest, seasonal-naive-with-growth achieved 11.37% WAPE at the
  three-month horizon and 12.49% at six months. The best complex candidate did not meet the
  pre-set 10% relative improvement requirement. SARIMA airline scored better on the 2014
  historical check, but it was weaker in the earlier backtest and produced fitting warnings;
  it was not selected retrospectively using 2014.

## Remaining external reconciliation

The source report records a difference between the existing BRD/dashboard and the uploaded CSV:
zero-discount margin is 25.32% in the BRD versus 25.21% in the CSV, with 461 fewer lines at
exactly zero discount in the BRD. Rounding of very small discounts is a plausible explanation,
but it is **not confirmed**. The Power BI model file was not part of the supplied materials, so
this specific dashboard reconciliation remains open. Do not present the proposed explanation as
verified.

## Interpretation guardrails

- This is a practice dataset, not real company performance.
- Discount and loss are associated; country policy is strongly related to discount levels.
  The analysis does not establish that discounting caused the losses.
- Discount-cap profit changes are arithmetic scenarios under fixed-cost/quantity and customer
  retention assumptions, not measured savings or forecasts.

## Independent package recheck

A separate recheck of this delivered extension was performed after the package was uploaded:

- `python -m pytest -q DataScience/tests`: **42 passed**.
- Data reconciliation: 13 PASS, 1 documented EXPLAINED difference, 0 FAIL.
- Statistics and scenario workstreams completed independently against the included dataset.
- Loss-risk modelling completed independently with the production configuration.
- Forecasting completed independently; all forecast output tables were regenerated.
- The combined `run_all.py` orchestration did not complete in the current recheck environment after the scenario stage. The individual workstreams above were therefore checked separately rather than claiming a fresh successful end-to-end orchestration run.

No files outside `DataScience/` were changed in the delivery staging copy. The existing SQL and Power BI project are not modified by this extension.

"""Workstream D: flag quoted lines that are likely to lose money.

Order of work (2014 is never used to choose anything):
  1. fit on 2011-2012   2. pick settings and threshold on 2013
  3. refit on 2011-2013 4. score 2014 with the settings from step 2
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import above, load_data
from .features import CATEGORICAL, NUMERIC, build_features, chronological_split
from .scenarios import breakeven_discount, high_discount_only_countries
from .stats import resample_order_counts
from .utils import SEED, save_figure, save_table

RULE_DISCOUNT = 0.20
MIN_GAIN = 0.02  # fixed in advance: ML must beat the best rule by this on 2013 (F1 AND PR-AUC)
GRIDS = {"Logistic Regression": [{"C": 0.1}, {"C": 1.0}, {"C": 10.0}],
         "Random Forest": [{"min_samples_leaf": 5}, {"min_samples_leaf": 20},
                           {"min_samples_leaf": 50}]}


def make_pipeline(kind, include_country, settings):
    categorical = CATEGORICAL + (["country"] if include_country else [])
    if kind == "Logistic Regression":
        prepare = ColumnTransformer([
            ("numbers", StandardScaler(), NUMERIC),
            ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)])
        model = LogisticRegression(max_iter=5000, **settings)
    else:
        prepare = ColumnTransformer([
            ("numbers", "passthrough", NUMERIC),
            ("categories", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
             categorical)])
        model = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=1, **settings)
    return Pipeline([("prepare", prepare), ("model", model)])


def rule_output(kind, history, lines):
    """Return (score, flag) for a business rule. A higher score means more risk."""
    if kind == "Rule: discount above 20%":
        return lines["discount"].to_numpy(), above(lines["discount"], RULE_DISCOUNT).to_numpy()
    limit = lines["sub_category"].map(breakeven_discount(history))  # learned from the past only
    gap = (lines["discount"] - limit).to_numpy()
    return gap, gap > 1e-9


def best_threshold(y, probability):
    """Probability cut-off with the highest F1."""
    precision, recall, thresholds = precision_recall_curve(y, probability)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


def evaluate(lines, score, flag):
    """All the report metrics for one approach on one set of lines."""
    y = lines["is_loss"].to_numpy().astype(bool)
    flag = np.asarray(flag, dtype=bool)
    tp, fp = int((flag & y).sum()), int((flag & ~y).sum())
    fn, tn = int((~flag & y).sum()), int((~flag & ~y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    loss = -lines["profit"].to_numpy() * y  # positive amount for loss lines
    return {"true_negative": tn, "false_positive": fp, "false_negative": fn, "true_positive": tp,
            "precision": precision, "recall": recall,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "roc_auc": roc_auc_score(y, score), "pr_auc": average_precision_score(y, score),
            "loss_value_captured_share": loss[flag].sum() / loss.sum(),
            "lines_flagged": tp + fp, "flagged_share": (tp + fp) / len(y),
            "actual_loss_rate": y.mean()}


def fit_approaches(df):
    """Run all approaches. Returns validation rows, test rows and test predictions."""
    parts = chronological_split(df)
    train, validation = parts["train"], parts["validation"]
    development, test = parts["development"], parts["test"]
    validation_rows, test_rows, predictions = [], [], {}

    for name in ["Rule: discount above 20%", "Rule: sub-category break-even"]:
        score, flag = rule_output(name, train, validation)
        validation_rows.append({"approach": name, "country_feature": "not used", "settings": "fixed",
                                "threshold": np.nan, **evaluate(validation, score, flag)})
        score, flag = rule_output(name, development, test)
        test_rows.append({"approach": name, "country_feature": "not used",
                          **evaluate(test, score, flag)})
        predictions[(name, "not used")] = (score, flag)

    for kind, grid in GRIDS.items():
        for include_country in [True, False]:
            label = "included" if include_country else "excluded"
            trials = []
            for settings in grid:
                model = make_pipeline(kind, include_country, settings)
                model.fit(build_features(train, include_country), train["is_loss"])
                p = model.predict_proba(build_features(validation, include_country))[:, 1]
                trials.append((average_precision_score(validation["is_loss"], p), settings, p))
            _, settings, p = max(trials, key=lambda t: t[0])
            threshold = best_threshold(validation["is_loss"], p)
            validation_rows.append({"approach": kind, "country_feature": label,
                                    "settings": str(settings), "threshold": threshold,
                                    **evaluate(validation, p, p >= threshold)})
            model = make_pipeline(kind, include_country, settings)
            model.fit(build_features(development, include_country), development["is_loss"])
            p_test = model.predict_proba(build_features(test, include_country))[:, 1]
            test_rows.append({"approach": kind, "country_feature": label,
                              **evaluate(test, p_test, p_test >= threshold)})
            predictions[(kind, label)] = (p_test, p_test >= threshold)
    return pd.DataFrame(validation_rows), pd.DataFrame(test_rows), predictions


def choose_approach(validation):
    """Decide using 2013 only. Simple wins unless ML is clearly better."""
    is_rule = validation["approach"].str.startswith("Rule")
    rule = validation[is_rule].sort_values("f1", ascending=False).iloc[0]
    model = validation[~is_rule].sort_values("f1", ascending=False).iloc[0]
    f1_gain, pr_gain = model["f1"] - rule["f1"], model["pr_auc"] - rule["pr_auc"]
    use_model = f1_gain >= MIN_GAIN and pr_gain >= MIN_GAIN
    chosen = model if use_model else rule
    return pd.DataFrame([{"best_rule": rule["approach"], "best_model": model["approach"],
                          "best_model_country_feature": model["country_feature"],
                          "f1_gain_on_2013": f1_gain, "pr_auc_gain_on_2013": pr_gain,
                          "required_gain": MIN_GAIN, "selected": chosen["approach"],
                          "selected_country_feature": chosen["country_feature"]}])


def f1_gap_interval(test, flag_a, flag_b, n_boot=2000):
    """95% interval for F1(a) - F1(b) on 2014, resampling whole orders."""
    y = test["is_loss"].to_numpy().astype(bool)
    counts = pd.DataFrame({"order_id": test["order_id"].to_numpy()})
    for name, flag in [("a", flag_a), ("b", flag_b)]:
        counts[f"tp_{name}"] = (flag & y).astype(int)
        counts[f"err_{name}"] = (flag != y).astype(int)
    values = counts.groupby("order_id").sum().to_numpy(dtype=float)  # tp_a err_a tp_b err_b
    rng = np.random.default_rng(SEED)

    def gap(t):
        return 2 * t[0] / (2 * t[0] + t[1]) - 2 * t[2] / (2 * t[2] + t[3])

    draws = [gap(resample_order_counts(len(values), rng) @ values) for _ in range(n_boot)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"f1_gap": gap(values.sum(axis=0)), "ci_low": low, "ci_high": high}


def make_figures(test, results, predictions):
    main = [("Rule: discount above 20%", "not used"), ("Rule: sub-category break-even", "not used"),
            ("Logistic Regression", "included"), ("Random Forest", "included")]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for key in main:
        precision, recall, _ = precision_recall_curve(test["is_loss"], predictions[key][0])
        line, = ax.plot(recall, precision, label=key[0])
        row = results[(results["approach"] == key[0]) & (results["country_feature"] == key[1])].iloc[0]
        ax.plot(row["recall"], row["precision"], "o", color=line.get_color(), markersize=8)
    ax.set(xlabel="recall", ylabel="precision", title="2014 precision-recall (dot = operating point)")
    ax.legend()
    save_figure(fig, "08_precision_recall_2014")

    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, key in zip(axes, main):
        r = results[(results["approach"] == key[0]) & (results["country_feature"] == key[1])].iloc[0]
        matrix = np.array([[r["true_negative"], r["false_positive"]],
                           [r["false_negative"], r["true_positive"]]]).astype(int)
        ax.imshow(matrix, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center",
                        color="white" if matrix[i, j] > matrix.max() / 2 else "black")
        ax.set_xticks([0, 1], ["not flagged", "flagged"])
        ax.set_yticks([0, 1], ["profit", "loss"])
        ax.set_title(key[0].replace("Rule: ", ""), fontsize=10)
    save_figure(fig, "09_confusion_matrices_2014")


def run(df=None):
    df = load_data() if df is None else df
    validation, results, predictions = fit_approaches(df)
    decision = choose_approach(validation)
    test = chronological_split(df)["test"]

    rule = decision.loc[0, "best_rule"]
    model = (decision.loc[0, "best_model"], decision.loc[0, "best_model_country_feature"])
    gap = pd.DataFrame([{"comparison": f"{model[0]} ({model[1]} country) minus {rule}",
                         **f1_gap_interval(test, predictions[model][1],
                                           predictions[(rule, "not used")][1])}])

    # Where does each approach work? Split 2014 by the countries that only discount heavily
    # (defined from 2011-2013 so the definition does not look at 2014).
    heavy = set(high_discount_only_countries(chronological_split(df)["development"]))
    is_heavy = test["country"].isin(heavy).to_numpy()
    rows = []
    for (name, label), (score, flag) in predictions.items():
        for group, mask in [("always above 30% countries", is_heavy), ("all other countries", ~is_heavy)]:
            rows.append({"approach": name, "country_feature": label, "country_group": group,
                         **evaluate(test[mask], score[mask], flag[mask])})

    tables = {"loss_risk_validation_2013": validation, "loss_risk_test_2014": results,
              "loss_risk_selection": decision, "loss_risk_f1_gap_2014": gap,
              "loss_risk_2014_by_country_group": pd.DataFrame(rows)}
    for name, table in tables.items():
        save_table(table, name)
    make_figures(test, results, predictions)
    return tables

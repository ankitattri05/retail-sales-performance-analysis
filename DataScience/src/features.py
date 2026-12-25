"""Workstream D inputs: only information known when a price is quoted.

Leakage = letting the model see something it would not have at prediction time.
Excluded on purpose: profit, margin, implied cost (they reveal the answer),
shipping cost and shipping days (only known after the order ships).
Sales is left out because list value + discount already describe the quoted price.
"""
import numpy as np
import pandas as pd

NUMERIC = ["discount", "quantity", "log_list_value"]
CATEGORICAL = ["category", "sub_category", "segment", "market", "region",
               "ship_mode", "order_priority", "order_month"]
FORBIDDEN = ["profit", "margin", "implied_cost", "is_loss", "shipping_cost",
             "Time for shipping", "ship_date"]


def feature_columns(include_country=True):
    return NUMERIC + CATEGORICAL + (["country"] if include_country else [])


def build_features(df, include_country=True):
    """Return the model input table. Only the listed columns can get through."""
    data = df.assign(log_list_value=np.log1p(df["list_value"]),
                     order_month=df["order_date"].dt.month.astype(str))
    return data[feature_columns(include_country)]


def chronological_split(df):
    """Train 2011-2012, validate 2013, refit 2011-2013, evaluate 2014."""
    year = df["order_date"].dt.year
    parts = {"train": df[year <= 2012], "validation": df[year == 2013],
             "development": df[year <= 2013], "test": df[year == 2014]}
    for earlier, later in [("train", "validation"), ("development", "test")]:
        shared = set(parts[earlier]["order_id"]) & set(parts[later]["order_id"])
        if shared:
            raise ValueError(f"{len(shared)} orders cross the {earlier}/{later} boundary")
    return parts

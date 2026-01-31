"""Event study and aggregate analysis functions."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def compute_event_study(merged: pd.DataFrame, window_months: int = None) -> pd.DataFrame:
    """
    Align all stores to month=0 (opening) and compute
    normalized price (100 at opening) statistics per relative month.
    """
    if window_months is None:
        window_months = config.ANALYSIS_WINDOW_YEARS * 12

    df = merged.dropna(subset=["months_from_opening"]).copy()
    df = df[
        (df["months_from_opening"] >= -window_months)
        & (df["months_from_opening"] <= window_months)
    ]

    # Normalize each store: price at month=0 = 100
    base_prices = (
        df.loc[df["months_from_opening"] == 0]
        .groupby("store_id")["home_value"]
        .first()
        .rename("base_price")
    )
    # For stores without exact month 0, use nearest
    stores_missing = set(df["store_id"].unique()) - set(base_prices.index)
    if stores_missing:
        for sid in stores_missing:
            sub = df[df["store_id"] == sid]
            nearest = sub.loc[sub["months_from_opening"].abs().idxmin()]
            base_prices[sid] = nearest["home_value"]

    df = df.merge(base_prices, on="store_id", how="inner")
    df["normalized_price"] = df["home_value"] / df["base_price"] * 100

    # Aggregate by relative month
    event = (
        df.groupby("months_from_opening")["normalized_price"]
        .agg(["mean", "median", "std", "count"])
        .reset_index()
    )
    event.columns = ["months_from_opening", "mean", "median", "std", "n_stores"]

    # Percentile bands
    pct = (
        df.groupby("months_from_opening")["normalized_price"]
        .quantile([0.25, 0.75])
        .unstack()
        .reset_index()
    )
    pct.columns = ["months_from_opening", "p25", "p75"]
    event = event.merge(pct, on="months_from_opening", how="left")

    print(f"  Event study: {len(event)} months, "
          f"{int(event['n_stores'].max())} max stores per month")
    return event


def assign_region(state: str) -> str:
    """Assign US Census region from state abbreviation."""
    northeast = {"CT", "ME", "MA", "NH", "RI", "VT", "NJ", "NY", "PA"}
    midwest = {"IL", "IN", "IA", "KS", "MI", "MN", "MO", "NE", "ND", "OH", "SD", "WI"}
    south = {"AL", "AR", "DE", "FL", "GA", "KY", "LA", "MD", "MS", "NC", "OK",
             "SC", "TN", "TX", "VA", "WV", "DC"}
    # west = everything else
    s = str(state).strip().upper()
    if s in northeast:
        return "Northeast"
    elif s in midwest:
        return "Midwest"
    elif s in south:
        return "South"
    else:
        return "West"


def assign_decade(year):
    """Assign decade label from opening year."""
    if pd.isna(year):
        return "Unknown"
    y = int(year)
    decade = (y // 10) * 10
    return f"{decade}s"

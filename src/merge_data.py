"""Merge Costco stores with Zillow time series and compute metrics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def load_zillow_long() -> pd.DataFrame:
    """Load Zillow ZHVI CSV and melt to long format."""
    print("Loading Zillow CSV ...")
    df = pd.read_csv(config.ZILLOW_CSV, dtype={"RegionID": int})

    # Identify date columns (YYYY-MM-DD format)
    id_cols = [c for c in df.columns if not c[0].isdigit()]
    date_cols = [c for c in df.columns if c[0].isdigit()]

    keep_id = ["RegionID", "RegionName", "StateName"]
    long = df[keep_id + date_cols].melt(
        id_vars=keep_id, var_name="date_str", value_name="home_value"
    )
    long["date"] = pd.to_datetime(long["date_str"])
    long.drop(columns=["date_str"], inplace=True)
    long.dropna(subset=["home_value"], inplace=True)
    print(f"  Zillow long format: {len(long):,} rows, "
          f"{long['RegionID'].nunique()} cities, "
          f"{long['date'].min().date()} to {long['date'].max().date()}")
    return long


def merge_datasets(costco_df, match_df, zillow_long) -> pd.DataFrame:
    """Join Costco stores to Zillow time series via city matching."""
    print("Merging datasets ...")

    # Attach match info to Costco stores
    matched = match_df[match_df["zillow_region_id"].notna()].copy()
    costco_matched = costco_df.merge(
        matched[["costco_city_state", "zillow_region_id", "zillow_region_name"]],
        left_on="city_state",
        right_on="costco_city_state",
        how="inner",
    )
    costco_matched["zillow_region_id"] = costco_matched["zillow_region_id"].astype(int)
    print(f"  {len(costco_matched)} stores matched to Zillow cities")

    # Join to Zillow time series
    merged = costco_matched.merge(
        zillow_long[["RegionID", "date", "home_value"]],
        left_on="zillow_region_id",
        right_on="RegionID",
        how="inner",
    )
    merged.drop(columns=["RegionID"], inplace=True)

    # Compute months from opening
    merged["months_from_opening"] = (
        (merged["date"].dt.year - merged["opening_date"].dt.year) * 12
        + (merged["date"].dt.month - merged["opening_date"].dt.month)
    )
    # NaN for stores with no opening date
    merged.loc[merged["opening_date"].isna(), "months_from_opening"] = np.nan

    print(f"  Merged dataset: {len(merged):,} rows, {merged['store_id'].nunique()} stores")
    return merged


def compute_national_benchmark(zillow_long: pd.DataFrame) -> pd.DataFrame:
    """Compute national median home value per month."""
    national = zillow_long.groupby("date")["home_value"].median().reset_index()
    national.rename(columns={"home_value": "national_median"}, inplace=True)
    return national


def compute_store_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """Per-store summary stats: growth before & after opening."""
    stores_with_dates = merged.dropna(subset=["months_from_opening"]).copy()
    window = config.ANALYSIS_WINDOW_YEARS * 12

    summaries = []
    for store_id, grp in stores_with_dates.groupby("store_id"):
        grp = grp.sort_values("date")
        meta = grp.iloc[0]

        # Price at opening (month 0 or nearest)
        at_open = grp.loc[grp["months_from_opening"].abs().idxmin()]
        price_at_opening = at_open["home_value"]

        row = {
            "store_id": store_id,
            "property_name": meta.get("property_name", ""),
            "city": meta["city"],
            "state": meta["state"],
            "lat": meta["lat"],
            "lon": meta["lon"],
            "opening_date": meta["opening_date"],
            "price_at_opening": price_at_opening,
        }

        for years in [3, 5]:
            months = years * 12
            # Before: growth from -N years to opening
            before = grp[(grp["months_from_opening"] >= -months) & (grp["months_from_opening"] <= 0)]
            if len(before) >= 12:
                start_val = before.iloc[0]["home_value"]
                end_val = before.iloc[-1]["home_value"]
                row[f"growth_before_{years}yr"] = (end_val - start_val) / start_val if start_val else np.nan
            else:
                row[f"growth_before_{years}yr"] = np.nan

            # After: growth from opening to +N years
            after = grp[(grp["months_from_opening"] >= 0) & (grp["months_from_opening"] <= months)]
            if len(after) >= 12:
                start_val = after.iloc[0]["home_value"]
                end_val = after.iloc[-1]["home_value"]
                row[f"growth_after_{years}yr"] = (end_val - start_val) / start_val if start_val else np.nan
            else:
                row[f"growth_after_{years}yr"] = np.nan

        # Excess growth = after - before (5yr primary)
        b = row.get("growth_before_5yr")
        a = row.get("growth_after_5yr")
        if pd.notna(b) and pd.notna(a):
            row["excess_growth_5yr"] = a - b
        else:
            row["excess_growth_5yr"] = np.nan

        b3 = row.get("growth_before_3yr")
        a3 = row.get("growth_after_3yr")
        if pd.notna(b3) and pd.notna(a3):
            row["excess_growth_3yr"] = a3 - b3
        else:
            row["excess_growth_3yr"] = np.nan

        # Flag incomplete before window
        earliest = grp["months_from_opening"].min()
        row["incomplete_before"] = earliest > -window

        summaries.append(row)

    summary_df = pd.DataFrame(summaries)
    print(f"  Store summary: {len(summary_df)} stores with metrics")
    return summary_df


if __name__ == "__main__":
    zillow_long = load_zillow_long()
    print(zillow_long.head())

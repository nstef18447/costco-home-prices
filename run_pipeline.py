"""One-shot data pipeline: download, clean, match, merge, analyze."""

import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

import config
from src.download_zillow import download_zillow
from src.load_costco import load_costco
from src.match_cities import match_cities
from src.merge_data import load_zillow_long, merge_datasets, compute_store_summary, compute_national_benchmark
from src.analysis import compute_event_study, assign_region, assign_decade


def main():
    print("=" * 60)
    print("  Costco Home Price Impact Analyzer — Data Pipeline")
    print("=" * 60)

    # Step 1: Download Zillow data
    print("\n[1/5] Downloading Zillow ZHVI ...")
    download_zillow()

    # Step 2: Load Costco store data
    print("\n[2/5] Loading Costco store data ...")
    costco = load_costco()

    # Step 3: Load Zillow in long format
    print("\n[3/5] Loading and reshaping Zillow data ...")
    zillow_long = load_zillow_long()

    # Step 4: Match cities
    print("\n[4/5] Matching Costco cities to Zillow cities ...")
    match_df = match_cities(costco, zillow_long)

    # Step 5: Merge and compute metrics
    print("\n[5/5] Merging datasets and computing metrics ...")
    merged = merge_datasets(costco, match_df, zillow_long)

    # National benchmark
    national = compute_national_benchmark(zillow_long)
    merged = merged.merge(national, on="date", how="left")

    # Save merged long
    merged.to_parquet(config.MERGED_PARQUET, index=False)
    print(f"  Saved merged data: {config.MERGED_PARQUET}")

    # Store summary
    summary = compute_store_summary(merged)
    summary["region"] = summary["state"].apply(assign_region)
    summary["decade"] = summary["opening_date"].dt.year.apply(assign_decade)
    summary.to_parquet(config.STORE_SUMMARY_PARQUET, index=False)
    print(f"  Saved store summary: {config.STORE_SUMMARY_PARQUET}")

    # Also save a summary for stores without opening dates (for map display)
    no_date_stores = costco[costco["opening_date"].isna()].copy()
    # These will be shown as gray dots on the map

    # Event study
    event = compute_event_study(merged)
    event.to_parquet(config.EVENT_STUDY_PARQUET, index=False)
    print(f"  Saved event study: {config.EVENT_STUDY_PARQUET}")

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print(f"  Stores matched: {merged['store_id'].nunique()}")
    print(f"  Stores with summary metrics: {len(summary)}")
    print(f"  Event study months: {len(event)}")
    print("=" * 60)


if __name__ == "__main__":
    main()

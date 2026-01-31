"""Load and clean the Costco store locations Excel file."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def load_costco() -> pd.DataFrame:
    print(f"Loading Costco data from {config.COSTCO_EXCEL} ...")
    df = pd.read_excel(config.COSTCO_EXCEL, engine="openpyxl")

    # Standardise column names
    col_map = {}
    for c in df.columns:
        cl = c.strip().lower().replace(" ", "_")
        if cl == "property_name":
            col_map[c] = "property_name"
        elif cl == "city":
            col_map[c] = "city"
        elif cl == "state":
            col_map[c] = "state"
        elif cl in ("zip", "zip_code", "zipcode"):
            col_map[c] = "zip"
        elif cl == "county":
            col_map[c] = "county"
        elif cl in ("year_built", "yearbuilt"):
            col_map[c] = "year_built"
        elif cl in ("month_built", "monthbuilt"):
            col_map[c] = "month_built"
        elif cl in ("lat", "latitude"):
            col_map[c] = "lat"
        elif cl in ("lon", "lng", "longitude", "long"):
            col_map[c] = "lon"
        elif "building" in cl and "status" in cl:
            col_map[c] = "building_status"
    df = df.rename(columns=col_map)

    # Keep only existing stores
    if "building_status" in df.columns:
        before = len(df)
        df = df[df["building_status"].str.strip().str.lower() == "existing"].copy()
        print(f"  Filtered to Existing: {before} -> {len(df)} stores")

    # Build opening_date
    df["year_built"] = pd.to_numeric(df["year_built"], errors="coerce")
    df["month_built"] = pd.to_numeric(df["month_built"], errors="coerce")

    def _make_date(row):
        y = row["year_built"]
        if pd.isna(y):
            return pd.NaT
        y = int(y)
        m = int(row["month_built"]) if pd.notna(row["month_built"]) else 7
        m = max(1, min(12, m))
        return pd.Timestamp(year=y, month=m, day=1)

    df["opening_date"] = df.apply(_make_date, axis=1)

    # Normalise city / state for matching
    df["city_clean"] = df["city"].astype(str).str.strip().str.lower()
    df["state_clean"] = df["state"].astype(str).str.strip().str.upper()
    df["city_state"] = df["city_clean"] + ", " + df["state_clean"]

    # Ensure lat/lon numeric
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

    # Assign a stable store_id
    df = df.reset_index(drop=True)
    df["store_id"] = df.index

    keep = [
        "store_id", "property_name", "city", "state", "zip", "county",
        "year_built", "month_built", "opening_date",
        "lat", "lon", "building_status",
        "city_clean", "state_clean", "city_state",
    ]
    keep = [c for c in keep if c in df.columns]
    df = df[keep]
    print(f"  Loaded {len(df)} Costco stores, {df['opening_date'].notna().sum()} with opening dates.")
    return df


if __name__ == "__main__":
    df = load_costco()
    print(df.head())

"""Match Costco store cities to Zillow ZHVI city names."""

import sys
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# Manual overrides: costco city_state -> zillow RegionName (as used in ZHVI)
MANUAL_OVERRIDES = {
    # NYC boroughs / neighborhoods
    "new york, NY": "New York",
    "brooklyn, NY": "New York",
    "manhattan, NY": "New York",
    "queens, NY": "New York",
    "bronx, NY": "New York",
    "staten island, NY": "New York",
    "astoria, NY": "New York",
    # Common mismatches
    "st. louis, MO": "St. Louis",
    "st louis, MO": "St. Louis",
    "st. petersburg, FL": "St. Petersburg",
    "mt. prospect, IL": "Mount Prospect",
    "mt prospect, IL": "Mount Prospect",
    "ft. worth, TX": "Fort Worth",
    "ft worth, TX": "Fort Worth",
    "mcallen, TX": "McAllen",
    # CDPs and townships
    "glen mills, PA": "Thornbury Township",
    "foster city, CA": "Foster City",
    "business costco, HI": "Honolulu",
    "hawthorne, CA": "Hawthorne",
    "south san francisco, CA": "South San Francisco",
    "san juan capistrano, CA": "San Juan Capistrano",
    "north plainfield, NJ": "North Plainfield",
    "wayne, NJ": "Wayne",
    "hackensack, NJ": "Hackensack",
    "wharton, NJ": "Wharton",
    "mt. laurel, NJ": "Mount Laurel",
    "east hanover, NJ": "East Hanover",
    "hazlet, NJ": "Hazlet",
}


def match_cities(costco_df: pd.DataFrame, zillow_df: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame mapping costco city_state -> zillow RegionName + RegionID."""

    # Build Zillow lookup: city_state -> (RegionName, RegionID, StateName)
    zil = zillow_df[["RegionID", "RegionName", "StateName"]].drop_duplicates().copy()
    zil["city_clean"] = zil["RegionName"].str.strip().str.lower()
    zil["state_clean"] = zil["StateName"].str.strip().str.upper()
    zil["city_state"] = zil["city_clean"] + ", " + zil["state_clean"]

    zillow_lookup = {}
    for _, row in zil.iterrows():
        zillow_lookup[row["city_state"]] = {
            "zillow_region_id": row["RegionID"],
            "zillow_region_name": row["RegionName"],
        }

    # Group Zillow cities by state for fuzzy matching
    zillow_by_state = {}
    for _, row in zil.iterrows():
        st = row["state_clean"]
        zillow_by_state.setdefault(st, []).append(row["city_clean"])

    costco_keys = costco_df["city_state"].unique()
    results = []

    matched_exact = 0
    matched_manual = 0
    matched_fuzzy = 0
    unmatched = 0

    for cs in costco_keys:
        city_part, state_part = cs.rsplit(", ", 1)

        # 1) Manual override
        override_key = f"{city_part}, {state_part}"
        if override_key in MANUAL_OVERRIDES:
            override_city = MANUAL_OVERRIDES[override_key].lower()
            lookup_key = f"{override_city}, {state_part}"
            if lookup_key in zillow_lookup:
                results.append({
                    "costco_city_state": cs,
                    "match_type": "manual",
                    **zillow_lookup[lookup_key],
                })
                matched_manual += 1
                continue

        # 2) Exact match
        if cs in zillow_lookup:
            results.append({
                "costco_city_state": cs,
                "match_type": "exact",
                **zillow_lookup[cs],
            })
            matched_exact += 1
            continue

        # 3) Fuzzy match within same state
        state_cities = zillow_by_state.get(state_part, [])
        if state_cities:
            best = process.extractOne(
                city_part, state_cities,
                scorer=fuzz.ratio,
                score_cutoff=config.FUZZY_MATCH_THRESHOLD,
            )
            if best:
                matched_city = best[0]
                lookup_key = f"{matched_city}, {state_part}"
                if lookup_key in zillow_lookup:
                    results.append({
                        "costco_city_state": cs,
                        "match_type": f"fuzzy ({best[1]:.0f})",
                        **zillow_lookup[lookup_key],
                    })
                    matched_fuzzy += 1
                    continue

        results.append({
            "costco_city_state": cs,
            "match_type": "unmatched",
            "zillow_region_id": None,
            "zillow_region_name": None,
        })
        unmatched += 1

    print(f"  City matching: {matched_exact} exact, {matched_manual} manual, "
          f"{matched_fuzzy} fuzzy, {unmatched} unmatched  "
          f"(out of {len(costco_keys)} unique cities)")

    return pd.DataFrame(results)


if __name__ == "__main__":
    from load_costco import load_costco
    costco = load_costco()
    zillow = pd.read_csv(config.ZILLOW_CSV, nrows=0)  # just headers for testing
    print(zillow.columns.tolist())

"""Overview Map — Pydeck map of all Costco stores with price impact color coding."""

import streamlit as st
import pandas as pd
import pydeck as pdk
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Overview Map", page_icon="🗺️", layout="wide")

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


@st.cache_data
def load_store_summary():
    path = PROCESSED_DIR / "store_summary.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def color_by_excess(val):
    """Green = positive excess growth, Red = negative, Gray = no data."""
    if pd.isna(val):
        return [160, 160, 160, 180]
    # Clamp to [-0.5, 0.5] for color mapping
    v = np.clip(val, -0.5, 0.5)
    t = (v + 0.5)  # 0 to 1
    # Red to green gradient
    r = int(255 * (1 - t))
    g = int(255 * t)
    return [r, g, 60, 200]


def main():
    st.title("Overview Map")
    st.markdown("Each dot is a Costco store. **Green** = prices grew faster after opening; **Red** = slower after.")

    summary = load_store_summary()
    if summary is None:
        st.error("No data found. Run `python run_pipeline.py` first.")
        return

    # Sidebar filters
    with st.sidebar:
        st.header("Filters")

        states = sorted(summary["state"].dropna().unique())
        selected_states = st.multiselect("States", states, default=[])

        year_min = int(summary["opening_date"].dt.year.min()) if summary["opening_date"].notna().any() else 1980
        year_max = int(summary["opening_date"].dt.year.max()) if summary["opening_date"].notna().any() else 2024
        year_range = st.slider("Year Opened", year_min, year_max, (year_min, year_max))

        show_no_date = st.checkbox("Show stores without opening date", value=True)

    # Apply filters
    df = summary.copy()
    if selected_states:
        df = df[df["state"].isin(selected_states)]

    has_date = df["opening_date"].notna()
    in_range = has_date & df["opening_date"].dt.year.between(*year_range)

    if show_no_date:
        df = df[in_range | ~has_date]
    else:
        df = df[in_range]

    # Drop rows with no lat/lon
    df = df.dropna(subset=["lat", "lon"])

    if len(df) == 0:
        st.warning("No stores match the current filters.")
        return

    # KPI cards
    col1, col2, col3 = st.columns(3)
    valid = df["excess_growth_5yr"].dropna()
    with col1:
        st.metric("Stores Shown", len(df))
    with col2:
        st.metric("Median Excess Growth (5yr)", f"{valid.median():.1%}" if len(valid) else "N/A")
    with col3:
        pct_pos = (valid > 0).mean() if len(valid) else 0
        st.metric("% Positive Impact", f"{pct_pos:.0%}")

    # Prepare map data
    map_df = df.copy()
    map_df["color"] = map_df["excess_growth_5yr"].apply(color_by_excess)
    map_df["r"] = map_df["color"].apply(lambda c: c[0])
    map_df["g"] = map_df["color"].apply(lambda c: c[1])
    map_df["b"] = map_df["color"].apply(lambda c: c[2])
    map_df["a"] = map_df["color"].apply(lambda c: c[3])

    # Tooltip text
    map_df["year_opened"] = map_df["opening_date"].dt.year.fillna(0).astype(int).replace(0, "Unknown")
    map_df["excess_str"] = map_df["excess_growth_5yr"].apply(
        lambda v: f"{v:+.1%}" if pd.notna(v) else "N/A"
    )
    map_df["price_str"] = map_df["price_at_opening"].apply(
        lambda v: f"${v:,.0f}" if pd.notna(v) else "N/A"
    )

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position=["lon", "lat"],
        get_fill_color=["r", "g", "b", "a"],
        get_radius=8000,
        pickable=True,
        auto_highlight=True,
    )

    tooltip = {
        "html": (
            "<b>{city}, {state}</b><br/>"
            "Opened: {year_opened}<br/>"
            "Price at opening: {price_str}<br/>"
            "5yr excess growth: {excess_str}"
        ),
        "style": {"backgroundColor": "#333", "color": "white", "fontSize": "13px"},
    }

    view = pdk.ViewState(latitude=39.5, longitude=-98.5, zoom=3.5, pitch=0)

    st.pydeck_chart(
        pdk.Deck(layers=[layer], initial_view_state=view, tooltip=tooltip),
        use_container_width=True,
    )

    # Data table
    with st.expander("Store Data Table"):
        display_cols = ["city", "state", "year_opened", "price_str", "excess_str",
                        "growth_before_5yr", "growth_after_5yr"]
        display_cols = [c for c in display_cols if c in map_df.columns]
        st.dataframe(map_df[display_cols].reset_index(drop=True), use_container_width=True)


main()

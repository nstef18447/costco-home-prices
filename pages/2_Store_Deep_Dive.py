"""Store Deep Dive — Single-store time series explorer."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Store Deep Dive", page_icon="🔍", layout="wide")

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


@st.cache_data
def load_merged():
    path = PROCESSED_DIR / "merged_long.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_store_summary():
    path = PROCESSED_DIR / "store_summary.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def main():
    st.title("Store Deep Dive")

    merged = load_merged()
    summary = load_store_summary()
    if merged is None or summary is None:
        st.error("No data found. Run `python run_pipeline.py` first.")
        return

    # Store selector
    summary_sorted = summary.sort_values(["state", "city"])
    store_labels = (
        summary_sorted["city"] + ", " + summary_sorted["state"]
        + " (opened " + summary_sorted["opening_date"].dt.year.fillna(0).astype(int).astype(str).replace("0", "?") + ")"
    )
    store_map = dict(zip(store_labels, summary_sorted["store_id"]))

    selected_label = st.selectbox("Select a store", list(store_map.keys()))
    store_id = store_map[selected_label]

    store_info = summary[summary["store_id"] == store_id].iloc[0]
    store_data = merged[merged["store_id"] == store_id].sort_values("date")

    if len(store_data) == 0:
        st.warning("No Zillow price data for this store's city.")
        return

    # Metric cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("City", f"{store_info['city']}, {store_info['state']}")
    with col2:
        if pd.notna(store_info["opening_date"]):
            open_str = store_info["opening_date"].strftime("%b %Y")
            precision = "(estimated)" if store_info.get("month_built") is None else ""
            st.metric("Opened", f"{open_str} {precision}".strip())
        else:
            st.metric("Opened", "Unknown")
    with col3:
        if pd.notna(store_info["price_at_opening"]):
            st.metric("Price at Opening", f"${store_info['price_at_opening']:,.0f}")
        else:
            st.metric("Price at Opening", "N/A")
    with col4:
        eg = store_info.get("excess_growth_5yr")
        if pd.notna(eg):
            st.metric("5yr Excess Growth", f"{eg:+.1%}")
        else:
            st.metric("5yr Excess Growth", "N/A")

    # Growth rate cards
    st.divider()
    gcol1, gcol2, gcol3, gcol4 = st.columns(4)
    for col, label, key in [
        (gcol1, "3yr Before", "growth_before_3yr"),
        (gcol2, "3yr After", "growth_after_3yr"),
        (gcol3, "5yr Before", "growth_before_5yr"),
        (gcol4, "5yr After", "growth_after_5yr"),
    ]:
        val = store_info.get(key)
        with col:
            st.metric(label, f"{val:.1%}" if pd.notna(val) else "N/A")

    # Time series chart
    st.divider()
    st.subheader("Home Value Over Time")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=store_data["date"], y=store_data["home_value"],
        mode="lines", name="Home Value",
        line=dict(color="#2563eb", width=2),
    ))

    # National benchmark
    if "national_median" in store_data.columns:
        fig.add_trace(go.Scatter(
            x=store_data["date"], y=store_data["national_median"],
            mode="lines", name="National Median",
            line=dict(color="#9ca3af", width=1, dash="dash"),
        ))

    # Vertical line at opening
    if pd.notna(store_info["opening_date"]):
        open_date = store_info["opening_date"]
        fig.add_vline(x=open_date, line_dash="dash", line_color="red", line_width=2,
                      annotation_text="Costco Opened", annotation_position="top left")

        # Shaded before/after windows
        window_months = 60
        before_start = open_date - pd.DateOffset(months=window_months)
        after_end = open_date + pd.DateOffset(months=window_months)

        fig.add_vrect(x0=before_start, x1=open_date,
                      fillcolor="rgba(239, 68, 68, 0.07)", line_width=0,
                      annotation_text="Before", annotation_position="top left")
        fig.add_vrect(x0=open_date, x1=after_end,
                      fillcolor="rgba(34, 197, 94, 0.07)", line_width=0,
                      annotation_text="After", annotation_position="top right")

    fig.update_layout(
        yaxis_title="Home Value ($)",
        xaxis_title="Date",
        hovermode="x unified",
        height=450,
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Normalized chart
    if pd.notna(store_info["opening_date"]):
        st.subheader("Normalized Price (100 = Opening Date)")

        base_row = store_data.loc[store_data["months_from_opening"].abs().idxmin()]
        base_price = base_row["home_value"]

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=store_data["months_from_opening"],
            y=store_data["home_value"] / base_price * 100,
            mode="lines", name="Store City",
            line=dict(color="#2563eb", width=2),
        ))

        if "national_median" in store_data.columns:
            nat_base = base_row.get("national_median", None)
            if pd.notna(nat_base) and nat_base > 0:
                fig2.add_trace(go.Scatter(
                    x=store_data["months_from_opening"],
                    y=store_data["national_median"] / nat_base * 100,
                    mode="lines", name="National Median",
                    line=dict(color="#9ca3af", width=1, dash="dash"),
                ))

        fig2.add_vline(x=0, line_dash="dash", line_color="red", line_width=2,
                       annotation_text="Opening")
        fig2.add_hline(y=100, line_dash="dot", line_color="gray", line_width=1)

        fig2.update_layout(
            xaxis_title="Months from Opening",
            yaxis_title="Normalized Price (100 = Opening)",
            hovermode="x unified",
            height=400,
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # Incomplete data warning
    if store_info.get("incomplete_before"):
        st.info("This store has an incomplete 'before' window because Zillow data starts around 2000.")


main()

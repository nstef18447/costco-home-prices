"""Aggregate Analysis — Cross-store statistical analysis and event study."""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from pathlib import Path

st.set_page_config(page_title="Aggregate Analysis", page_icon="📊", layout="wide")

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


@st.cache_data
def load_event_study():
    path = PROCESSED_DIR / "event_study.parquet"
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
    st.title("Aggregate Analysis")

    event = load_event_study()
    summary = load_store_summary()
    if event is None or summary is None:
        st.error("No data found. Run `python run_pipeline.py` first.")
        return

    # ── Event Study Chart ──────────────────────────────────────────
    st.subheader("Event Study: Normalized Price Around Costco Opening")
    st.caption("All stores aligned to month 0 (opening date). Price indexed to 100 at opening.")

    fig_event = go.Figure()
    fig_event.add_trace(go.Scatter(
        x=event["months_from_opening"], y=event["p75"],
        mode="lines", line=dict(width=0), showlegend=False,
    ))
    fig_event.add_trace(go.Scatter(
        x=event["months_from_opening"], y=event["p25"],
        mode="lines", line=dict(width=0), fill="tonexty",
        fillcolor="rgba(37, 99, 235, 0.15)", name="25th–75th Percentile",
    ))
    fig_event.add_trace(go.Scatter(
        x=event["months_from_opening"], y=event["mean"],
        mode="lines", name="Mean",
        line=dict(color="#2563eb", width=2.5),
    ))
    fig_event.add_trace(go.Scatter(
        x=event["months_from_opening"], y=event["median"],
        mode="lines", name="Median",
        line=dict(color="#f59e0b", width=2, dash="dash"),
    ))
    fig_event.add_vline(x=0, line_dash="dash", line_color="red", line_width=2,
                        annotation_text="Costco Opens")
    fig_event.update_layout(
        xaxis_title="Months from Opening",
        yaxis_title="Normalized Home Value (100 = Opening)",
        hovermode="x unified",
        height=450,
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_event, use_container_width=True)

    st.divider()

    # ── Excess Growth Distribution ─────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Excess Growth Distribution (5yr)")
        valid = summary.dropna(subset=["excess_growth_5yr"])
        fig_hist = px.histogram(
            valid, x="excess_growth_5yr", nbins=40,
            labels={"excess_growth_5yr": "5yr Excess Growth (After − Before)"},
            color_discrete_sequence=["#2563eb"],
        )
        fig_hist.add_vline(x=0, line_dash="dash", line_color="red", line_width=1.5)
        fig_hist.add_vline(x=valid["excess_growth_5yr"].median(), line_dash="dot",
                           line_color="green", annotation_text="Median")
        fig_hist.update_layout(
            xaxis_tickformat=".0%",
            height=350,
            margin=dict(l=0, r=0, t=30, b=0),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_right:
        st.subheader("Excess Growth by Decade")
        by_decade = summary.dropna(subset=["excess_growth_5yr", "decade"])
        if len(by_decade) > 0:
            fig_box_dec = px.box(
                by_decade, x="decade", y="excess_growth_5yr",
                labels={"excess_growth_5yr": "5yr Excess Growth", "decade": "Decade Opened"},
                color_discrete_sequence=["#2563eb"],
            )
            fig_box_dec.update_layout(
                yaxis_tickformat=".0%",
                height=350,
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig_box_dec, use_container_width=True)

    st.divider()

    # ── By Region ──────────────────────────────────────────────────
    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Excess Growth by Region")
        by_region = summary.dropna(subset=["excess_growth_5yr", "region"])
        if len(by_region) > 0:
            fig_box_reg = px.box(
                by_region, x="region", y="excess_growth_5yr",
                labels={"excess_growth_5yr": "5yr Excess Growth", "region": "Census Region"},
                color_discrete_sequence=["#10b981"],
            )
            fig_box_reg.update_layout(
                yaxis_tickformat=".0%",
                height=350,
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig_box_reg, use_container_width=True)

    with col_right2:
        st.subheader("Price at Opening vs Excess Growth")
        scatter_df = summary.dropna(subset=["price_at_opening", "excess_growth_5yr"])
        if len(scatter_df) > 0:
            fig_scatter = px.scatter(
                scatter_df, x="price_at_opening", y="excess_growth_5yr",
                color="region",
                labels={
                    "price_at_opening": "Home Value at Opening ($)",
                    "excess_growth_5yr": "5yr Excess Growth",
                },
                hover_data=["city", "state"],
                opacity=0.6,
            )
            fig_scatter.update_layout(
                yaxis_tickformat=".0%",
                xaxis_tickformat="$,.0f",
                height=350,
                margin=dict(l=0, r=0, t=30, b=0),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

    st.divider()

    # ── State x Decade Heatmap ─────────────────────────────────────
    st.subheader("State x Decade Heatmap: Median Excess Growth")
    heat_df = summary.dropna(subset=["excess_growth_5yr"])
    if len(heat_df) > 0:
        pivot = heat_df.pivot_table(
            values="excess_growth_5yr", index="state", columns="decade", aggfunc="median"
        )
        # Only keep states with data in at least 2 decades
        pivot = pivot.dropna(thresh=2)
        if len(pivot) > 0:
            fig_heat = px.imshow(
                pivot.values,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                color_continuous_scale="RdYlGn",
                color_continuous_midpoint=0,
                labels={"color": "Median Excess Growth"},
                aspect="auto",
            )
            fig_heat.update_layout(height=max(300, len(pivot) * 22))
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Not enough data for state x decade heatmap.")

    st.divider()

    # ── Sortable Data Table ────────────────────────────────────────
    st.subheader("Store Data Table")
    display = summary.copy()
    display["opening_year"] = display["opening_date"].dt.year
    show_cols = [
        "city", "state", "region", "decade", "opening_year",
        "price_at_opening", "growth_before_3yr", "growth_after_3yr",
        "excess_growth_3yr", "growth_before_5yr", "growth_after_5yr",
        "excess_growth_5yr",
    ]
    show_cols = [c for c in show_cols if c in display.columns]
    table_df = display[show_cols].sort_values("excess_growth_5yr", ascending=False, na_position="last")

    # Format percentage columns
    pct_cols = [c for c in show_cols if "growth" in c]
    fmt = {c: "{:.1%}" for c in pct_cols}
    fmt["price_at_opening"] = "${:,.0f}"

    st.dataframe(
        table_df.style.format(fmt, na_rep="N/A"),
        use_container_width=True,
        height=500,
    )

    # CSV export
    csv = table_df.to_csv(index=False)
    st.download_button("Download CSV", csv, "costco_store_analysis.csv", "text/csv")


main()

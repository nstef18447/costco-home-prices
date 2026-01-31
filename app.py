"""Streamlit entry point for Costco Home Price Impact Analyzer."""

import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(
    page_title="Costco Home Price Impact",
    page_icon="🏠",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@st.cache_data
def load_store_summary():
    path = PROCESSED_DIR / "store_summary.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_merged():
    path = PROCESSED_DIR / "merged_long.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_event_study():
    path = PROCESSED_DIR / "event_study.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


def main():
    st.title("Costco Home Price Impact Analyzer")
    st.markdown(
        "Analyzing how home prices change before and after a Costco store opens. "
        "Use the sidebar to navigate between pages."
    )

    summary = load_store_summary()
    if summary is None:
        st.error(
            "No processed data found. Run the pipeline first:\n\n"
            "```\npython run_pipeline.py\n```"
        )
        return

    # Quick overview KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Stores Analyzed", len(summary))
    with col2:
        valid = summary["excess_growth_5yr"].dropna()
        st.metric("Median Excess Growth (5yr)", f"{valid.median():.1%}" if len(valid) else "N/A")
    with col3:
        pct_positive = (valid > 0).mean() if len(valid) else 0
        st.metric("% Positive Impact", f"{pct_positive:.0%}")
    with col4:
        st.metric("States Covered", summary["state"].nunique())

    st.divider()
    st.markdown("### Navigate to detailed views using the sidebar pages:")
    st.markdown(
        "- **Overview Map**: Interactive map of all Costco stores with price impact color coding\n"
        "- **Store Deep Dive**: Explore individual store price histories\n"
        "- **Aggregate Analysis**: Cross-store statistical analysis and event study"
    )

    with st.sidebar:
        if st.button("Refresh Data Cache"):
            st.cache_data.clear()
            st.rerun()


if __name__ == "__main__":
    main()

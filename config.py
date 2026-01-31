from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

COSTCO_EXCEL = Path(r"C:\Users\ndste\Downloads\Costco US Data (1).xlsx")
ZILLOW_CSV = RAW_DIR / "zillow_zhvi.csv"

MERGED_PARQUET = PROCESSED_DIR / "merged_long.parquet"
STORE_SUMMARY_PARQUET = PROCESSED_DIR / "store_summary.parquet"
EVENT_STUDY_PARQUET = PROCESSED_DIR / "event_study.parquet"

# ── Zillow download ───────────────────────────────────────────────────
ZILLOW_URL = (
    "https://files.zillowstatic.com/research/public_csvs/zhvi/"
    "City_zhvi_uc_sfrcondo_tier_0.33_0.67_sm_sa_month.csv"
)
ZILLOW_MAX_AGE_DAYS = 7

# ── Analysis parameters ──────────────────────────────────────────────
ANALYSIS_WINDOW_YEARS = 5
FUZZY_MATCH_THRESHOLD = 85

# ── Ensure dirs exist ────────────────────────────────────────────────
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

"""Download Zillow ZHVI CSV if missing or stale."""

import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def download_zillow(force: bool = False) -> Path:
    dest = config.ZILLOW_CSV

    if not force and dest.exists():
        age = datetime.now() - datetime.fromtimestamp(dest.stat().st_mtime)
        if age < timedelta(days=config.ZILLOW_MAX_AGE_DAYS):
            print(f"Zillow CSV is fresh ({age.days}d old), skipping download.")
            return dest

    print(f"Downloading Zillow ZHVI from {config.ZILLOW_URL} ...")
    start = time.time()
    resp = requests.get(config.ZILLOW_URL, stream=True, timeout=120)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    downloaded = 0
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            downloaded += len(chunk)
            if total:
                pct = downloaded / total * 100
                print(f"\r  {pct:5.1f}%  ({downloaded >> 20} MB)", end="", flush=True)
    elapsed = time.time() - start
    print(f"\n  Saved to {dest}  ({downloaded >> 20} MB in {elapsed:.0f}s)")
    return dest


if __name__ == "__main__":
    force = "--force" in sys.argv
    download_zillow(force=force)

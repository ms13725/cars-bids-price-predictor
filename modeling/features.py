"""Load raw scraped auction JSONL files and build a clean feature table for modeling."""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from modeling.config import ALL_SOURCES

# Derived from the shared registry (not a blind glob of data/*.jsonl) so
# scratch/duplicate files like temp.jsonl and vip.jsonl are excluded from
# training data, and the scrape orchestrator and feature builder can't drift.
RAW_FILES = [s.file for s in ALL_SOURCES]

# See scraper.py's CORE_REQUIRED_FIELDS comment: this mapping is inferred by
# correlating the transmission code with "Manual" mentions in sub_title. It
# is not documented by carsandbids.com - verify against a larger sample
# before trusting it fully.
TRANSMISSION_MAP = {1: "automatic", 2: "manual"}

_MILEAGE_RE = re.compile(r"[\d,]+")
_YEAR_RE = re.compile(r"^(\d{4})\b")
_STATE_RE = re.compile(r",\s*([A-Z]{2})\s+\d{5}")

CURRENT_YEAR = datetime.now().year


def load_raw_auctions(data_dir: Path = Path("data"), files: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Read the given JSONL files under data_dir into a flat list of dicts.

    Tolerant of old-schema rows that predate the newer optional fields.
    """
    files = files if files is not None else RAW_FILES
    records = []
    for filename in files:
        path = Path(data_dir) / filename
        if not path.exists():
            continue
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
    return records


def parse_mileage(mileage_str: Optional[str]) -> Optional[int]:
    """'19,100 Miles' -> 19100. Returns None if unparseable."""
    if not mileage_str or not isinstance(mileage_str, str):
        return None
    match = _MILEAGE_RE.search(mileage_str)
    if not match:
        return None
    try:
        return int(match.group(0).replace(",", ""))
    except ValueError:
        return None


def parse_year(title: Optional[str]) -> Optional[int]:
    """Leading 4-digit year token from a title like '2011 Audi R8 V10 Coupe'."""
    if not title:
        return None
    match = _YEAR_RE.match(title.strip())
    if not match:
        return None
    year = int(match.group(1))
    if 1900 <= year <= CURRENT_YEAR + 1:
        return year
    return None


def map_transmission(code: Optional[int]) -> str:
    """Map the API's numeric transmission code to a human-readable label."""
    if code is None:
        return "unknown"
    return TRANSMISSION_MAP.get(code, "unknown")


def parse_state(location: Optional[str]) -> Optional[str]:
    """'Gilbert, AZ 85297' -> 'AZ'. Returns None if unparseable."""
    if not location:
        return None
    match = _STATE_RE.search(location)
    return match.group(1) if match else None


def to_bool01(value: Any) -> Optional[int]:
    """None stays None; otherwise coerce to 0/1."""
    if value is None:
        return None
    return int(bool(value))


def derive_model(title: Optional[str], queried_make: Optional[str], queried_model: Optional[str]) -> Optional[str]:
    """Best available model name.

    Prefers the reliably-known queried_model. When a scrape covered a whole
    make with no specific model, falls back to a heuristic: strip the leading
    year and the make token(s) from the title and take what's left. This is
    not NLP - it's an MVP heuristic and will be noisy for multi-word
    makes/unusual title formats.
    """
    if queried_model:
        return queried_model
    if not title:
        return None

    remainder = _YEAR_RE.sub("", title, count=1).strip()
    if queried_make:
        make_tokens = queried_make.replace("-", " ").split()
        remainder_tokens = remainder.split()
        while remainder_tokens and make_tokens and remainder_tokens[0].lower() == make_tokens[0].lower():
            remainder_tokens.pop(0)
            make_tokens.pop(0)
        remainder = " ".join(remainder_tokens)

    return remainder or None


def auction_month(auction_end: Optional[str]) -> Optional[int]:
    """Coarse seasonality signal (1-12) from the ISO auction_end timestamp."""
    if not auction_end:
        return None
    try:
        return datetime.fromisoformat(auction_end.replace("Z", "+00:00")).month
    except ValueError:
        return None


def build_feature_frame(raw_records: List[Dict[str, Any]]) -> pd.DataFrame:
    """Turn raw scraped auction records into one clean row per auction.

    Drops rows missing sale_amount, mileage, or year - these are essential
    for modeling and can't be reasonably imputed. make/model/state default to
    "unknown" rather than None so downstream categorical encoding never sees
    NaN.
    """
    rows = []
    dropped = 0
    for item in raw_records:
        year = parse_year(item.get("title"))
        mileage = parse_mileage(item.get("mileage"))
        sale_amount = item.get("sale_amount")

        if year is None or mileage is None or not sale_amount:
            dropped += 1
            continue

        queried_make = item.get("queried_make")
        queried_model = item.get("queried_model")

        rows.append({
            "id": item.get("id"),
            "make": queried_make or "unknown",
            "model": derive_model(item.get("title"), queried_make, queried_model) or "unknown",
            "year": year,
            "mileage": mileage,
            "transmission_label": map_transmission(item.get("transmission")),
            "transmission_code": item.get("transmission"),
            "state": parse_state(item.get("location")) or "unknown",
            "no_reserve": to_bool01(item.get("no_reserve")),
            "has_inspection": to_bool01(item.get("has_inspection")),
            "auction_month": auction_month(item.get("auction_end")),
            "auction_end": item.get("auction_end"),
            "sale_amount": sale_amount,
        })

    if dropped:
        print(f"build_feature_frame: dropped {dropped} of {len(raw_records)} records "
              f"(missing sale_amount/mileage/year)")

    return pd.DataFrame(rows)


def save_processed(df: pd.DataFrame, path: Path = Path("data/processed/auctions.csv")) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")


def main():
    raw_records = load_raw_auctions()
    print(f"Loaded {len(raw_records)} raw auction records")
    df = build_feature_frame(raw_records)
    save_processed(df)


if __name__ == "__main__":
    main()

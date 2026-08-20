"""Predict an auction sale price for a car given its attributes.

Usage:
    python predict.py --make porsche --model 911 --year 2015 --mileage 30000 --transmission manual
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modeling.train import CATEGORICAL_COLS, NUMERIC_COLS


def normalize_term(term: str) -> str:
    """Match scraper.py's normalize_url_param so make/model line up with training categories."""
    return term.strip().lower().replace(" ", "-")


def build_input_row(args) -> pd.DataFrame:
    import datetime

    row = {
        "make": normalize_term(args.make),
        "model": normalize_term(args.model) if args.model else "unknown",
        "transmission_label": args.transmission,
        "state": args.state.strip().upper() if args.state else "unknown",
        "year": args.year,
        "mileage": args.mileage,
        "auction_month": datetime.datetime.now().month,
        "no_reserve": int(args.no_reserve),
        "has_inspection": int(args.has_inspection),
    }
    return pd.DataFrame([row], columns=CATEGORICAL_COLS + NUMERIC_COLS)


def warn_unseen_categories(row: pd.DataFrame, categories_path: Path) -> None:
    if not categories_path.exists():
        return
    with open(categories_path) as f:
        known = json.load(f)

    for col in ("make", "model"):
        value = row.iloc[0][col]
        if col in known and value not in known[col] and value != "unknown":
            print(
                f"Warning: '{value}' ({col}) was not seen during training - "
                f"this prediction may be unreliable.",
                file=sys.stderr,
            )


def main():
    parser = argparse.ArgumentParser(description="Predict a car's auction sale price")
    parser.add_argument("--make", required=True, help="Vehicle make (e.g. 'porsche')")
    parser.add_argument("--model", help="Vehicle model (e.g. '911')")
    parser.add_argument("--year", type=int, required=True, help="Model year")
    parser.add_argument("--mileage", type=int, required=True, help="Mileage")
    parser.add_argument("--transmission", choices=["manual", "automatic"], required=True)
    parser.add_argument("--state", help="Two-letter US state (optional)")
    parser.add_argument("--no-reserve", action="store_true", default=False)
    parser.add_argument("--has-inspection", action="store_true", default=False)
    parser.add_argument("--model-path", default="models/best_pipeline.joblib", help="Trained pipeline to use")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: no trained model found at {model_path}. Run modeling/train.py first.", file=sys.stderr)
        sys.exit(1)

    pipeline = joblib.load(model_path)
    row = build_input_row(args)

    warn_unseen_categories(row, model_path.parent / "categories.json")

    predicted_log_price = pipeline.predict(row)[0]
    predicted_price = np.expm1(predicted_log_price)

    print(f"Predicted sale price: ${predicted_price:,.0f}")


if __name__ == "__main__":
    main()

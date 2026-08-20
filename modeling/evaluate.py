"""Final, single-touch evaluation of the deployed pipeline on the held-out
test split. This is the only script in the pipeline that reads test.csv -
everything upstream (tune.py, train.py) only ever sees train/val.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from modeling.train import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, evaluate_predictions


def threshold_accuracy(y_true: np.ndarray, y_pred: np.ndarray, thresholds=(0.05, 0.10, 0.15, 0.20)) -> dict:
    """Fraction of predictions within each relative-error threshold of actual price."""
    pct_error = np.abs(y_pred - y_true) / y_true
    return {f"within_{int(round(t * 100))}pct": float(np.mean(pct_error <= t)) for t in thresholds}


def per_make_breakdown(df: pd.DataFrame, thresholds=(0.05, 0.10, 0.15, 0.20), min_rows: int = 15):
    """df must have columns: make, actual_sale_amount, predicted_sale_amount.

    Returns (qualifying, excluded) - makes with >= min_rows test rows get a
    full metrics dict, sorted by row count descending; smaller makes are
    reported (with just their count) in excluded rather than silently dropped.
    """
    qualifying, excluded = [], []
    for make, group in df.groupby("make"):
        n = len(group)
        if n < min_rows:
            excluded.append({"make": make, "n": n})
            continue
        y_true = group["actual_sale_amount"].to_numpy()
        y_pred = group["predicted_sale_amount"].to_numpy()
        entry = {
            "make": make,
            "n": n,
            "mae": float(np.mean(np.abs(y_pred - y_true))),
        }
        entry.update(threshold_accuracy(y_true, y_pred, thresholds))
        qualifying.append(entry)

    qualifying.sort(key=lambda e: e["n"], reverse=True)
    excluded.sort(key=lambda e: e["n"], reverse=True)
    return qualifying, excluded


def resolve_model_name(model_path: Path, output_dir: Path) -> str:
    training_report_path = output_dir / "training_report.json"
    if training_report_path.exists():
        with open(training_report_path) as f:
            return json.load(f).get("chosen_model", model_path.stem)
    return model_path.stem


def main():
    parser = argparse.ArgumentParser(description="Final evaluation of the deployed pipeline on the test split")
    parser.add_argument("--model-path", default="models/best_pipeline.joblib")
    parser.add_argument("--test", default="data/processed/test.csv")
    parser.add_argument("--output-dir", default="models")
    parser.add_argument("--min-rows-per-make", type=int, default=15)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.20])
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model_path)
    pipeline = joblib.load(model_path)
    model_name = resolve_model_name(model_path, output_dir)

    test_df = pd.read_csv(args.test)
    print(f"Loaded {len(test_df)} test rows from {args.test}")

    X_test = test_df[CATEGORICAL_COLS + NUMERIC_COLS]
    y_test_log = np.log1p(test_df[TARGET_COL])

    overall = evaluate_predictions(pipeline, X_test, y_test_log)

    predicted = np.expm1(pipeline.predict(X_test))
    actual = test_df[TARGET_COL].to_numpy()
    overall.update(threshold_accuracy(actual, predicted, args.thresholds))

    predictions_df = test_df[["id", "make", "model", "year", "mileage", "transmission_label", "state"]].copy()
    predictions_df["actual_sale_amount"] = actual
    predictions_df["predicted_sale_amount"] = predicted
    predictions_df["error"] = predicted - actual
    predictions_df["pct_error"] = np.abs(predicted - actual) / actual

    predictions_path = output_dir / "test_predictions.csv"
    predictions_df.to_csv(predictions_path, index=False)

    qualifying, excluded = per_make_breakdown(
        predictions_df, thresholds=args.thresholds, min_rows=args.min_rows_per_make
    )

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "test_rows": len(test_df),
        "overall": overall,
        "per_make": qualifying,
        "excluded_makes": excluded,
        "min_rows_per_make": args.min_rows_per_make,
    }
    report_path = output_dir / "evaluation_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Final test-set evaluation ===")
    print(f"Model: {model_name}")
    print(f"MAE: ${overall['mae']:,.0f}  RMSE: ${overall['rmse']:,.0f}  R2: {overall['r2']:.3f}")
    for t in args.thresholds:
        key = f"within_{int(round(t * 100))}pct"
        print(f"  {int(round(t * 100))}% tolerance: {overall[key] * 100:.1f}% of predictions")
    print(f"\nSaved {report_path} and {predictions_path}")


if __name__ == "__main__":
    main()

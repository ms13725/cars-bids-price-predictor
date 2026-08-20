"""Train and compare price-prediction models on the processed auction dataset.

Usage:
    python modeling/train.py
    python modeling/train.py --models linear random_forest --cv 5 --test-size 0.15
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLS = ["make", "model", "transmission_label", "state"]
NUMERIC_COLS = ["year", "mileage", "auction_month", "no_reserve", "has_inspection"]
TARGET_COL = "sale_amount"

MODEL_FACTORIES = {
    "linear": lambda: LinearRegression(),
    "ridge": lambda: Ridge(),
    "random_forest": lambda: RandomForestRegressor(random_state=42),
    "gradient_boosting": lambda: GradientBoostingRegressor(random_state=42),
}


def build_preprocessor() -> ColumnTransformer:
    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=2)),
    ])
    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("cat", categorical_pipeline, CATEGORICAL_COLS),
        ("num", numeric_pipeline, NUMERIC_COLS),
    ])


def build_pipeline(model_name: str) -> Pipeline:
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", MODEL_FACTORIES[model_name]()),
    ])


def dollar_mae_scorer(estimator, X, y_log):
    """MAE in dollar space, for use as a cross_validate scorer on a log1p target."""
    preds_log = estimator.predict(X)
    return -mean_absolute_error(np.expm1(y_log), np.expm1(preds_log))


def evaluate_holdout(pipeline: Pipeline, X_test: pd.DataFrame, y_test_log: pd.Series) -> dict:
    preds_log = pipeline.predict(X_test)
    y_true = np.expm1(y_test_log)
    y_pred = np.expm1(preds_log)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def main():
    parser = argparse.ArgumentParser(description="Train and compare car price prediction models")
    parser.add_argument("--data", default="data/processed/auctions.csv", help="Processed dataset CSV")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_FACTORIES), default=list(MODEL_FACTORIES),
        help="Model families to train and compare"
    )
    parser.add_argument("--cv", type=int, default=5, help="Number of cross-validation folds")
    parser.add_argument("--test-size", type=float, default=0.15, help="Held-out fraction for final reported metrics")
    parser.add_argument("--output-dir", default="models", help="Directory to save trained pipelines")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")

    X = df[CATEGORICAL_COLS + NUMERIC_COLS]
    y_log = np.log1p(df[TARGET_COL])

    X_train, X_test, y_train_log, y_test_log = train_test_split(
        X, y_log, test_size=args.test_size, random_state=42
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    kfold = KFold(n_splits=args.cv, shuffle=True, random_state=42)
    results = []
    fitted_pipelines = {}

    for model_name in args.models:
        pipeline = build_pipeline(model_name)

        cv_scores = cross_validate(
            pipeline, X_train, y_train_log, cv=kfold,
            scoring=make_scorer(lambda y_true, y_pred: -mean_absolute_error(np.expm1(y_true), np.expm1(y_pred))),
        )
        cv_mae = -cv_scores["test_score"]

        pipeline.fit(X_train, y_train_log)
        holdout = evaluate_holdout(pipeline, X_test, y_test_log)

        results.append({
            "model": model_name,
            "cv_mae_mean": cv_mae.mean(),
            "cv_mae_std": cv_mae.std(),
            "holdout_mae": holdout["mae"],
            "holdout_rmse": holdout["rmse"],
            "holdout_r2": holdout["r2"],
        })
        fitted_pipelines[model_name] = pipeline

        joblib.dump(pipeline, output_dir / f"{model_name}_pipeline.joblib")

    results_df = pd.DataFrame(results).sort_values("cv_mae_mean")
    print("\n=== Model comparison (dollar-space metrics) ===")
    print(results_df.to_string(index=False, formatters={
        "cv_mae_mean": "${:,.0f}".format,
        "cv_mae_std": "${:,.0f}".format,
        "holdout_mae": "${:,.0f}".format,
        "holdout_rmse": "${:,.0f}".format,
        "holdout_r2": "{:.3f}".format,
    }))

    best_model_name = results_df.iloc[0]["model"]
    best_pipeline = fitted_pipelines[best_model_name]
    joblib.dump(best_pipeline, output_dir / "best_pipeline.joblib")
    print(f"\nBest model: {best_model_name} (saved as {output_dir / 'best_pipeline.joblib'})")

    # Shared across all saved pipelines (derived from the training data, not
    # a specific model) - predict.py uses this to warn about unseen categories.
    known_categories = {
        col: sorted(str(v) for v in X_train[col].dropna().unique())
        for col in CATEGORICAL_COLS
    }
    with open(output_dir / "categories.json", "w") as f:
        json.dump(known_categories, f, indent=2)


if __name__ == "__main__":
    main()

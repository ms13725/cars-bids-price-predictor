"""Train and compare price-prediction models on train/val splits produced by
modeling/dataset.py. Hyperparameters come from modeling/tune.py's output
(models/tuning_results.json) - this script's job is to refit each family with
its tuned params on train, pick a winner by val performance, and persist the
final pipeline (refit on train+val) for predict.py/evaluate.py to use.

The test split is never read here - see modeling/evaluate.py.

Usage:
    python modeling/train.py
    python modeling/train.py --models linear ridge
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_COLS = ["make", "model", "transmission_label", "state"]
NUMERIC_COLS = ["year", "mileage", "auction_month", "no_reserve", "has_inspection"]
TARGET_COL = "sale_amount"

MODEL_FACTORIES = {
    "linear": lambda **kw: LinearRegression(**kw),
    "ridge": lambda **kw: Ridge(**kw),
    "random_forest": lambda **kw: RandomForestRegressor(random_state=42, **kw),
    "gradient_boosting": lambda **kw: GradientBoostingRegressor(random_state=42, **kw),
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


def build_pipeline(model_name: str, params: dict = None) -> Pipeline:
    """params, if given, uses the "model__"-prefixed keys tune.py's
    GridSearchCV/RandomizedSearchCV produces (since the search ran over the
    full pipeline) - the prefix is stripped before constructing a fresh
    estimator here.
    """
    model_params = {k.removeprefix("model__"): v for k, v in (params or {}).items()}
    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", MODEL_FACTORIES[model_name](**model_params)),
    ])


def evaluate_predictions(pipeline: Pipeline, X: pd.DataFrame, y_log: pd.Series) -> dict:
    """Dollar-space MAE/RMSE/R2 for a pipeline trained on a log1p target.
    Reused for both val comparison here and test scoring in evaluate.py.
    """
    preds_log = pipeline.predict(X)
    y_true = np.expm1(y_log)
    y_pred = np.expm1(preds_log)
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": root_mean_squared_error(y_true, y_pred),
        "r2": r2_score(y_true, y_pred),
    }


def load_tuning_results(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return data.get("results", {})


def main():
    parser = argparse.ArgumentParser(description="Train and compare car price prediction models")
    parser.add_argument("--data-dir", default="data/processed", help="Directory with train.csv/val.csv")
    parser.add_argument("--tuning-results", default="models/tuning_results.json")
    parser.add_argument(
        "--models", nargs="+", choices=list(MODEL_FACTORIES), default=list(MODEL_FACTORIES),
        help="Model families to train and compare"
    )
    parser.add_argument("--output-dir", default="models", help="Directory to save trained pipelines")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    train_df = pd.read_csv(data_dir / "train.csv")
    val_df = pd.read_csv(data_dir / "val.csv")
    print(f"Loaded {len(train_df)} train rows, {len(val_df)} val rows from {data_dir}")

    tuning_results = load_tuning_results(Path(args.tuning_results))

    X_train = train_df[CATEGORICAL_COLS + NUMERIC_COLS]
    y_train_log = np.log1p(train_df[TARGET_COL])
    X_val = val_df[CATEGORICAL_COLS + NUMERIC_COLS]
    y_val_log = np.log1p(val_df[TARGET_COL])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    train_only_pipelines = {}

    for model_name in args.models:
        params = tuning_results.get(model_name, {}).get("best_params")
        pipeline = build_pipeline(model_name, params)
        pipeline.fit(X_train, y_train_log)

        val_metrics = evaluate_predictions(pipeline, X_val, y_val_log)

        results.append({
            "model": model_name,
            "tuned": params is not None,
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
        })
        train_only_pipelines[model_name] = pipeline

        joblib.dump(pipeline, output_dir / f"{model_name}_pipeline.joblib")

    results_df = pd.DataFrame(results).sort_values("val_mae")
    print("\n=== Model comparison (val split, dollar-space metrics) ===")
    print(results_df.to_string(index=False, formatters={
        "val_mae": "${:,.0f}".format,
        "val_rmse": "${:,.0f}".format,
        "val_r2": "{:.3f}".format,
    }))

    best_model_name = results_df.iloc[0]["model"]
    best_params = tuning_results.get(best_model_name, {}).get("best_params")

    # Refit the winner on train+val combined - once model/hyperparameter
    # selection is locked in, there's no reason to leave val's rows unused
    # in the deployed model. The test split is still never touched here.
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    X_train_val = train_val_df[CATEGORICAL_COLS + NUMERIC_COLS]
    y_train_val_log = np.log1p(train_val_df[TARGET_COL])

    best_pipeline = build_pipeline(best_model_name, best_params)
    best_pipeline.fit(X_train_val, y_train_val_log)
    joblib.dump(best_pipeline, output_dir / "best_pipeline.joblib")
    print(f"\nBest model: {best_model_name} (saved as {output_dir / 'best_pipeline.joblib'}, "
          f"refit on train+val = {len(train_val_df)} rows)")

    # Shared across all saved pipelines (derived from the data the deployed
    # model was actually fit on) - predict.py uses this to warn about unseen
    # categories.
    known_categories = {
        col: sorted(str(v) for v in X_train_val[col].dropna().unique())
        for col in CATEGORICAL_COLS
    }
    with open(output_dir / "categories.json", "w") as f:
        json.dump(known_categories, f, indent=2)

    training_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "chosen_model": best_model_name,
        "val_metrics_per_family": results,
        "split_sizes": {"train": len(train_df), "val": len(val_df)},
    }
    with open(output_dir / "training_report.json", "w") as f:
        json.dump(training_report, f, indent=2)


if __name__ == "__main__":
    main()

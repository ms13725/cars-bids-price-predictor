"""Hyperparameter search per model family, using the train split only.

Never touches val or test - that's the whole point of the train/val/test
separation modeling/dataset.py sets up. modeling/train.py consumes this
script's output (models/tuning_results.json) to build the final tuned
pipelines and pick a winner via the val split.
"""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import make_scorer, mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV

from modeling.train import CATEGORICAL_COLS, NUMERIC_COLS, TARGET_COL, build_pipeline

PARAM_GRIDS = {
    "ridge": {
        "model__alpha": [0.1, 1.0, 5.0, 10.0, 50.0, 100.0],
    },
    "random_forest": {
        "model__n_estimators": [100, 200, 300, 400],
        "model__max_depth": [8, 12, 16, 24, None],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", 0.5, 1.0],
    },
    "gradient_boosting": {
        "model__n_estimators": [100, 200, 300],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__max_depth": [2, 3, 4, 5],
        "model__subsample": [0.8, 1.0],
    },
}

# linear (LinearRegression) has no meaningful hyperparameters to search, so it
# isn't tuned here - it's still included as a fixed baseline in train.py's
# family comparison.
SEARCH_KIND = {"ridge": "grid", "random_forest": "random", "gradient_boosting": "random"}


def make_dollar_mae_scorer():
    """Reusable scorer: MAE in dollar space for a model trained on a log1p target."""
    def _score(y_true_log, y_pred_log):
        return -mean_absolute_error(np.expm1(y_true_log), np.expm1(y_pred_log))
    return make_scorer(_score)


def tune_model(model_name: str, X_train, y_train_log, cv: int = 5, n_iter: int = 20, seed: int = 42) -> dict:
    """Search model_name's hyperparameters using only the given training data."""
    pipeline = build_pipeline(model_name)
    grid = PARAM_GRIDS[model_name]
    kfold = KFold(n_splits=cv, shuffle=True, random_state=seed)
    scorer = make_dollar_mae_scorer()

    if SEARCH_KIND[model_name] == "grid":
        search = GridSearchCV(pipeline, grid, scoring=scorer, cv=kfold, n_jobs=-1)
    else:
        search = RandomizedSearchCV(
            pipeline, grid, scoring=scorer, cv=kfold, n_jobs=-1,
            n_iter=n_iter, random_state=seed,
        )

    search.fit(X_train, y_train_log)

    best_idx = search.best_index_
    cv_results = search.cv_results_

    return {
        "search_type": SEARCH_KIND[model_name],
        "best_params": search.best_params_,
        "cv_mae_mean": float(-cv_results["mean_test_score"][best_idx]),
        "cv_mae_std": float(cv_results["std_test_score"][best_idx]),
        "n_candidates": len(cv_results["params"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Hyperparameter search per model family (train split only)")
    parser.add_argument("--train", default="data/processed/train.csv")
    parser.add_argument("--output", default="models/tuning_results.json")
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n-iter", type=int, default=20, help="Candidates to sample for randomized search")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--models", nargs="+", choices=list(PARAM_GRIDS), default=list(PARAM_GRIDS),
        help="Model families to tune"
    )
    args = parser.parse_args()

    train_df = pd.read_csv(args.train)
    print(f"Loaded {len(train_df)} training rows from {args.train}")

    X_train = train_df[CATEGORICAL_COLS + NUMERIC_COLS]
    y_train_log = np.log1p(train_df[TARGET_COL])

    results = {}
    for model_name in args.models:
        print(f"\nTuning {model_name} ({SEARCH_KIND[model_name]} search)...")
        result = tune_model(model_name, X_train, y_train_log, cv=args.cv, n_iter=args.n_iter, seed=args.seed)
        results[model_name] = result
        print(f"  Best CV MAE: ${result['cv_mae_mean']:,.0f} (+/- ${result['cv_mae_std']:,.0f}), "
              f"params: {result['best_params']}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"generated_at": datetime.now(timezone.utc).isoformat(), "results": results}, f, indent=2)
    print(f"\nSaved tuning results to {output_path}")


if __name__ == "__main__":
    main()

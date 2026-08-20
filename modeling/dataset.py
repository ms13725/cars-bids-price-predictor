"""Reproducible, stratified-by-make train/val/test split for the processed
auction dataset. Every later step (tuning, training, evaluation) reads the
fixed CSVs this produces rather than re-splitting - that's what guarantees
the test set is only ever touched once, in modeling/evaluate.py.
"""

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple

import pandas as pd


def stratified_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    strat_col: str = "make",
    min_rows_for_split: int = 5,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministic stratified split by strat_col.

    Groups with fewer than min_rows_for_split rows go entirely to train (too
    small to divide three ways or evaluate on meaningfully). Larger groups are
    shuffled with a seed derived from (seed, group value) - so the result is
    identical regardless of row order in the input - and sliced
    proportionally, with a floor of at least 1 row in val and test for any
    group that qualifies.
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-9, "fracs must sum to 1"

    train_idx, val_idx, test_idx = [], [], []

    for group_value, group_df in df.groupby(strat_col, sort=True):
        n = len(group_df)
        indices = list(group_df.index)

        if n < min_rows_for_split:
            train_idx.extend(indices)
            continue

        rng = random.Random(f"{seed}:{group_value}")
        rng.shuffle(indices)

        n_val = max(1, round(n * val_frac))
        n_test = max(1, round(n * test_frac))
        n_val = min(n_val, n - 2)
        n_test = min(n_test, n - n_val - 1)
        n_train = n - n_val - n_test

        train_idx.extend(indices[:n_train])
        val_idx.extend(indices[n_train:n_train + n_val])
        test_idx.extend(indices[n_train + n_val:])

    train_df = df.loc[train_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    val_df = df.loc[val_idx].sample(frac=1, random_state=seed).reset_index(drop=True)
    test_df = df.loc[test_idx].sample(frac=1, random_state=seed).reset_index(drop=True)

    return train_df, val_df, test_df


def build_split_manifest(
    df, train_df, val_df, test_df, seed, train_frac, val_frac, test_frac,
    min_rows_for_split, strat_col="make",
) -> dict:
    per_make = {}
    for group_value, group_df in df.groupby(strat_col):
        per_make[str(group_value)] = {
            "total": len(group_df),
            "train": int((train_df[strat_col] == group_value).sum()),
            "val": int((val_df[strat_col] == group_value).sum()),
            "test": int((test_df[strat_col] == group_value).sum()),
        }
    forced_to_train = [
        k for k, v in per_make.items() if v["val"] == 0 and v["test"] == 0 and v["total"] > 0
    ]

    return {
        "seed": seed,
        "train_frac": train_frac,
        "val_frac": val_frac,
        "test_frac": test_frac,
        "min_rows_for_split": min_rows_for_split,
        "total_rows": len(df),
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "test_rows": len(test_df),
        "per_make": per_make,
        "makes_forced_to_train": forced_to_train,
    }


def save_splits(train_df, val_df, test_df, manifest, output_dir: Path = Path("data/processed")) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_dir / "train.csv", index=False)
    val_df.to_csv(output_dir / "val.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    with open(output_dir / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved {len(train_df)} train / {len(val_df)} val / {len(test_df)} test rows to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Build a reproducible stratified train/val/test split")
    parser.add_argument("--data", default="data/processed/auctions.csv")
    parser.add_argument("--output-dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--min-rows-for-split", type=int, default=5)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")

    train_df, val_df, test_df = stratified_split(
        df, train_frac=args.train_frac, val_frac=args.val_frac, test_frac=args.test_frac,
        seed=args.seed, min_rows_for_split=args.min_rows_for_split,
    )

    manifest = build_split_manifest(
        df, train_df, val_df, test_df, args.seed, args.train_frac, args.val_frac, args.test_frac,
        args.min_rows_for_split,
    )
    manifest["generated_at"] = datetime.now(timezone.utc).isoformat()

    save_splits(train_df, val_df, test_df, manifest, output_dir=Path(args.output_dir))


if __name__ == "__main__":
    main()

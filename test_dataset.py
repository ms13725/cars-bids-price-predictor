#!/usr/bin/env python3
"""Validation tests for modeling/dataset.py's train/val/test split logic."""

import pandas as pd

from modeling.dataset import stratified_split


def make_synthetic_df(makes_counts: dict) -> pd.DataFrame:
    rows = []
    counter = 0
    for make, count in makes_counts.items():
        for _ in range(count):
            rows.append({"id": f"{make}-{counter}", "make": make, "sale_amount": 10000 + counter})
            counter += 1
    return pd.DataFrame(rows)


def test_split_reproducible():
    """Same seed on the same data should produce identical splits."""
    df = make_synthetic_df({"bmw": 200, "ferrari": 50, "lotus": 30})

    train1, val1, test1 = stratified_split(df, seed=42)
    train2, val2, test2 = stratified_split(df, seed=42)

    assert set(train1["id"]) == set(train2["id"]), "train split should be reproducible"
    assert set(val1["id"]) == set(val2["id"]), "val split should be reproducible"
    assert set(test1["id"]) == set(test2["id"]), "test split should be reproducible"

    print("✓ Split reproducibility test passed")


def test_split_no_overlap():
    """train/val/test should be pairwise disjoint and union to the full dataset."""
    df = make_synthetic_df({"bmw": 200, "ferrari": 50, "lotus": 30})
    train_df, val_df, test_df = stratified_split(df, seed=42)

    train_ids, val_ids, test_ids = set(train_df["id"]), set(val_df["id"]), set(test_df["id"])

    assert train_ids.isdisjoint(val_ids), "train/val should not overlap"
    assert train_ids.isdisjoint(test_ids), "train/test should not overlap"
    assert val_ids.isdisjoint(test_ids), "val/test should not overlap"

    all_ids = train_ids | val_ids | test_ids
    assert all_ids == set(df["id"]), "splits should union to the full dataset"

    print("✓ No-overlap test passed")


def test_split_ratios_approx():
    """A large single-make dataset should split close to the requested ratios."""
    df = make_synthetic_df({"bmw": 1000})
    train_df, val_df, test_df = stratified_split(df, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=42)

    total = len(df)
    train_frac = len(train_df) / total
    val_frac = len(val_df) / total
    test_frac = len(test_df) / total

    assert abs(train_frac - 0.70) < 0.02, f"train frac {train_frac} not near 0.70"
    assert abs(val_frac - 0.15) < 0.02, f"val frac {val_frac} not near 0.15"
    assert abs(test_frac - 0.15) < 0.02, f"test frac {test_frac} not near 0.15"

    print("✓ Split ratio test passed")


def test_small_make_goes_entirely_to_train():
    """A make below min_rows_for_split should end up 100% in train, none in val/test."""
    df = make_synthetic_df({"bmw": 200, "rolls-royce": 3})
    train_df, val_df, test_df = stratified_split(df, seed=42, min_rows_for_split=5)

    rr_train = (train_df["make"] == "rolls-royce").sum()
    rr_val = (val_df["make"] == "rolls-royce").sum()
    rr_test = (test_df["make"] == "rolls-royce").sum()

    assert rr_train == 3, f"expected all 3 rolls-royce rows in train, got {rr_train}"
    assert rr_val == 0 and rr_test == 0, "small make should not appear in val/test"

    print("✓ Small-make-to-train test passed")


def main():
    """Run all dataset split validation tests."""
    print("\n=== modeling/dataset.py Validation Tests ===\n")

    try:
        test_split_reproducible()
        test_split_no_overlap()
        test_split_ratios_approx()
        test_small_make_goes_entirely_to_train()

        print("\n✓ All dataset split tests passed!")

    except AssertionError as e:
        print(f"\n✗ Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        return 1

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())

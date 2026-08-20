#!/usr/bin/env python3
"""Validation tests for modeling/evaluate.py's accuracy-reporting logic."""

import numpy as np
import pandas as pd

from modeling.evaluate import per_make_breakdown, threshold_accuracy


def test_threshold_accuracy_known_values():
    """Hand-built arrays with exactly-known percentage errors."""
    y_true = np.array([100.0, 100.0, 100.0, 100.0])
    y_pred = np.array([104.0, 111.0, 120.0, 130.0])  # pct errors: 0.04, 0.11, 0.20, 0.30

    result = threshold_accuracy(y_true, y_pred, thresholds=(0.05, 0.10, 0.15, 0.20))

    assert result["within_5pct"] == 0.25, result   # only the 0.04 error
    assert result["within_10pct"] == 0.25, result  # 0.11 doesn't qualify
    assert result["within_15pct"] == 0.5, result   # 0.04, 0.11
    assert result["within_20pct"] == 0.75, result  # 0.04, 0.11, 0.20

    print("✓ Threshold accuracy known-values test passed")


def test_per_make_breakdown_min_rows_cutoff():
    """A make below min_rows should be excluded rather than silently dropped."""
    rows = []
    for i in range(20):
        rows.append({"make": "bmw", "actual_sale_amount": 50000.0, "predicted_sale_amount": 51000.0})
    for i in range(3):
        rows.append({"make": "rolls-royce", "actual_sale_amount": 200000.0, "predicted_sale_amount": 210000.0})
    df = pd.DataFrame(rows)

    qualifying, excluded = per_make_breakdown(df, min_rows=15)

    qualifying_makes = {e["make"] for e in qualifying}
    excluded_makes = {e["make"]: e["n"] for e in excluded}

    assert qualifying_makes == {"bmw"}, qualifying
    assert excluded_makes == {"rolls-royce": 3}, excluded

    bmw_entry = next(e for e in qualifying if e["make"] == "bmw")
    assert bmw_entry["n"] == 20
    assert "mae" in bmw_entry and "within_10pct" in bmw_entry

    print("✓ Per-make breakdown min-rows cutoff test passed")


def main():
    """Run all evaluate.py validation tests."""
    print("\n=== modeling/evaluate.py Validation Tests ===\n")

    try:
        test_threshold_accuracy_known_values()
        test_per_make_breakdown_min_rows_cutoff()

        print("\n✓ All evaluate.py tests passed!")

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

#!/usr/bin/env python3
"""Validation tests for modeling/train.py's build_pipeline params handoff."""

from modeling.train import build_pipeline


def test_build_pipeline_applies_tuned_params():
    """tune.py's tuning_results.json stores model__-prefixed keys (since the
    search runs over the full pipeline) - build_pipeline must strip that
    prefix correctly when reconstructing a fresh estimator from saved params.
    """
    pipeline = build_pipeline("ridge", {"model__alpha": 5.0})
    assert pipeline.named_steps["model"].alpha == 5.0, "tuned alpha should be applied to the Ridge estimator"

    pipeline_default = build_pipeline("ridge")
    assert pipeline_default.named_steps["model"].alpha == 1.0, "no params should leave sklearn's default alpha"

    print("✓ build_pipeline tuned-params test passed")


def main():
    """Run all train.py validation tests."""
    print("\n=== modeling/train.py Validation Tests ===\n")

    try:
        test_build_pipeline_applies_tuned_params()

        print("\n✓ All train.py tests passed!")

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

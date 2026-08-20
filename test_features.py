#!/usr/bin/env python3
"""
Validation tests for the modeling/features.py parsing logic.
This script can be run to test parsing without live scraping or pandas/sklearn training.
"""

from modeling.features import (
    parse_mileage,
    parse_year,
    map_transmission,
    parse_state,
    derive_model,
)


def test_parse_mileage():
    """Test mileage string parsing."""
    assert parse_mileage("19,100 Miles") == 19100
    assert parse_mileage("60,800 Miles") == 60800
    assert parse_mileage("100 Miles") == 100
    assert parse_mileage(None) is None
    assert parse_mileage("") is None
    assert parse_mileage("Miles unknown") is None
    print("✓ Mileage parsing test passed")


def test_parse_year():
    """Test year extraction from title."""
    assert parse_year("2011 Audi R8 V10 Coupe") == 2011
    assert parse_year("1994 Dodge Viper RT/10") == 1994
    assert parse_year(None) is None
    assert parse_year("Audi R8 V10 Coupe") is None
    assert parse_year("1899 Some Ancient Car") is None  # out of sane bounds
    print("✓ Year parsing test passed")


def test_transmission_map():
    """Test transmission code mapping."""
    assert map_transmission(1) == "automatic"
    assert map_transmission(2) == "manual"
    assert map_transmission(99) == "unknown"
    assert map_transmission(None) == "unknown"
    print("✓ Transmission mapping test passed")


def test_parse_state():
    """Test US state extraction from location string."""
    assert parse_state("Gilbert, AZ 85297") == "AZ"
    assert parse_state("De Soto, KS 66018") == "KS"
    assert parse_state(None) is None
    assert parse_state("Somewhere with no state or zip") is None
    print("✓ State parsing test passed")


def test_derive_model():
    """Test model derivation, both with and without a known queried_model."""
    # queried_model present - use it directly
    assert derive_model("2011 Audi R8 V10 Coupe", "audi", "r8") == "r8"

    # make-only scrape - fall back to stripping year + make from title
    result = derive_model("2011 Audi R8 V10 Coupe", "audi", None)
    assert result == "R8 V10 Coupe", f"Unexpected fallback model: {result!r}"

    assert derive_model(None, "audi", None) is None
    print("✓ Model derivation test passed")


def main():
    """Run all feature-parsing validation tests."""
    print("\n=== modeling/features.py Validation Tests ===\n")

    try:
        test_parse_mileage()
        test_parse_year()
        test_transmission_map()
        test_parse_state()
        test_derive_model()

        print("\n✓ All feature-parsing tests passed!")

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

"""INV-01 .. INV-09 (pricing core), collected here so `make test-invariants` runs all 18."""

from tests.property.test_core_properties import (  # noqa: F401
    test_inv01_price_decreases_in_yield,
    test_inv02_round_trip,
    test_inv03_dirty_is_clean_plus_accrued,
    test_inv04_accrued_bounds,
    test_inv05_principal_sums_to_face,
    test_inv06_schedule_increasing_ends_at_maturity,
    test_inv07_year_fraction,
    test_inv08_macaulay_bounded_by_maturity,
    test_inv09_analytic_risk_matches_bumps,
)

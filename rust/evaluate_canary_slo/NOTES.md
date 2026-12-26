# Notes: evaluate_canary_slo

Pure-stdlib Rust port of `evaluate_canary_slo` that checks canary latency p95 and availability SLOs and returns a typed `PROMOTE` or `ROLLBACK` verdict with explicit error variants.

## Design decisions

1. `compute_uptime_4` uses checked `i64` scaling and integer remainder comparison so availability rounding matches Python's round-half-to-even `round(..., 4)` rule while returning `CanarySloError::Overflow` on extreme request counts.
2. Latency sorting uses `f64::total_cmp` after rejecting empty, negative, and non-finite inputs so sorting cannot panic on `NaN`.
3. `p95_ms` rounds the exact IEEE-754 float value via `format!("{value:.2}")` and parses it back, matching Python's `round(ordered[idx], 2)` on binary64 values like `12.345` (`12.35`) where multiplying by `100.0` loses precision.

## Interviewer questions

1. Q: Why use `f64::total_cmp` after validating finiteness?
   A: Rust floats do not implement `Ord`, and `partial_cmp().unwrap()` panics on `NaN`. Rejecting non-finite inputs and using `total_cmp` eliminates panic paths while preserving deterministic order.
2. Q: How does `compute_uptime_4` prevent silent integer overflow?
   A: It uses `checked_sub` and `checked_mul` for scaling by `1_000_000` and multiplying the remainder by `2`, converting any overflow into `CanarySloError::Overflow`.
3. Q: What happens when `p95_ms` equals `max_p95_ms` and `uptime_percent` equals `min_uptime_percent`?
   A: Both comparisons are strict breach checks (`p95 > max_p95_ms` and `uptime < min_uptime_percent`), so exact boundary matches return `PROMOTE` with empty `reasons`.

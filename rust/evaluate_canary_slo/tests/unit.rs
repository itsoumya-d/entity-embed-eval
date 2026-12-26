//! Unit tests for `evaluate_canary_slo` edge cases and error handling.
use evaluate_canary_slo::*;

#[test]
fn normal_healthy_service_promotes() {
    let verdict = evaluate_canary_slo(&[40.0, 60.0, 80.0, 120.0, 180.0], 1, 10_000, 99.9, 200.0)
        .expect("healthy verdict");
    assert_eq!(verdict.decision, "PROMOTE");
    assert_eq!(verdict.p95_ms, 180.0);
    assert_eq!(verdict.uptime_percent, 99.99);
    assert!(verdict.reasons.is_empty());
}

#[test]
fn empty_latencies_returns_error() {
    let err = evaluate_canary_slo(&[], 0, 100, 99.9, 200.0).expect_err("empty rejected");
    assert_eq!(err, CanarySloError::InvalidLatencies);
}

#[test]
fn invalid_counts_and_thresholds_return_errors() {
    assert_eq!(
        evaluate_canary_slo(&[10.0], 0, 0, 99.9, 200.0),
        Err(CanarySloError::InvalidCounts)
    );
    assert_eq!(
        evaluate_canary_slo(&[10.0], 101, 100, 99.9, 200.0),
        Err(CanarySloError::InvalidCounts)
    );
    assert_eq!(
        evaluate_canary_slo(&[10.0], 0, 100, f64::NAN, 200.0),
        Err(CanarySloError::InvalidThreshold)
    );
}

#[test]
fn negative_latency_rejected() {
    let err =
        evaluate_canary_slo(&[10.0, -0.5, 25.0], 0, 100, 99.9, 200.0).expect_err("neg rejected");
    assert_eq!(err, CanarySloError::InvalidLatencies);
}

#[test]
fn limit_exact_slo_boundaries_promote() {
    let verdict = evaluate_canary_slo(&[50.0, 100.0, 199.99, 200.0], 1, 1_000, 99.9, 200.0)
        .expect("exact boundary promotes");
    assert_eq!(verdict.decision, "PROMOTE");
    assert_eq!(verdict.p95_ms, 200.0);
    assert_eq!(verdict.uptime_percent, 99.9);
}

#[test]
fn order_independence_and_duplicate_latencies() {
    let a = evaluate_canary_slo(&[150.0, 10.0, 150.0, 10.0], 0, 400, 99.9, 150.0).expect("a");
    let b = evaluate_canary_slo(&[10.0, 150.0, 10.0, 150.0], 0, 400, 99.9, 150.0).expect("b");
    assert_eq!(a, b);
    assert_eq!(a.decision, "PROMOTE");
}

#[test]
fn overflow_checked_on_extreme_request_count() {
    let err = evaluate_canary_slo(&[10.0], 0, i64::MAX, 99.9, 200.0).expect_err("overflow");
    assert_eq!(err, CanarySloError::Overflow);
    assert!(!err.to_string().is_empty());
}

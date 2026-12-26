//! Evaluates canary rollout health against p95 latency and availability SLOs.
#![forbid(unsafe_code)]

use std::error::Error;
use std::fmt;

/// Release promotion or rollback decision derived from latency and uptime SLOs.
#[derive(Debug, Clone, PartialEq)]
pub struct CanaryVerdict {
    /// Rollout decision: `"PROMOTE"` or `"ROLLBACK"`.
    pub decision: String,
    /// Nearest-rank 95th percentile latency rounded to two decimal places.
    pub p95_ms: f64,
    /// Availability percentage rounded to four decimal places.
    pub uptime_percent: f64,
    /// SLO breach identifiers causing rollback, empty when promoted.
    pub reasons: Vec<String>,
}

/// Failure returned when canary SLO inputs are invalid or overflow checked arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CanarySloError {
    /// `latencies_ms` was empty or contained a negative or non-finite value.
    InvalidLatencies,
    /// Request or error counts were out of bounds (`total <= 0`, `error < 0`, or `error > total`).
    InvalidCounts,
    /// One of the SLO threshold arguments was not finite.
    InvalidThreshold,
    /// Checked `i64` arithmetic overflowed while computing availability.
    Overflow,
}

impl fmt::Display for CanarySloError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CanarySloError::InvalidLatencies => {
                write!(f, "latencies_ms must be non-empty and non-negative finite")
            }
            CanarySloError::InvalidCounts => {
                write!(f, "invalid request or error counts for SLO calculation")
            }
            CanarySloError::InvalidThreshold => write!(f, "SLO thresholds must be finite"),
            CanarySloError::Overflow => write!(f, "integer overflow while computing uptime"),
        }
    }
}

impl Error for CanarySloError {}

fn round_ties_even_2(value: f64) -> f64 {
    // Formatting the exact IEEE-754 value matches Python's round(x, 2) (e.g., 12.345 -> 12.35).
    format!("{value:.2}").parse::<f64>().unwrap_or(value)
}

fn compute_uptime_4(ok_requests: i64, total_requests: i64) -> Result<f64, CanarySloError> {
    let scaled = ok_requests
        .checked_mul(1_000_000)
        .ok_or(CanarySloError::Overflow)?;
    let mut quotient = scaled / total_requests;
    let remainder = scaled % total_requests;
    let twice_rem = remainder.checked_mul(2).ok_or(CanarySloError::Overflow)?;
    if twice_rem > total_requests || (twice_rem == total_requests && quotient % 2 != 0) {
        quotient = quotient.checked_add(1).ok_or(CanarySloError::Overflow)?;
    }
    Ok((quotient as f64) / 10_000.0)
}

/// Evaluates canary rollout health against availability and p95 latency SLOs.
pub fn evaluate_canary_slo(
    latencies_ms: &[f64],
    error_count: i64,
    total_requests: i64,
    min_uptime_percent: f64,
    max_p95_ms: f64,
) -> Result<CanaryVerdict, CanarySloError> {
    if latencies_ms.is_empty() || latencies_ms.iter().any(|x| !x.is_finite() || *x < 0.0) {
        return Err(CanarySloError::InvalidLatencies);
    }
    if total_requests <= 0 || error_count < 0 || error_count > total_requests {
        return Err(CanarySloError::InvalidCounts);
    }
    if !min_uptime_percent.is_finite() || !max_p95_ms.is_finite() {
        return Err(CanarySloError::InvalidThreshold);
    }

    let mut ordered = latencies_ms.to_vec();
    ordered.sort_by(f64::total_cmp);
    let rank = (0.95 * (ordered.len() as f64)).ceil() as isize;
    let idx = (rank - 1).max(0) as usize;
    let p95_ms = round_ties_even_2(ordered[idx]);

    let ok_requests = total_requests
        .checked_sub(error_count)
        .ok_or(CanarySloError::Overflow)?;
    let uptime_percent = compute_uptime_4(ok_requests, total_requests)?;

    let mut reasons = Vec::new();
    if p95_ms > max_p95_ms {
        reasons.push("p95_exceeded".to_string());
    }
    if uptime_percent < min_uptime_percent {
        reasons.push("uptime_below_slo".to_string());
    }

    let decision = if reasons.is_empty() {
        "PROMOTE".to_string()
    } else {
        "ROLLBACK".to_string()
    };

    Ok(CanaryVerdict {
        decision,
        p95_ms,
        uptime_percent,
        reasons,
    })
}

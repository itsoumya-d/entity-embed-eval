//! Parity: the crate must agree with the original `evaluate_canary_slo` on every case of `fixtures/evaluate_canary_slo.json`.
use serde_json::Value;

/// One case. `args` holds the arguments of the original function, in order.
/// An input that the crate refuses must give `Err`.
fn run_case(args: &[Value]) -> Result<Value, String> {
    let latencies = args
        .first()
        .and_then(Value::as_array)
        .ok_or_else(|| "missing latencies_ms".to_string())?
        .iter()
        .map(|v| {
            v.as_f64()
                .ok_or_else(|| "latency must be numeric".to_string())
        })
        .collect::<Result<Vec<f64>, String>>()?;
    let error_count = args
        .get(1)
        .and_then(Value::as_i64)
        .ok_or_else(|| "missing error_count".to_string())?;
    let total_requests = args
        .get(2)
        .and_then(Value::as_i64)
        .ok_or_else(|| "missing total_requests".to_string())?;
    let min_uptime = args.get(3).and_then(Value::as_f64).unwrap_or(99.9);
    let max_p95 = args.get(4).and_then(Value::as_f64).unwrap_or(200.0);

    let verdict = evaluate_canary_slo::evaluate_canary_slo(
        &latencies,
        error_count,
        total_requests,
        min_uptime,
        max_p95,
    )
    .map_err(|e| e.to_string())?;
    Ok(serde_json::json!({
        "decision": verdict.decision,
        "p95_ms": verdict.p95_ms,
        "uptime_percent": verdict.uptime_percent,
        "reasons": verdict.reasons,
    }))
}

fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            match (x.as_f64(), y.as_f64()) {
                (Some(x), Some(y)) => (x - y).abs() <= 1e-9 * x.abs().max(y.abs()).max(1.0),
                _ => false,
            }
        }
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| same(x, y))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

#[test]
fn parity_with_the_original_on_every_case() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../fixtures/evaluate_canary_slo.json"
    );
    let text = std::fs::read_to_string(path).expect("the fixtures file");
    let data: Value = serde_json::from_str(&text).expect("valid JSON");
    let cases = data["cases"].as_array().expect("a list of cases");
    assert!(cases.len() >= 10, "only {} cases", cases.len());
    for case in cases {
        let args = case["args"].as_array().expect("a list of arguments");
        match (run_case(args), case.get("expected")) {
            (Ok(got), Some(want)) => {
                assert!(same(&got, want), "{}: got {got}, want {want}", case["name"])
            }
            (Err(_), None) => {}
            (got, want) => panic!("{}: got {got:?}, want {want:?}", case["name"]),
        }
    }
}

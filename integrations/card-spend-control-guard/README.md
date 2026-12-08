# entity-embed-eval + card-spend-control-guard

Together, `entity-embed-eval` and `card-spend-control-guard` combine calibrated semantic finance-entity scoring with double-entry zero-sum card ledger checks via `BenchmarkRunner` (`baseline=5/12 -> gated=12/12`, `rows_in=12 = 7 out + 5 rejected`).

Run: `python3 integrations/card-spend-control-guard/example.py --guard-dir=/path/to/card-spend-control-guard`

Limits: invokes the compiled Java 17 CLI (`target/classes`) rather than embedding a JVM in-process; pytest injects a deterministic runner when a sibling Java build is absent.

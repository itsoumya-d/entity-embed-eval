# entity-embed-eval + endpoint-failover-guard

Together, `entity-embed-eval` and `endpoint-failover-guard` score RAG query-document pairs with calibrated semantic embeddings and gate retrieval routing on endpoint TLS, residency, and failover verification via `cmd/guard` (`baseline=7/10 -> gated=10/10`, `rows_in=10 = 5 out + 5 rejected`).

Run: `python3 integrations/endpoint-failover-guard/example.py --guard-dir=../endpoint-failover-guard` (and `pytest -v tests/test_endpoint_failover_guard_integration.py`).

Limits: invokes the sibling Go CLI (`go run ./cmd/guard`) against synthetic pack and eval fixtures rather than running live Kubernetes probes inside pytest.

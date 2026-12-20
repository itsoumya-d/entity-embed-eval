# entity-embed-eval + hiring-ops-sentinel

Together, `entity-embed-eval` and `hiring-ops-sentinel` pair calibrated entity-match similarity scoring with `hiring-ops-sentinel`'s CLI reading guard (`fresh`, `silent`, `late`, `garbage`) so stalled, late, or malformed match scores are quarantined before downstream intake.

Run: `python3 integrations/hiring-ops-sentinel/example.py --sentinel-dir ../hiring-ops-sentinel` (`pytest -v tests/test_hiring_ops_sentinel_integration.py`).

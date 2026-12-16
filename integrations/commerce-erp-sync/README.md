# Commerce ERP Sync Integration

Combines `entity-embed-eval` semantic creator/campaign scoring (`RepresentationEngine`) with `commerce-erp-sync` REST commission settlement (`GET /health`, `POST /api/v1/affiliate/sales`, `GET /api/v1/affiliate/creators/{creator_id}/summary`).

```bash
python3 integrations/commerce-erp-sync/example.py
pytest -v tests/test_commerce_erp_sync_integration.py
```

Measured on `tests/fixtures/commerce_erp_sync_cases.json` (`10` cases): status-only baseline (`min_similarity=0.0`) **`6 / 10` matched** -> semantic-gated settlement (`min_similarity=0.50`, `calibrated=True`) **`10 / 10` matched** (`qualified=5`, `rejected=5`, `settled_minor_total=62300`).

### Limits
- Calls `commerce-erp-sync` over its HTTP/JSON interface (or a local stdlib test server / injected requester) rather than duplicating commission/ERP state inside `entity-embed-eval`.

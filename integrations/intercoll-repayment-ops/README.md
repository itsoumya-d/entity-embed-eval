# intercoll-repayment-ops Integration

Combines `entity-embed-eval` character-trigram similarity resolution with `intercoll-repayment-ops`'s public HTTP API (`GET /health`, `GET /api/accounts`, `GET /api/audit`) to catch duplicate or typoed debtor names and flag active `BreathingSpace` / `FinancialHardship` governance holds before outreach.

## Run

```bash
python3 integrations/intercoll-repayment-ops/example.py
```

Measured on the 8-case fixture (`fixtures/eval_cases.json`): exact-name baseline matches **4/8**; the trigram + governance adapter matches **8/8**.

## Limits

- Calls only the public HTTP API of `intercoll-repayment-ops`; no domain logic is duplicated.
- Uses lightweight character trigrams rather than GPU neural embeddings; no auth headers or TLS client certs yet.

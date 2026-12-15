# entity-embed-eval + certiflow-ai

Together, `entity-embed-eval` and `certiflow-ai` combine calibrated semantic entity scoring with automated compliance verification over `certiflow-ai`'s HTTP interface (`POST /api/verify/compliance`), improving 12-case release accuracy from `5/12` (naive similarity-only) to `12/12` (`approved=5`, `rejected=7`).

Run: `python3 integrations/certiflow-ai/example.py` (or pass `--verify-url http://127.0.0.1:3000/api/verify/compliance` against a running `certiflow-ai` server).

Limits: interacts exclusively via `certiflow-ai`'s HTTP/JSON verification contract or an injected transport double; does not bundle `certiflow-ai`'s Next.js runtime in-process.

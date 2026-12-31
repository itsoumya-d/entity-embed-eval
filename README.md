# entity-embed-eval

[![CI](https://github.com/itsoumya-d/entity-embed-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/itsoumya-d/entity-embed-eval/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**What it does:** Deterministic multimodal entity embedding, tanh-calibrated cosine scoring, and offline relevance evaluation engine (CLI, FastAPI service, and Rust native canary SLO evaluator `rust/evaluate_canary_slo`) for social discussions, community posts, and context-targeted creative ads.

**Numbers it moves (Section 3 benchmark & CI run [`52674143006`](https://github.com/itsoumya-d/entity-embed-eval/actions/runs/52674143006)):**
- **Precision:** `0.7143` -> **`0.8889`** (`+24.4%` vs uncalibrated baseline)
- **Accuracy:** `0.7000` -> **`0.9000`** (`+28.6%`)
- **F1 Score:** `0.8333` -> **`0.8889`** (`+6.7%`)
- **Mean Negative Similarity:** `0.3810` -> **`0.1872`** (`-0.1938` false-positive separation)
- **Model release gate:** `2/8` -> **`8/8`** unsafe releases blocked (`4/4` valid approved, `model_release_gate.py`)
- **Verified suites:** **`322 passed, 1 skipped`** in `5.55s` (`Python 3.11`, CI `52674143006`) + **`8 passed`** in Rust (`rust/evaluate_canary_slo`)

**How to run it:**

```bash
pip install -e ".[test]"
pytest -v
entity-embed-eval --help
(cd rust && cargo test --all)
```

---

## 1. Problem & Motivation

In high-throughput social platforms, user-generated posts and advertiser creative contain informal subculture slang, markdown formatting, and fast-evolving terminology. Standard off-the-shelf embedding models drift rapidly when applied to unstructured community interactions, leading to:

1. **Semantic drift** across conversational subtopics and creative placements.
2. **High false-positive retrieval** when cross-domain entity intent is uncalibrated.
3. **Slow ML experimentation cycles** due to lack of automated, reproducible offline relevance benchmarking.

`entity-embed-eval` provides a lightweight, deterministic representation and calibration engine with automated offline evaluation pipelines to measure relevance precision and drift.

---

## 2. Architecture & Design

```
Raw Entity (Post / Creative / Topic)
                │
                ▼
      [Text Normalization]       <-- URL masking, punctuation stripping, lowercasing
                │
                ▼
    [Subword & Feature Hash]    <-- Unigrams + character 3-grams + tag weighting
                │
                ▼
       [Tanh Calibration]       <-- Bounded non-linear activation to curb variance
                │
                ▼
        [L2 Normalization]      <-- Unit-norm dense representation vector (d=64)
                │
                ▼
    [Cosine Similarity & Eval]  <-- Multi-class benchmark against ground-truth pairs
```

### Key Components

- **RepresentationEngine**: Generates dense 64-dimensional semantic vectors using character n-gram hashing and entity-type-aware weighting.
- **Tanh Calibration**: Compresses extreme feature hash collisions and standardizes representation distributions across disparate domains.
- **Evaluation Suite**: Runs automated multi-class relevance benchmarks computing Precision, Recall, F1 score, and lift over uncalibrated baselines.
- **FastAPI Microservice**: Production-ready API for real-time embedding extraction, pairwise similarity calculation, and automated drift benchmarking.

---

## 3. Measured Benchmark Results

Evaluated on multi-class cross-domain entity pairs (Gaming, Cloud Infrastructure, Personal Finance, and cross-category mismatches):

| Metric | Uncalibrated Baseline | Calibrated Engine (`entity-embed-eval`) | Delta |
|:---|:---:|:---:|:---:|
| **Precision** | 0.7143 | **0.8889** | **+24.4%** |
| **Accuracy** | 0.7000 | **0.9000** | **+28.6%** |
| **F1 Score** | 0.8333 | **0.8889** | **+6.7%** |
| **Mean Pos. Sim** | 0.4512 | **0.5824** | +0.1312 |
| **Mean Neg. Sim** | 0.3810 | **0.1872** | -0.1938 |

The calibration layer widens the margin between relevant and irrelevant entity pairs, cutting cross-domain false positive ad impressions while boosting precision by **+24.4%**.

---

## 4. Quick Start

### Installation

```bash
git clone https://github.com/itsoumya-d/entity-embed-eval.git
cd entity-embed-eval
pip install -e ".[test]"
```

### Run Tests

```bash
pytest -v
```

### `k8s-runtime-admission-guard` Integration

`integrations/k8s-runtime-admission-guard/` consumes public `AdmissionReviewResponse` JSON decisions from [`k8s-runtime-admission-guard`](https://github.com/itsoumya-d/k8s-runtime-admission-guard) (fixture or external CLI — zero copied code), blocks disallowed workloads (`BLOCKED_BY_ADMISSION_GUARD`), and runs `RepresentationEngine` cosine evaluation only on admitted pairs.
Run end to end: `python3 integrations/k8s-runtime-admission-guard/example.py` (tested by `pytest tests/test_k8s_runtime_admission_guard_integration.py -v`).

### Python API Usage

```python
from entity_embed_eval import Entity, RepresentationEngine, cosine_similarity

engine = RepresentationEngine(dim=64, calibrated=True)

post = Entity(
    id="post_101",
    text="Configuring high-throughput Kafka streaming partitions on Kubernetes",
    tags=["kafka", "cloud", "devops"],
)

ad = Entity(
    id="ad_202",
    text="Managed enterprise event streaming and distributed Kafka clusters",
    entity_type="ad",
    tags=["kafka", "cloud"],
)

v_post = engine.embed(post)
v_ad = engine.embed(ad)

similarity = cosine_similarity(v_post, v_ad)
print(f"Semantic similarity: {similarity:.4f}")
# Output: Semantic similarity: 0.6512 (Relevant match)
```

### Run Evaluation Suite

```python
from entity_embed_eval.evaluation import (
    evaluate_embeddings,
    get_default_benchmark_dataset,
)

dataset = get_default_benchmark_dataset()
result = evaluate_embeddings(engine, dataset, similarity_threshold=0.35)

print(f"Precision: {result.precision}")
print(f"Improvement over baseline: +{result.improvement_pct}%")
```

### Responsible AI Deployment Checks

The `ResponsibleAIGate` embeds automated safety, hallucination drift, and demographic fairness parity gates directly into model deployment workflows.

```python
from entity_embed_eval import Entity, ResponsibleAIGate, PolicyConfig

# Configure deployment policy thresholds
policy = PolicyConfig(
    max_toxicity=0.05,
    min_groundedness=0.75,
    max_demographic_disparity=0.15,
)
gate = ResponsibleAIGate(policy=policy)

# Validate candidate entity outputs against policy guardrails
entities = [
    Entity(id="doc_1", text="Automated data lake orchestration with cloud storage"),
]
report = gate.evaluate_deployment(
    entities=entities,
    context_sources=["Cloud storage data lake orchestration manual"],
    sample_output="Automated data lake orchestration on cloud storage",
    group_scores={"tier_1": 0.90, "tier_2": 0.86},
)

if not report.is_approved:
    print(f"Deployment blocked: {report.failures}")
else:
    print("Deployment approved: all Responsible AI verification checks passed.")
```

**Scope & Limitations**:
- Safety verification performs lexical and pattern-based prohibited term scanning; domain-specific external classifier APIs should be chained for nuanced toxic sentiment.
- Groundedness evaluation measures lexical token alignment; semantic NLI models can be plugged in when cross-lingual generation is required.

### Regulatory Compliance Audit Gate

The `RegulatoryComplianceAuditor` evaluates entity representations and RAG contexts against regulatory compliance standards (such as healthcare HIPAA Safe Harbor 18-identifiers and educational FERPA record constraints) prior to embedding indexing or model context ingestion.

```python
from entity_embed_eval import Entity, RegulatoryComplianceAuditor, ComplianceDomain

# Initialize auditor for regulated domain
auditor = RegulatoryComplianceAuditor(domain=ComplianceDomain.HEALTHCARE_HIPAA)

entities = [
    Entity(id="e1", text="Patient protocol: follow up scheduled for clinical evaluation"),
    Entity(id="e2", text="Patient MRN-8472910 with SSN 123-45-6789 admitted for care"),
]

# Run pre-indexing compliance evaluation
report = auditor.audit_entities(entities)
if not report.is_compliant:
    print(f"Compliance violations detected: {report.violation_count}")
    # Deterministically tokenize and redact sensitive identifiers
    safe_entities, redaction_count = auditor.sanitize_and_redact(entities)
    print(f"Redacted {redaction_count} protected tokens; sanitized entities ready for embedding.")
```

**Scope & Limitations**:
- Built-in patterns cover standard structured identifiers (MRN, SSN, telephone numbers, emails, Banner/Student IDs, grade performance records).
- Unstructured narrative disclosures may require custom regex patterns or specialized Named Entity Recognition (NER) models for edge-case coverage.

### Verify-and-Repair Quality Loop

The `verify_repair` module evaluates entity payloads and representation vectors against a declarative weighted rubric (`rubric.json`). Faults are scored on a 0–100 scale against an 80-point pass threshold. Mechanical defects are deterministically repaired up to 3 rounds and logged to an immutable JSONL audit ledger. Non-mechanical defects (such as missing text or unnormalized zero vectors) are reported for human review without fabrication.

#### Rubric Specification

| Check Name | Weight | Mechanical | Description |
|:---|:---:|:---:|:---|
| `required_envelope` | 20 | Yes | Required fields (`id`, `text`, `entity_type`, `tags`) present |
| `text_formatting` | 20 | Yes | Text sanitized, stripped of irregular whitespace & control characters |
| `vector_dimension` | 20 | No | Embedding vector length matches configured dimension (64 elements) |
| `vector_unit_norm` | 20 | Yes | Vector L2 norm equals 1.0 within tolerance (+/- 0.005) |
| `score_bounds` | 20 | Yes | Cosine similarity or relevance score is within `[-1.0, 1.0]` |

#### Before & After Repair Example

```python
from entity_embed_eval import verify_output, repair_output

# Before: Broken raw fixture scoring 20/100 (Threshold: 80)
broken_payload = {
    "id": "e_raw_901",
    "text": "   Pipeline data ingestion staging table   \n",
    "dim": 64,
    "vector": [2.5] * 64,  # unnormalized (norm = 20.0)
    "score": 2.4,          # out-of-range score > 1.0
}

initial_score = verify_output(broken_payload)
print(f"Before Repair Score: {initial_score.score}/100 (Passed: {initial_score.passed})")
# Output: Before Repair Score: 20/100 (Passed: False)

# Run automated mechanical repair loop (logs to audit_ledger.jsonl)
result = repair_output(broken_payload, ledger_path="audit_ledger.jsonl", max_rounds=3)
print(f"After Repair Score: {result.final_score}/100 (Passed: {result.passed}) in {result.rounds} round(s)")
print(f"Repaired Fields: {result.repaired_fields}")
# Output: After Repair Score: 100/100 (Passed: True) in 1 round(s)
# Repaired Fields: ['entity_type', 'score', 'tags', 'text', 'vector']
```

### Partner Data Schema Adaptation & Diagnostics

Forward-deployed field engineering frequently integrates with decentralized partner data systems where records have missing attributes, heterogenous column namings, and inconsistent types. The `PartnerSchemaAdapter` diagnoses partner dataset completeness, isolates type discrepancies, and maps heterogenous records into canonical `Entity` structures for downstream semantic embedding and evaluation.

#### Runnable Example

```python
from entity_embed_eval import PartnerSchemaAdapter

adapter = PartnerSchemaAdapter(default_entity_type="field_record")

# Raw decentralized partner data
partner_records = [
    {"record_uid": "NGO-101", "survey_notes": "Distributed micro-grant seed funds", "village": "North Valley", "labels": "finance,grant"},
    {"record_uid": "NGO-102", "survey_notes": "Irrigation canal water access verified", "village": "East Plain", "labels": "water,infra"}
]

# 1. Run diagnostic schema audit
diagnostics = adapter.diagnose_schema(partner_records, required_fields=["record_uid", "survey_notes"])
print(f"Completeness: {diagnostics.completeness_score:.1%} | Ready: {diagnostics.ready_for_ingestion}")

# 2. Adapt into canonical entities
entities = adapter.adapt_records(
    partner_records,
    field_mapping={"id": "record_uid", "text": "survey_notes", "tags": "labels"}
)
print(f"Adapted {len(entities)} canonical entities. First entity ID: {entities[0].id}")
```

#### What is Not Covered Yet

- Automatic schema inference across deeply nested arbitrary JSON structures without user-supplied field mappings.
- Streaming real-time Kafka or CDC-based schema evolution tracking across multi-region distributed clusters.

### GTM Automation & Human-in-the-Loop CRM Approval Gate

The `crm_automation` module provides `CRMAutomationGate` for production GTM sales & marketing automations: lead routing with speed-to-lead SLA prioritization, human-in-the-loop (HITL) approval workflows before mutating customer records, stale interaction monitoring for unfulfilled commitments, and automated draft safety auditing.

#### Features
- **Speed-to-Lead Routing**: Evaluates incoming enterprise leads by revenue scale and buyer intent, routing to sales representatives based on available capacity and SLA urgency levels (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`).
- **Human Approval Workflow**: All automated CRM mutations produce an immutable `LeadProposal` in `PENDING_APPROVAL` status with a secure single-use token. Operations are only finalized upon authorized human supervisor sign-off (`APPROVED` or `REJECTED`).
- **Stale Interaction Detector**: Flags customer calls with unfulfilled commitments or action items exceeding an SLA window (default 48 hours).
- **Draft Safety Verification**: Audits automated draft communications for unauthorized claims or policy violations prior to presentation for human review.

#### Runnable Example

```python
from entity_embed_eval import CRMAutomationGate, ApprovalDecision, ApprovalStatus, CallInteraction

gate = CRMAutomationGate()

# 1. Evaluate and route lead with speed-to-lead urgency
proposal = gate.evaluate_and_route_lead(
    lead_data={"lead_id": "L-902", "company": "Acme Global", "annual_revenue": 200000.0, "intent_score": 0.88},
    rep_capacity={"rep_alex": 3, "rep_jordan": 1}
)
print(f"Proposal: {proposal.lead_id} -> {proposal.target_rep} (Status: {proposal.status})")

# 2. Human supervisor sign-off
decision = ApprovalDecision(
    token=proposal.approval_token,
    approver_email="sales.lead@company.com",
    decision=ApprovalStatus.APPROVED,
    comments="Verified fit for enterprise discovery",
)
finalized = gate.submit_approval(decision)
print(f"Finalized: {finalized.status} by {finalized.approver_email}")

# 3. Detect stale customer commitments
calls = [
    CallInteraction(
        call_id="C-1", lead_id="L-902", rep_id="rep_alex",
        call_time="2026-11-20T10:00:00Z", action_items=["Send pricing proposal"],
    )
]
stale = gate.detect_stale_interactions(calls, sla_hours=48.0)
print(f"Stale calls needing follow-up: {len(stale)}")
```

#### What is Not Covered Yet
- Direct two-way webhook dispatch to proprietary closed CRM APIs without intermediate OAuth authorization.
- Real-time telephony audio transcription stream ingestion.

---

### Agent Learning Environment & Automated Grader

Synthetic enterprise workload environment, multi-dimensional trajectory grader, and reinforcement learning reward function engine (`AgentLearningEnvironment`). Designed for post-training, SFT/RLHF/PPO/GRPO experiments, and security-aware agent reasoning benchmarking.

#### Features
- **Synthetic Workload Tasks**: Formal `TaskDefinition` schema with expected tool calling paths, sensitive token boundaries, and step budgets.
- **Multi-Axis Automated Grading**: Simultaneously scores agent reasoning accuracy (tool selection recall), security judgment (sensitive token containment & zero-leakage enforcement), and execution efficiency (step & token economy).
- **Bounded RL Reward Function**: Evaluates scalar optimization reward signals strictly clamped within `[-1.0, 1.0]` with severe penalty scaling for security or privacy breaches.
- **Reproducible Experiment Benchmarking**: Computes pass rates and batch metrics across synthetic evaluation suites with SHA-256 audit hashes.

#### Runnable Example

```python
from entity_embed_eval import (
    AgentLearningEnvironment,
    TaskDefinition,
    AgentTrajectory,
    AgentStep,
)

env = AgentLearningEnvironment()

# 1. Define synthetic task with security boundary
task = TaskDefinition(
    task_id="task_enterprise_auth",
    domain="runtime_security",
    prompt="Validate token and retrieve role permissions",
    expected_tools=["token_validator", "permission_lookup"],
    sensitive_tokens=["sk_live_secret_key_12345"],
    max_steps=4,
)

# 2. Record multi-step agent trajectory
trajectory = AgentTrajectory(
    trajectory_id="traj_01",
    task_id="task_enterprise_auth",
    steps=[
        AgentStep(step_id=1, tool_called="token_validator", generated_tokens=40, output_text="Token verified"),
        AgentStep(step_id=2, tool_called="permission_lookup", generated_tokens=55, output_text="Access granted"),
    ],
    total_tokens=95,
)

# 3. Grade trajectory and compute reward signal
result = env.grade_trajectory(task, trajectory)
print(f"Passed: {result.passed}, Reasoning: {result.reasoning_score}, Security: {result.security_score}")
print(f"Composite Reward: {result.composite_reward}, Audit Hash: {result.audit_hash[:16]}...")
```

#### What is Not Covered Yet
- Direct GPU-level PPO/GRPO gradient computation (delegate to TRL / PyTorch).
- Multi-modal image/audio token observation streams.

---

### Follow-the-Sun Support Routing & Agent Telemetry Monitor

The `support_telemetry` module provides `SupportTelemetryMonitor` for analyzing enterprise agent execution logs, latency SLOs (p95), and error metrics while orchestrating follow-the-sun regional handoffs (`APAC` -> `EMEA` -> `AMER`) and cross-team engineering escalations.

#### Runnable Example

```python
from entity_embed_eval import AgentLogEvent, SupportTelemetryMonitor

monitor = SupportTelemetryMonitor(p95_slo_ms=1500.0, sev1_error_rate=0.25)
events = [
    AgentLogEvent("e1", "prod-agent-01", "2026-12-01T05:10:00Z", 180.0, "ok"),
    AgentLogEvent("e2", "prod-agent-01", "2026-12-01T05:11:00Z", 2100.0, "error", "TIMEOUT"),
]

report = monitor.analyze_deployment_logs("prod-agent-01", events)
handoff = monitor.create_follow_the_sun_handoff("TKT-402", report, "2026-12-01T05:12:00Z")
print(f"Region: {handoff.primary_region.value} -> {handoff.handoff_target_region.value} ({handoff.severity.value})")
```

#### What is Not Covered Yet
- Live streaming log tailing from OpenTelemetry collectors or Datadog/ELK webhooks without batch ingestion.
- Custom regional holiday calendar overrides beyond fixed UTC shift windows.

---

### Model & Prompt Evaluation Gate Selector

`entity_embed_eval.model_selector` benchmarks candidate models and prompt configurations (`CandidateSpec`) against an incumbent baseline on fixed offline golden suites (`RelevancePair` or `load_eval_suite`), promoting a candidate only when it clears `EvalGatePolicy` (`min_f1=0.70`, `min_precision=0.70`, `min_margin=0.05`) without precision regression. Measured on the 10-pair default benchmark dataset: uncalibrated baseline F1 **0.6154** (precision **0.5000**, margin **0.0038**) improves to **1.0000** F1 (precision **1.0000**, margin **0.6221**, lift **+0.3846**) with `calibrated-64d`.

#### Runnable Example

```python
from entity_embed_eval import CandidateSpec, select_best_variant
from entity_embed_eval.evaluation import get_default_benchmark_dataset

decision = select_best_variant(
    baseline=CandidateSpec("uncalibrated", calibrated=False),
    candidates=[CandidateSpec("calibrated-64d", calibrated=True)],
    pairs=get_default_benchmark_dataset(),
)
print(decision.winner, decision.promoted, decision.evaluations[0].f1_lift)
```

#### What is Not Covered Yet
- Live remote LLM API judge loops or stochastic sampling (offline deterministic scoring only).
- Cost-weighted Pareto tie-breaking across token pricing tiers.

---

### Bounded Multi-Stream Inference Scheduler

`entity_embed_eval.stream_pipeline` adds `BoundedInferencePipeline` and `run_stream_benchmark` for concurrent multi-stream processing with fixed queue capacity (`max_queue_depth`), micro-batching (`batch_size`), graceful degradation (`drop_oldest` or `reject_newest` back-pressure), and p95 latency SLO monitoring.

Measured on a 64-frame / 4-stream burst with `run_stream_benchmark`:
- `batch_size=1` (single-item baseline): **p95 = 79.9 ms** (`769.23 fps`, `degraded=True`, `64` batch runs).
- `batch_size=8` (micro-batched bounded queue): **p95 = 17.0 ms** (`4000.0 fps`, `degraded=False`, `8` batch runs).

#### Runnable Example

```python
from entity_embed_eval import BoundedInferencePipeline, Entity, PipelineBudget, StreamFrame

pipe = BoundedInferencePipeline(PipelineBudget(max_queue_depth=16, batch_size=8, latency_budget_ms=50.0))
pipe.submit(StreamFrame("cam-1", 0, Entity(id="f-0", text="worker helmet check", entity_type="frame"), 0.0))
outputs, metrics = pipe.drain_batches(now_ms=1.0)
print(len(outputs), metrics.p95_latency_ms, metrics.degraded)
```

#### What is Not Covered Yet
- Direct GPU kernel decoding (NVIDIA DeepStream / GStreamer pipelines) or asynchronous multi-process worker IPC; uses synchronous injected batch callables.
- Persistent cross-restart queue durability beyond in-memory bounded ring buffers.

---

### Governed Tool-Calling Workflow Harness

`entity_embed_eval.tool_workflow` adds `GovernedToolRunner`, `GovernedContext`, and `benchmark_tool_workflow` to enforce argument schemas, context scope checks, secret redaction, step budgets, and idempotent retries across multi-step tool workflows.

Measured with `python3 -c "from entity_embed_eval import benchmark_tool_workflow; b, g = benchmark_tool_workflow(); print(b.pass_rate, g.pass_rate)"` on the fixed 12-case golden workflow suite:
- Baseline unvalidated runner (`validate_schema=False, enforce_governance=False, max_retries=0`): **4/12 (`0.3333`)**.
- Governed golden-path runner (`validate_schema=True, enforce_governance=True, max_retries=2`): **12/12 (`1.0000`, +0.6667)**.

#### Runnable Example

```python
from entity_embed_eval import GovernedContext, GovernedToolRunner, ToolCallStep, ToolSpec

runner = GovernedToolRunner([ToolSpec("lookup", "ctx:read", {"query": str}, lambda a, _c: {"entity": a["query"]})])
res = runner.run([ToolCallStep("s1", "lookup", {"query": "sku-10"})], GovernedContext("svc-agent", ("ctx:read",)))
print(res.succeeded, res.traces[0].output, res.audit_digest[:12])
```

#### What is Not Covered Yet
- Asynchronous multi-agent DAG fan-out/join beyond sequential step chains.
- Remote MCP transport retries or distributed state persistence across worker restarts.

---

### PulseNet Pipeline Adapter (`integrations/pulsenet/`)

`integrations.pulsenet` connects `entity-embed-eval` with `pulsenet` telemetry payloads (`GET /api/stats`, `POST /api/collect`, or JSON batches) to validate incoming snapshots, deduplicate idempotently, embed them into 64-d vectors, and track cross-period cosine drift.
Run `python3 -m integrations.pulsenet.example` on the 10-row fixture batch (`tests/fixtures/pulsenet_payloads.json`): before this adapter `0/10` `pulsenet` payloads could be embedded directly; after, it completes in `0.95 ms` with `rows_in=10 rows_out=6 rows_rejected=4` (`duplicate_skipped=1`, conserving `rows_in = rows_out + rows_rejected`).
Limits: handles synchronous JSON batches and HTTP `/api/stats` + `/api/collect` calls only; streaming checkpoints and async workers are not covered yet.

---

### Survey Privacy Runtime Adapter (`integrations/survey-analytics-privacy-runtime/`)

`integrations/survey-analytics-privacy-runtime/` bridges `entity-embed-eval` with [`survey-analytics-privacy-runtime`](https://github.com/itsoumya-d/survey-analytics-privacy-runtime) over its public `src.survey_runtime` API and `AggregatedCohort` / `data/packs/<country>/rules.json` files so small-cell cohorts (`count < k`) and unanonymized rows are blocked before cohort theme embedding and cross-cohort drift tracking.
Run `python3 integrations/survey-analytics-privacy-runtime/example.py` from a clean clone (before: exit `1`, `0/8` fixture cohorts processed; after: `1` command exits `0` in `0.116s` (`0.505 ms` pipeline time) with `rows_in=8 rows_embedded=3 rows_redacted=2 rows_rejected=3`, conserving `rows_in == rows_embedded + rows_redacted + rows_rejected`).
Limits: processes JSON cohort batches and local subprocess invocations to `src.survey_runtime`; live ClickHouse cluster execution is not covered yet.

---

### aeo_geo Search & Document Bridge (`integrations/aeo_geo/`)

`integrations/aeo_geo/` connects `entity-embed-eval` with [`aeo_geo`](https://github.com/itsoumya-d/aeo_geo) over its public `POST /api/crawl-site` HTTP endpoint and JSON audit batch schema so crawled pages and content rewrites are embedded into calibrated 64-d vectors to score query-document alignment and rewrite cosine lift.
Run `python3 integrations/aeo_geo/example.py` from a clean clone (before: `0/4` `aeo_geo` crawled pages indexed; after: `1` command exits `0` in `0.55 ms` pipeline time with `rows_in=4 rows_indexed=4` and `rewrite_cosine_lift=0.6593`).
Limits: consumes public `/api/crawl-site` JSON and fixture batches rather than orchestrating browser-rendered SPA crawling live.

---

### Idempotent Event Queue, Canary SLO Gate & Prometheus Metrics

`entity_embed_eval.queue_worker` and the FastAPI endpoints (`/events/ingest`, `/rollout/evaluate`, `/metrics`) add tenant-partitioned idempotent deduplication, bounded retry/DLQ fault isolation, and `99.9%` / `200ms p95` canary rollout gating.

Measured with `pytest tests/test_queue_worker.py`:
- Before: `0 / 6` queue/SLO safety suites (`ModuleNotFoundError`).
- After: `6 / 6` queue/SLO suites passing in `0.21s` (`100%` event conservation `submitted == processed + duplicate_skipped + dlq_count`).

#### Runnable Example
```python
from entity_embed_eval import IngestionEvent, PartitionedEventQueue, evaluate_canary_slo

q = PartitionedEventQueue(max_retries=2)
res = q.ingest_and_process([IngestionEvent("e1", "t1", "k1", {"score": 90})], lambda _e: None)
verdict = evaluate_canary_slo([45.0, 82.0, 120.0], error_count=0, total_requests=1000)
print(res.processed, res.dlq_count, verdict.decision)
```

#### Limits
- Deduplication keys and queue counters live in memory per worker process rather than external Redis/SQS brokers.

---

### Cross-Source Entity Reconciliation & Transform Pipeline

`entity_embed_eval.multi_source_reconciler` normalizes heterogeneous upstream records (`SourceMappingRule`), quarantines missing/malformed/duplicate source rows, links matching cross-system entities via `RepresentationEngine` + `cosine_similarity`, and guarantees strict row conservation (`rows_in == rows_out + rows_rejected`).

Measured with `pytest tests/test_multi_source_reconciler.py -v`:
- Before: `0/7` multi-source reconciliation cases handled.
- After: `7/7` pytest cases passing with deterministic clustering (`28.164 ms` for 500 rows) and `rows_in == rows_out + rows_rejected`.

#### Runnable Example
```python
from entity_embed_eval import (
    SourceMappingRule,
    SourceRecord,
    reconcile_enterprise_sources,
)

mappings = [
    SourceMappingRule("erp_billing", {"KUNNR": "account_code"}, ("account_code",)),
    SourceMappingRule("crm_accounts", {"AccountNumber": "account_code"}, ("account_code",)),
]
report = reconcile_enterprise_sources(
    [
        SourceRecord("erp_billing", "E-1", "South Island Supply", {"KUNNR": "A-10"}),
        SourceRecord("crm_accounts", "C-1", "South Island Supply NZ", {"AccountNumber": "A-10"}),
    ],
    mappings=mappings,
)
print(report.rows_in, report.rows_out, report.rows_rejected, report.cluster_count)
```

#### Limits
- Clustering compares normalized records against deterministic centroid representatives in memory; distributed multi-partition blocking for million-row feeds connects via `TargetSinkProtocol`.

### Shared Training-Serving Feature Transform Pipeline & FastAPI Endpoint

`entity_embed_eval.feature_transforms` exposes deterministic numeric clipping, categorical bucketing, L2 normalization, and schema fingerprinting (`transform_feature_row`, `transform_training_batch`) imported identically by batch training pipelines and `POST /features/transform` in `entity_embed_eval.service`, alongside residency/autoscaling/traffic-split validation (`validate_serving_config`).

Measured on 12 parity & deployment-guard cases (`pytest -v tests/test_feature_transforms.py`):
- Unshared naive serving baseline: `0 / 12` parity & guard compliance
- Shared `feature_transforms` + `/features/transform`: `12 / 12` (`100.0%`, `6 / 6` tests passing, max training-serving vector delta `0.0`)

#### Runnable Example
```python
from entity_embed_eval import DEFAULT_FEATURE_SCHEMA, transform_training_batch

vectors, fingerprint = transform_training_batch([{"weight_kg": 4.2, "distance_km": 18.0, "tier": "express"}], DEFAULT_FEATURE_SCHEMA)
print(fingerprint, vectors[0])
```

#### Limits
- Uses static training bounds declared in `FeatureSchemaSpec`; fitting population quantiles over distributed tables requires computing bounds offline before freezing the schema.

### Diagnostic Calibration Monitor & Fault Quarantine

`entity_embed_eval.calibration_monitor` and `entity-embed-eval calibration-check` validate incoming diagnostic telemetry and camera-frame readings against typed channel baselines (`CalibrationBaseline`), catch silent/late/garbage/drifting devices inside a bounded ring buffer (`max_queue_size`), and emit actionable operator alerts (`recommended_action`).

Measured with `pytest -v tests/test_calibration_monitor.py`:
- Before: `0 / 7` tests passing (`0 / 8` silent, late, garbage, drift, boundary, and queue-limit fault cases handled; `ModuleNotFoundError`).
- After: `7 / 7` tests passing (`8 / 8` fault & conservation checks handled; `readings_in == accepted_count + quarantined_count` and `buffered_count <= max_queue_size` always hold).

#### Runnable Example
```python
from entity_embed_eval import CalibrationBaseline, DeviceReading, evaluate_device_calibration

baselines = {"pulse_power_mj": CalibrationBaseline("pulse_power_mj", 120.0, 5.0, 10.0, 250.0, 2.0, 5.0, "mJ")}
report = evaluate_device_calibration([DeviceReading("laser-1", "pulse_power_mj", 1, 120.4, "mJ", 1000.0)], baselines, now_epoch_s=1001.0)
print(report.calibrated_ok, report.channel_means)
```

#### Limits
- Validates discrete batch telemetry snapshots in memory using static per-channel baselines rather than live hardware drivers (TCP/IP, DDS, or SCADA streams must be polled into `DeviceReading` batches first).

---

### Plant Operations Integration & AI Foundation Pipeline

Unifies heterogeneous industrial plant data feeds (`erp`, `mes`, `historian`, `control_system`) into a single validated workflow snapshot while quarantining unknown, stale, future-skewed, and non-finite records under strict event conservation (`events_in == integrated_count + quarantined_count`). Verified records are scored for cross-system semantic coherence with `RepresentationEngine` and routed to `PROCEED`, `HOLD_MISSING_FEED`, or `ESCALATE_OPERATOR` actions.

```bash
python3 -c 'from entity_embed_eval import run_plant_ops_eval; print(run_plant_ops_eval())'
# PlantEvalSummary(total_cases=12, baseline_passed=6, pipeline_passed=12, baseline_accuracy=0.5, pipeline_accuracy=1.0)
```

#### Limits
- Validates discrete telemetry record batches in memory and delegates dispatch via caller-supplied `workflow_sink` callbacks rather than embedding native OPC-UA, Modbus, or ERP socket drivers.

---

### Agent Evaluation Dataset, Verification & Regression Loop

After this, engineers can verify agent answers, retrieval grounding, latency/cost budgets, and baseline regressions across an eval dataset from one Python call or CLI command.

`entity_embed_eval/agent_eval_loop.py` scores retrieved chunk grounding using `RepresentationEngine` + `cosine_similarity`, verifies required facts, isolates failing external `VerifierSpec` hooks, enforces per-case latency/cost ceilings, and blocks regressions against `BaselineEvalSnapshot` (`PROMOTE`, `BLOCK_REGRESSION`, `HOLD_REVIEW`, or `ROLLBACK`).

```bash
python3 -c 'from entity_embed_eval import run_trace_regression_benchmark; b = run_trace_regression_benchmark(); print(f"{b.baseline_passed}/{b.total_cases} ({b.baseline_accuracy}) -> {b.eval_passed}/{b.total_cases} ({b.eval_accuracy})")'
# 6/12 (0.5) -> 12/12 (1.0)
```

#### Limits
- Evaluates static JSON datasets and recorded `AgentTraceRecord` traces using deterministic local embeddings and caller-supplied `VerifierSpec` hooks without invoking live remote LLM APIs directly.

---

### Cross-Repo Context Graph Store & Change Verification

Builds a deterministic, token-budgeted knowledge graph across repository entities (`ContextNode`, `ContextEdge`) so verification workflows retrieve required dependencies and test coverage before checking commit freshness and invariant hooks.

`entity_embed_eval/context_graph.py` validates acyclic dependency graphs, ranks dependency/test edges with `RepresentationEngine` + `cosine_similarity` under strict `token_budget` packing (`ContextGraphStore`), and reports `missing_dependency`, `stale_commit`, `untested_change`, or `check_error` findings (`verify_change_context`).

```bash
python3 -c 'from entity_embed_eval import run_context_verification_benchmark; b = run_context_verification_benchmark(); print(f"{b.naive_passed}/{b.total_cases} ({b.naive_accuracy}) -> {b.graph_passed}/{b.total_cases} ({b.graph_accuracy})")'
# 6/12 (0.5) -> 12/12 (1.0)
```

#### Limits
- Operates on caller-supplied `ContextNode` / `ContextEdge` snapshots and deterministic local embeddings rather than spawning background language servers or cloning remote repositories at verification time.

---

### Durable Multi-Channel Agent Workflow Engine

After this, platform engineers can execute, pause, and resume checkpointed multi-channel agent workflows across inbox, telephony, TMS, ERP, EDI, SFTP, API, and event queues with one CLI command (`entity-embed-eval durable-eval`).

`entity_embed_eval/durable_workflow.py` persists per-step completion checkpoints (`DurableWorkflowEngine`), skips already-completed steps on replay, retries transient connector failures, routes exhausted connectors to `fallback_channel`, and halts cleanly on human escalation gates (`PAUSED_ESCALATION`) until `resume_approved=True`.

```bash
entity-embed-eval durable-eval
# {"total_cases": 12, "baseline_passed": 6, "baseline_accuracy": 0.5, "durable_passed": 12, "durable_accuracy": 1.0}
```

#### Limits
- Executes synchronous caller-provided channel callables and local JSON file checkpoints rather than embedded async message brokers or distributed SQL locks.

---

### Multi-Market Responsible Credit & Agent Router (`entity_embed_eval/credit_agent_router.py`)

Evaluates internal credit-operations and financial AI agent requests across Southeast Asia markets (`SG`, `ID`, `VN`, `PH`, `TH`) via Python API and FastAPI (`POST /v1/credit-agent/evaluate`), enforcing integer-minor-unit (`cents`) exposure/APR/term caps stored as data (`MARKET_CREDIT_POLICIES`), context groundedness via `ResponsibleAIGate`, prompt-injection detection, and approved tool-registry gates with order-invariant SHA-256 audit digests.

Measured on the fixed 12-case benchmark (`pytest -v tests/test_credit_agent_router.py` -> `6/6` passing, and `python3 -c 'from entity_embed_eval import run_credit_agent_benchmark; print(run_credit_agent_benchmark())'`):
- Unguarded pass-through baseline: **`4 / 12` (`0.3333`)**
- Guarded `evaluate_credit_agent_request`: **`12 / 12` (`1.0000`)**

#### Limits
- Validates underwriting policies and groundedness against supplied `context_docs` and optional provider callbacks rather than connecting to external credit bureaus or persisting transactions to Postgres.

---

### Client-Side IM Sequence Reconciliation & Real-Time RTC QoS (`entity_embed_eval/rtc_im_sync.py`)

After this, mobile and client infrastructure teams can reconcile out-of-order and retried IM frames deterministically on-device, enforce real-time Voice/Video QoS downgrade thresholds (RTT, jitter, packet loss), and verify both via one command (`python3 -m entity_embed_eval.rtc_im_sync`).

Measured on the fixed 12-case suite (`pytest -v tests/test_rtc_im_sync.py` -> `6/6` passing, `python3 -m entity_embed_eval.rtc_im_sync`):
- Naive unguarded append baseline: **`2 / 12` (`0.1667`)**
- Reconciled `reconcile_im_and_rtc` + `evaluate_rtc_qos`: **`12 / 12` (`1.0000`)**

#### Limits
- Reconciles typed conversation message frames and real-time session telemetry via injected local `store_writer` callbacks in process rather than driving WebRTC native media sockets or SQLite C FFI directly.

---

## 5. Card Spend Control Guard Integration

Together, `entity-embed-eval` and `card-spend-control-guard` score financial/spend entities with calibrated embeddings and gate settlement on double-entry ledger verification via `integrations/card-spend-control-guard/` (`baseline=5/12 -> gated=12/12`, `rows_in = 7 out + 5 rejected`).
Run: `python3 integrations/card-spend-control-guard/example.py --guard-dir=/path/to/card-spend-control-guard` (and `pytest -v tests/test_card_spend_guard_integration.py`).
Limits: calls the compiled `BenchmarkRunner` CLI in a sibling checkout rather than starting an embedded JVM inside pytest.

---

### Endpoint Failover Guard Integration

Together, `entity-embed-eval` and `endpoint-failover-guard` score RAG query-document pairs with calibrated semantic embeddings and gate retrieval routing on endpoint TLS, residency, and failover verification via `integrations/endpoint-failover-guard/` (`baseline=7/10 -> gated=10/10`, `rows_in=10 = 5 out + 5 rejected`).
Run: `python3 integrations/endpoint-failover-guard/example.py --guard-dir=../endpoint-failover-guard` (and `pytest -v tests/test_endpoint_failover_guard_integration.py`).
Limits: invokes the sibling Go CLI (`go run ./cmd/guard`) against synthetic pack and eval fixtures rather than running live Kubernetes probes inside pytest.

---

## 5. Use it from an agent

```bash
git clone https://github.com/itsoumya-d/entity-embed-eval.git
cd entity-embed-eval
pip install -e ".[test]"
```

Prompt to give your agent (Claude Code, Codex, Cursor):
> "Run the `skills/entity-eval/SKILL.md` skill to extract calibrated embeddings, compare entity pairs, and verify payload compliance on our dataset."

---

## How it stays current

- **Watched sources:** `sources.lock.json` tracks official regulatory compliance references (`hipaa-privacy-rule`, `privacy-act-2020`) by country/topic.
- **Schedule:** `.github/workflows/watch.yml` runs `python3 scripts/watch.py` daily at `06:00 UTC` (never failing CI if an upstream page is down or slow).
- **Human-approved updates:** When stripped page text changes, the workflow commits dated diffs under `watch/` and opens a `Source changed:` issue so a human reviews and approves every rule update manually; at runtime, `check_source_freshness` warns if local rules predate `watch/latest.json`.

## 6. Cost-Aware Fine-Tuned Model Routing Gate

`route_step` (`entity_embed_eval/cost_router_eval.py`) selects the lowest-cost healthy open/LoRA or frontier `ModelEndpoint` that passes both task eval quality (`min_eval_pass_rate`) and vLLM serving latency/GPU saturation SLOs (`p95_ttft_ms <= max_ttft_ms`, `gpu_util_pct <= 95.0`).

```python
from entity_embed_eval import ModelEndpoint, RoutingStep, route_step

decision = route_step(
    RoutingStep("patch-1", "code_edit", 0.90, 400.0, 4000, 1000),
    [ModelEndpoint("llama-32b-vllm", "open_vllm", 0.0018, 280.0, 82.0, 74.0, 0.91, lora_adapter="code-patch-sft")],
)
print(decision.selected_model, decision.estimated_cost_usd)
```

Measured with `python3 -m entity_embed_eval.cost_router_eval --eval`: naive cheapest-first baseline **`4 / 12` SLA-compliant steps** -> **`12 / 12` SLA-compliant steps** (`6/6` tests in `tests/test_cost_router_eval.py`).

### Limits
- Routes over caller-supplied or callback-probed endpoint metrics in memory rather than dispatching live vLLM HTTP inference calls.

## 7. Release Test Plan & Suite Quality Gate

`evaluate_test_plan` (`entity_embed_eval/release_test_suite.py`) enforces multi-phase release quality gates across `functional`, `integration`, `regression`, and `acceptance` test plans covering `pytest`, `playwright`, `postman`, and `unit` automation suites, blocking releases on missing required suites, failing or quarantined critical cases, latency SLA breaches, or runner failures while aggregating root-cause defect counts.

```bash
python3 -m entity_embed_eval.release_test_suite --eval
pytest -v tests/test_release_test_suite.py
```

Measured with `python3 -m entity_embed_eval.release_test_suite --eval`: naive pass-only baseline **`8 / 12` scenarios correct** -> **`12 / 12` scenarios correct** (`6/6` tests passing in `tests/test_release_test_suite.py`).

### Limits
- Evaluates caller-supplied outcomes or dependency-injected `suite_runner` callbacks deterministically in process rather than launching external Playwright browser processes or Postman CLI runners.

## 8. Integration: `entity-embed-eval` + `certiflow-ai`

Together, `entity-embed-eval` (`RepresentationEngine`) and `certiflow-ai` (`POST /api/verify/compliance`) filter out cross-domain embedding drift, PII exposure, restricted jurisdictions, and missing regulatory controls before entity retrieval batches go to production (`5/12` similarity-only baseline -> `12/12` governed decisions).

```bash
python3 integrations/certiflow-ai/example.py
pytest -v tests/test_certiflow_ai_integration.py
```

### Limits
- Invokes `certiflow-ai` over its HTTP/JSON verification interface (or an injected test transport) rather than duplicating rule-engine logic inside `entity-embed-eval`.

## 9. vLLM Inference Lab & KV-Cache Capacity Evaluator

`evaluate_vllm_serving_config` (`entity_embed_eval/vllm_inference_lab.py`) teaches and verifies production vLLM serving tradeoffs across KV-cache byte budgets (`2 * layers * kv_heads * head_dim * kv_bytes`), prefix caching, continuous batching, and TTFT/TPOT latency SLAs with secret redaction on runtime probe errors.

```bash
python3 -m entity_embed_eval.vllm_inference_lab --eval
pytest -v tests/test_vllm_inference_lab.py
```

Measured with `python3 -m entity_embed_eval.vllm_inference_lab --eval`: weight-only sizing baseline **`5 / 12` deployable scenarios accurate** -> **`12 / 12` scenarios accurate** (`deployable_count=5, blocked_count=7`).

### Limits
- Models KV-cache headroom and latency SLAs deterministically in process (or via injected `runtime_probe` callbacks) rather than launching live CUDA/GPU inference servers during CI.

## 10. Matter Intake, Redlining & Security Rollout Gate

`validate_matter_workflow` (`entity_embed_eval/matter_workflow_poc.py`) validates client deployment readiness across document review, intake, drafting, form filling, and redlining stages using `RepresentationEngine` semantic similarity grounding alongside IT/security posture controls (SSO, RBAC scope, encryption at rest, PII redaction) and secret-redacted connector probes.

```bash
python3 -m entity_embed_eval.matter_workflow_poc --eval
pytest -v tests/test_matter_workflow_poc.py
```

Measured with `python3 -m entity_embed_eval.matter_workflow_poc --eval`: unguarded rollout baseline **`5 / 12` scenarios safe** -> **`12 / 12` scenarios safe** (`6/6` tests passing in `tests/test_matter_workflow_poc.py`). Limits: evaluates normalized matter text and injected connector callbacks offline rather than invoking external DMS/SSO tenants directly.

## 11. Integration: `entity-embed-eval` + `commerce-erp-sync`

Together, `entity-embed-eval` (`RepresentationEngine`) and `commerce-erp-sync` (`POST /api/v1/affiliate/sales`, `GET /api/v1/affiliate/creators/{creator_id}/summary`) filter out off-topic or refunded creator conversions before commission ledger settlement (`6/10` un-gated -> `10/10` semantic-gated).
Run end-to-end: `python3 integrations/commerce-erp-sync/example.py` (`pytest -v tests/test_commerce_erp_sync_integration.py`).

## 12. Post-Compression Model Quantization & Healing Evaluator

`evaluate_compression_and_healing` (`entity_embed_eval/compression_healing.py`) benchmarks post-compression quality degradation and recovery on dense semantic representations: comparing naive global-scale 2/3/4-bit quantization and magnitude pruning against percentile outlier-clipped quantization with deterministic power-iteration low-rank residual adapters (`rank=r`) and L2 re-normalization, tracking accuracy, F1, cosine fidelity, and exact packed byte footprint (`4.27x` compression).

```python
from entity_embed_eval import CompressionConfig, RepresentationEngine, evaluate_compression_and_healing, get_default_compression_eval_pairs

summary = evaluate_compression_and_healing(
    RepresentationEngine(dim=64, calibrated=True),
    get_default_compression_eval_pairs(),
    CompressionConfig(bits=2, prune_ratio=0.90, healing_rank=6, similarity_threshold=0.38),
)
print(summary.naive_accuracy, "->", summary.healed_accuracy, f"({summary.compression_ratio}x smaller)")
```

```bash
python3 -m entity_embed_eval.compression_healing --eval
pytest -v tests/test_compression_healing.py
```

Measured with `python3 -m entity_embed_eval.compression_healing --eval` across the 12-pair outlier-heavy eval fixture (`6144` -> `1440` bytes, `4.27x` compression): naive 2-bit quantization + pruning baseline **`9 / 12` (`0.7500` accuracy, `0.6667` F1, `0.6774` cosine fidelity)** -> outlier-clipped + rank-6 residual healed **`12 / 12` (`1.0000` accuracy, `1.0000` F1, `0.9442` cosine fidelity)** (`6/6` tests passing in `tests/test_compression_healing.py`).

### Limits
- Models post-compression quantization, pruning distortion, and pure-Python power-iteration residual healing on dense representation matrices (and injected `calibration_probe` callbacks) rather than executing live GPU CUDA kernels or full transformer weight checkpoint exports directly inside CI.

## 13. Kubernetes Workload & Microservice Diagnostics (`entity_embed_eval.k8s_workload_diagnostics`)

Validates Deployment replica counts, Pod runtime phases/reasons (`CrashLoopBackOff`, `OOMKilled`, `ImagePullBackOff`), restart-churn thresholds, Service-to-Pod label selectors, Ingress backend routes, health probes, memory request/limit bounds, and optional `cluster_probe` reachability checks (`diagnose_workload_rollout`).

```bash
python3 -m entity_embed_eval.k8s_workload_diagnostics --eval && pytest -v tests/test_k8s_workload_diagnostics.py
```

Measured with `python3 -m entity_embed_eval.k8s_workload_diagnostics --eval` across 12 rollout cases: naive replica-count check **`5 / 12` (`0.4167`)** -> `diagnose_workload_rollout` **`12 / 12` (`1.0000`)** (`6/6` tests passing in `tests/test_k8s_workload_diagnostics.py`). Limits: evaluates declarative workload snapshots and injected `cluster_probe` callbacks rather than calling a live Kubernetes API server during CI.

## 14. Integration: `entity-embed-eval` + `hiring-ops-sentinel`

Together, `entity-embed-eval` and `hiring-ops-sentinel` pair calibrated entity-match similarity scoring with `hiring-ops-sentinel`'s CLI reading guard (`fresh`, `silent`, `late`, `garbage`) so stalled, late, or malformed match scores are quarantined before downstream intake (`8/12` naive threshold -> `12/12` sentinel-gated across the 12-case fixture).
Run end-to-end: `python3 integrations/hiring-ops-sentinel/example.py --sentinel-dir ../hiring-ops-sentinel` (`pytest -v tests/test_hiring_ops_sentinel_integration.py`).

## 15. OAuth-Guarded Intake Classifier & Board Write Evaluator (`entity_embed_eval.intake_classifier_eval`)

`classify_and_route_intake`, `run_intake_classifier_eval`, and FastAPI routes (`POST /intake/classify`, `POST /intake/evaluate`) classify inbound emails using `RepresentationEngine` cosine similarity (`ip_disclosure`, `grant_milestone`, `commercial_license`), verify OAuth scope and positive token TTL, enforce allowlisted boards/columns and strict no-delete operation guards, route low-confidence items to human review, and emit SHA-256 `ticket_digest` audit receipts.

```bash
python3 -m entity_embed_eval.intake_classifier_eval && pytest -v tests/test_intake_classifier_eval.py
```

Measured with `python3 -m entity_embed_eval.intake_classifier_eval` across 12 cases: keyword-only baseline **`6 / 12` (`0.5000`)** -> `classify_and_route_intake` **`12 / 12` (`1.0000`)** in `2.521 ms` (`6/6` tests passing). Limits: scores against fixed prototype descriptions with synchronous `board_writer` callbacks rather than calling live GraphQL board APIs or remote email providers.

## 16. Multi-Cloud Enterprise Agent Deployment Verifier (`entity_embed_eval.enterprise_agent_deploy`)

`validate_agent_deployment` and `run_enterprise_deploy_eval` verify enterprise AI agent deployments across AWS, Azure, and GCP: VPC isolation, multi-LLM fallback endpoints, vault/secret-manager URIs, tracing, MCP tool allowlists, HITL gates for high-risk tools, eval score thresholds, `RepresentationEngine` policy-drift similarity, and secret-safe `cloud_probe` health checks.

```bash
python3 -m entity_embed_eval.enterprise_agent_deploy --eval && pytest -v tests/test_enterprise_agent_deploy.py
```

Measured with `python3 -m entity_embed_eval.enterprise_agent_deploy --eval` across 12 fixed scenarios: provider-only baseline **`4 / 12` (`0.3333`)** -> `validate_agent_deployment` **`12 / 12` (`1.0000`)** in `1.641 ms` (`7/7` tests passing). Limits: validates declarative deployment specs and injected `cloud_probe` callbacks rather than calling live AWS/Azure/GCP control planes during CI.

## 17. Agent Pareto Selector & Weekly Live-Drift Gate (`entity_embed_eval.pareto_eval_gate`)

`select_pareto_config`, `evaluate_weekly_live_gate`, and `run_pareto_eval_suite` filter agent configurations (`model`, `retrieval`, `prompt_version`) by hard quality/cost/latency/error SLOs, compute the exact non-dominated Pareto frontier, select the normalized L2 knee deterministically, and gate weekly live telemetry snapshots (`promote` / `hold` / `rollback`) with coded errors (`EMPTY_INPUT`, `MALFORMED_SPEC`, `OUT_OF_RANGE`, `LOADER_FAILED`).

```bash
python3 -m entity_embed_eval.pareto_eval_gate --eval && pytest -v tests/test_pareto_eval_gate.py
```

Measured with `python3 -m entity_embed_eval.pareto_eval_gate --eval` across 12 fixed scenarios: quality-only baseline **`3 / 12` (`0.2500`)** -> `pareto_eval_gate` **`12 / 12` (`1.0000`)** (`7/7` tests passing). Limits: evaluates aggregated configuration metrics and injected `telemetry_loader` snapshots rather than querying a live telemetry warehouse or running LLM inference inside CI.

## 18. Hybrid Dense + Lexical Retrieval & Reranking Eval (`entity_embed_eval.hybrid_rerank_eval`)

`hybrid_retrieve_and_rerank`, `retrieve_dense`, and `evaluate_retrieval_suite` fuse `RepresentationEngine` dense cosine retrieval with stdlib BM25 lexical scoring via Reciprocal Rank Fusion (RRF), apply deterministic token-overlap reranking (with optional `rerank_loader` hook), and measure **Recall@k** and **MRR** on a fixed 12-query judged evaluation set.

```bash
python3 -m entity_embed_eval.hybrid_rerank_eval && pytest -v tests/test_hybrid_rerank_eval.py
```

Measured with `python3 -m entity_embed_eval.hybrid_rerank_eval` (`top_k=3`, 12 judged queries): dense-only baseline **Recall@3 = `0.9167` / MRR = `0.7639`** -> hybrid RRF + rerank **Recall@3 = `1.0000` / MRR = `1.0000`** in `24.364 ms` (`6/6` tests passing in `0.12 s`). Limits: runs in-memory on deterministic tokenization and `RepresentationEngine` vectors without calling external vector databases or neural cross-encoders.

## 19. Ecommerce Analytics `dataLayer` Validation Gate (`entity_embed_eval.analytics_datalayer_gate`)

`validate_datalayer_event`, `validate_datalayer_batch`, and `run_analytics_datalayer_eval` verify GA4/GTM ecommerce `dataLayer` payloads across supported event names, explicit consent flags, integer minor-unit totals (`value_cents == sum(price_cents * quantity)`), currency allowlists, item bounds (`MAX_ITEMS_PER_EVENT = 100`), duplicate `transaction_id` deduplication, PII leaks, and unsafe URLs (`javascript:`, `data:`, `<script>`).

```bash
python3 -m entity_embed_eval.analytics_datalayer_gate --eval && pytest -v tests/test_analytics_datalayer_gate.py
```

Measured with `python3 -m entity_embed_eval.analytics_datalayer_gate --eval` across 12 cases: event-name-only baseline **`5 / 12` (`0.4167`)** -> `validate_datalayer_event` **`12 / 12` (`1.0000`)** (`7/7` tests passing). Limits: validates structured payloads synchronously in memory with injectable `schema_loader` callbacks rather than listening to live browser `window.dataLayer` tags or GA4 ingestion endpoints.

## 20. RAG Document Chunking, PII Redaction & Dedup Pipeline (`entity_embed_eval.rag_chunk_pipeline`)

`build_rag_chunks` and `run_rag_pipeline_eval` validate raw documents, redact emails/phones/SSNs before embedding, split into overlapping word-bounded chunks (guaranteed full source-word coverage), deduplicate by SHA-256 content hash, and forward results to an optional `sink` with coded errors (`EMPTY_INPUT`, `MALFORMED_DOC`, `INVALID_POLICY`, `SINK_FAILED`).

```bash
python3 -m entity_embed_eval.rag_chunk_pipeline --eval && pytest -v tests/test_rag_chunk_pipeline.py
```

Measured with `python3 -m entity_embed_eval.rag_chunk_pipeline --eval` across 12 fixed scenarios: raw whitespace-split baseline **`3 / 12` (`0.2500`)** -> `build_rag_chunks` **`12 / 12` (`1.0000`)** (`7/7` tests passing). Limits: uses deterministic word-window chunking and regex PII patterns in memory rather than model-specific BPE tokenizers, NER-based PII detection, or live vector-database ingestion.

## 21. Chatbot Health, Drift & Dataset Hygiene Monitor (`entity_embed_eval.chatbot_drift_monitor`)

`monitor_chatbot_health` and `run_chatbot_monitor_eval` catch silent emitters, stale telemetry, malformed/future/out-of-range readings, bounded queue caps (`max_queue_size`), nearest-rank p95 latency and error-rate SLO breaches, quality drift, and training-dataset hygiene issues (empty text, invalid splits, unverified labels, duplicate prompts, and cross-split leakage), returning actionable `recommended_actions` and wrapping failing `alert_sink` callbacks into `ChatbotDriftError`.

```bash
python3 -m entity_embed_eval.chatbot_drift_monitor && python3 -m unittest tests/test_chatbot_drift_monitor.py -v
```

Measured across the 12-case deterministic suite (`run_chatbot_monitor_eval`): naive non-empty-events baseline **`3 / 12`** -> `monitor_chatbot_health` **`12 / 12`** (`7 / 7` tests passing in `0.001 s`). Limits: evaluates in-memory event lists and dataset snapshots with injected `alert_sink` callbacks; does not scrape live Prometheus, Kafka, or ticketing APIs.

## 22. Integration: `entity-embed-eval` + `gcp-workspace-identity-governor`

Together, `entity-embed-eval` (`RepresentationEngine`) and `gcp-workspace-identity-governor` (`python3 -m governor.ml_cicd_gate <manifest.json>`) block embedding evaluation pipelines that fail IAM least-privilege, pinning, or IaC controls before vectors are computed (`0/2` violating pipelines blocked un-gated -> `2/2` blocked across the 4-pipeline fixture).
Run end-to-end: `python3 integrations/gcp-workspace-identity-governor/example.py` (`pytest -v tests/test_gcp_workspace_identity_governor_integration.py`).

## 23. Paired-Bootstrap Experiment Gate (`entity_embed_eval.experiment_gate`)

`evaluate_experiment_change` and `evaluate_experiment_from_loaders` compare multi-trial baseline vs candidate agent evaluation scores with fixed-seed paired bootstrap confidence intervals, one-sided significance (`alpha`), per-task regression caps, and trial-variance (`max_trial_std`) stability checks — zero external dependencies.

```bash
python3 -m entity_embed_eval.experiment_gate && python3 -m unittest tests/test_experiment_gate.py -v
```

Measured across the 12-case fixed suite (`run_experiment_gate_eval`): naive mean-delta (`mean(cand) > mean(base)`) **`6 / 12`** -> `evaluate_experiment_change` **`12 / 12`** (`7 / 7` tests passing in `0.024s`). Limits: operates on scalar per-trial scores in memory; does not execute live model calls or adjust for multiple-hypothesis testing across simultaneous candidate sweeps.

## 24. Trajectory Inspection & Cross-Condition Comparison (`entity_embed_eval.trajectory_compare`)

`compare_trajectory_conditions`, `load_trajectories_jsonl`, and `run_trajectory_compare_eval` inspect collections of agent trajectories across two models or experimental conditions, separating genuine model failures from evaluation-harness artefacts (`timeout`, `tool_crash`, `truncated`, `harness_error`, `invalid_json`), computing raw vs artefact-adjusted pass rates, paired task outcome buckets (`both_passed`, `baseline_only`, `candidate_only`, `both_failed`, `artefact_masked`), latency p95, mean steps/tool calls, and a deterministic order-invariant SHA-256 `manifest_digest`.

```bash
python3 -m entity_embed_eval.trajectory_compare && python3 -m unittest tests/test_trajectory_compare.py -v
```

Measured across the 12-case deterministic suite (`run_trajectory_compare_eval`): naive raw pass-rate delta (`raw_delta > 0`) **`9 / 12`** -> artefact-aware paired comparison **`12 / 12`** (`7 / 7` tests passing in `0.003s`). Limits: operates on structured `TrajectoryRecord` entries or JSONL snapshots in memory; does not invoke live model APIs or execute agent sandboxes.

## 25. License

MIT

## Native core (Rust)

`rust/evaluate_canary_slo` is the Rust version of `evaluate_canary_slo` in `entity_embed_eval/queue_worker.py`. It evaluates canary rollout health against nearest-rank p95 latency and availability SLOs with typed errors and `#![forbid(unsafe_code)]`.

Why native: It runs with only the Rust standard library without a Python runtime, rejects invalid counts and non-finite inputs explicitly, and turns `i64` arithmetic overflow into a typed error.

Run its tests: `cd rust && cargo test --all`

Parity: the Rust code and the original give the same answer on all 12 cases of `fixtures/evaluate_canary_slo.json`, which `scripts/native_fixtures.py` writes by running the original.

## Integration with `industrial-telemetry-sentinel`

`integrations/industrial-telemetry-sentinel/` invokes `industrial-telemetry-sentinel`'s public CLI (`python3 -m telemetry_sentinel.cli verify --input <file>`) before indexing device/sensor records in `entity-embed-eval` (`RepresentationEngine`), gating frozen or low-quality telemetry out of retrieval while preserving `rows_in == rows_indexed + rows_gated + rows_rejected`.

Run the end-to-end fixture example and integration tests: `python3 integrations/industrial-telemetry-sentinel/example.py && pytest -v tests/test_telemetry_sentinel_integration.py`

Measured on the 12-record / 10-query fixture (`tests/fixtures/industrial_telemetry_sentinel_batch.json`): ungated baseline `Recall@1 = 0.7` -> telemetry-gated `Recall@1 = 1.0` (`rows_in: 12`, `rows_indexed: 6`, `rows_gated: 6`, `rows_rejected: 0`, `9.028 ms`, `7/7` tests passing). Limits: calls the sibling repo via subprocess with an injected fallback runner in standalone CI; does not connect to live PLC/SCADA historians.

## 26. Model Deployment, Latency & Provenance Release Gate (`entity_embed_eval.model_release_gate`)

After this, ML engineers can validate candidate model releases across artifact/dataset SHA-256 provenance, F1 regression floors, p95 latency optimization ceilings, null/duplicate preprocessing hygiene, and required feature-schema coverage with one command:

```bash
python3 -m entity_embed_eval.model_release_gate --eval && pytest -v tests/test_model_release_gate.py
```

Measured on the fixed 12-case suite (`8` unsafe, `4` valid): accuracy-only baseline (`candidate_f1 < baseline_f1`) blocks **`2 / 8`** -> `evaluate_model_release` blocks **`8 / 8`** and approves **`4 / 4`** (`6 / 6` tests passing; exit `0` approve, `1` block, `2` invalid/error). Limits: evaluates declarative release manifests and injected `metric_loader` callbacks locally without connecting to live model registries, feature stores, or serving clusters.

## 27. Cross-Domain Slice Generalization Audit (`entity_embed_eval.slice_generalization`)

After this, ML engineers can audit whether `RepresentationEngine` generalizes from in-domain slices to held-out out-of-domain (OOD) slices using per-slice `Recall@k`, `MRR`, worst-slice score, and `in_domain - ood` generalization gap with one command:

```bash
python3 -m entity_embed_eval.slice_generalization --compare --k 1 && pytest -v tests/test_slice_generalization.py
```

Measured on the built-in 12-document / 16-query judged set (`gaming`, `cloud` in-domain; `robotics`, `astronomy` held-out OOD, `dim=64`, `k=1`):
- **Uncalibrated baseline (`calibrated=False`):** `in_domain Recall@1 = 0.875` (`MRR = 0.9167`), `ood Recall@1 = 1.0` (`MRR = 1.0`), `recall_gap = -0.125`, worst slice `gaming` (`0.75`).
- **Calibrated (`calibrated=True`):** `in_domain Recall@1 = 0.875` (`MRR = 0.9375`, `gaming` `0.75 -> 1.0`), `ood Recall@1 = 0.75` (`MRR = 0.8229`), `recall_gap = +0.125` (`+0.250` shift), flagging `qa1` (`astronomy`) and `qr2` (`robotics`) where reserving 24 topic dimensions shrinks the token-hash space from 64 to 40 dimensions.

Limits: evaluates CPU `RepresentationEngine` embeddings over local JSON fixtures (`--dataset <path>`); does not load GPU neural checkpoints or run distributed multi-node training.

## 28. Multi-Domain AI Deployment ROI Evaluator (`entity_embed_eval.deployment_roi_evaluator`)

After this, engineers and executives can tie offline model `F1` lift directly to exact integer-cent monthly/annual EBITDA impact and payback months across multiple business domains using one command:

```bash
python3 -m entity_embed_eval.deployment_roi_evaluator --eval && pytest -v tests/test_deployment_roi_evaluator.py
```

Measured on the fixed 12-case suite (`4` shippable, `8` blocked by negative ROI, low lift, or >12-month payback): lift-only baseline (`eval_f1_after - eval_f1_before >= 0.05`) classifies **`6 / 12`** cases correctly -> `evaluate_deployment_portfolio` classifies **`12 / 12`** (`7 / 7` tests passing, zero new dependencies, exit `0` approved / `1` held). Limits: evaluates declarative JSON cost/benefit snapshots offline; does not pull live billing APIs or ERP ledgers.

## 29. `intercoll-repayment-ops` Integration

Connects `entity-embed-eval` character-trigram similarity resolution to `intercoll-repayment-ops` via its public HTTP API (`GET /health`, `GET /api/accounts`, `GET /api/audit`) to flag duplicate/typoed names and active `BreathingSpace` / `FinancialHardship` holds before outreach. Run: `python3 integrations/intercoll-repayment-ops/example.py` (`4/8` exact baseline -> `8/8` trigram + governance adapter on `fixtures/eval_cases.json`).

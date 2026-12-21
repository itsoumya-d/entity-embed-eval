"""FastAPI service exposing entity embedding extraction and evaluation endpoints."""

from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .core import Entity, RepresentationEngine, cosine_similarity
from .evaluation import (
    BenchmarkResult,
    RelevancePair,
    evaluate_embeddings,
    get_default_benchmark_dataset,
)
from .partner_adapter import FieldDiagnosticReport, PartnerSchemaAdapter
from .queue_worker import IngestionEvent, PartitionedEventQueue, QueueProcessingError, evaluate_canary_slo
from .feature_transforms import (
    DEFAULT_FEATURE_SCHEMA,
    FeatureTransformError,
    ServingDeploymentConfig,
    transform_training_batch,
    validate_serving_config,
)
from .credit_agent_router import CreditAgentError, CreditAgentRequest, evaluate_credit_agent_request
from .intake_classifier_eval import (
    BoardWritePolicy,
    InboundMessage,
    IntakeConfigError,
    IntakeDependencyError,
    OAuthServiceContext,
    classify_and_route_intake,
    run_intake_classifier_eval,
)

app = FastAPI(
    title="Entity Representation & Embedding Evaluation API",
    version="0.1.0",
    description="Microservice for extracting contextual entity representations and benchmarking relevance drift.",
)


class EntityPayload(BaseModel):
    id: str
    text: str
    entity_type: str = "post"
    tags: List[str] = Field(default_factory=list)
    metadata: Dict[str, str] = Field(default_factory=dict)


class EmbeddingResponse(BaseModel):
    id: str
    dim: int
    vector: List[float]


class SimilarityRequest(BaseModel):
    entity_a: EntityPayload
    entity_b: EntityPayload


class SimilarityResponse(BaseModel):
    similarity: float
    is_match: bool
    threshold: float


class EvaluationRequest(BaseModel):
    similarity_threshold: float = 0.35


engine = RepresentationEngine(dim=64, calibrated=True)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "entity-embed-eval", "version": "0.1.0"}


@app.post("/embed", response_model=EmbeddingResponse)
def embed_entity(payload: EntityPayload):
    e = Entity(
        id=payload.id,
        text=payload.text,
        entity_type=payload.entity_type,
        tags=payload.tags,
        metadata=payload.metadata,
    )
    vec = engine.embed(e)
    return EmbeddingResponse(id=e.id, dim=len(vec), vector=vec)


@app.post("/similarity", response_model=SimilarityResponse)
def compute_similarity(req: SimilarityRequest):
    e_a = Entity(
        id=req.entity_a.id,
        text=req.entity_a.text,
        entity_type=req.entity_a.entity_type,
        tags=req.entity_a.tags,
    )
    e_b = Entity(
        id=req.entity_b.id,
        text=req.entity_b.text,
        entity_type=req.entity_b.entity_type,
        tags=req.entity_b.tags,
    )
    v_a = engine.embed(e_a)
    v_b = engine.embed(e_b)
    sim = cosine_similarity(v_a, v_b)
    threshold = 0.35
    return SimilarityResponse(
        similarity=round(sim, 4),
        is_match=sim >= threshold,
        threshold=threshold,
    )


@app.post("/evaluate")
def run_evaluation(req: Optional[EvaluationRequest] = None):
    threshold = req.similarity_threshold if req else 0.35
    dataset = get_default_benchmark_dataset()
    result = evaluate_embeddings(engine, dataset, similarity_threshold=threshold)
    return result


class PartnerDiagnoseRequest(BaseModel):
    records: List[Dict[str, Any]]
    required_fields: Optional[List[str]] = None


class PartnerAdaptRequest(BaseModel):
    records: List[Dict[str, Any]]
    field_mapping: Dict[str, str]
    default_values: Optional[Dict[str, Any]] = None
    drop_invalid: bool = False


@app.post("/partner/diagnose")
def diagnose_partner_schema_endpoint(req: PartnerDiagnoseRequest):
    adapter = PartnerSchemaAdapter()
    return adapter.diagnose_schema(req.records, required_fields=req.required_fields)


@app.post("/partner/adapt")
def adapt_partner_records_endpoint(req: PartnerAdaptRequest):
    adapter = PartnerSchemaAdapter()
    adapted = adapter.adapt_records(
        req.records,
        field_mapping=req.field_mapping,
        default_values=req.default_values,
        drop_invalid=req.drop_invalid,
    )
    return [
        {
            "id": e.id,
            "text": e.text,
            "entity_type": e.entity_type,
            "tags": e.tags,
            "metadata": e.metadata,
        }
        for e in adapted
    ]


event_queue = PartitionedEventQueue(max_retries=2)


class EventItemPayload(BaseModel):
    event_id: str
    tenant_id: str
    idempotency_key: str
    payload: Dict[str, Any]


class EventIngestRequest(BaseModel):
    events: List[EventItemPayload]


class CanarySLORequest(BaseModel):
    latencies_ms: List[float]
    error_count: int
    total_requests: int


@app.post("/events/ingest")
def ingest_events_endpoint(req: EventIngestRequest):
    try:
        batch = [IngestionEvent(e.event_id, e.tenant_id, e.idempotency_key, e.payload) for e in req.events]
        res = event_queue.ingest_and_process(batch, lambda ev: engine.embed(Entity(id=ev.event_id, text=str(ev.payload))))
        return {"submitted": res.submitted, "processed": res.processed, "duplicate_skipped": res.duplicate_skipped, "dlq_count": res.dlq_count, "audit_digest": res.audit_digest}
    except QueueProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/rollout/evaluate")
def evaluate_rollout_endpoint(req: CanarySLORequest):
    try:
        verdict = evaluate_canary_slo(req.latencies_ms, req.error_count, req.total_requests)
        return {"decision": verdict.decision, "p95_ms": verdict.p95_ms, "uptime_percent": verdict.uptime_percent, "reasons": list(verdict.reasons)}
    except QueueProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics_endpoint():
    return event_queue.render_prometheus_metrics()


class FeatureTransformRequest(BaseModel):
    rows: List[Dict[str, Any]]
    region: str = "asia-southeast1"
    min_replicas: int = 1
    max_replicas: int = 4
    traffic_splits: Dict[str, int] = Field(default_factory=lambda: {"champion": 100})


@app.post("/features/transform")
def transform_features_endpoint(req: FeatureTransformRequest):
    try:
        validate_serving_config(
            ServingDeploymentConfig(
                region=req.region,
                allowed_regions=("asia-southeast1",),
                min_replicas=req.min_replicas,
                max_replicas=req.max_replicas,
                traffic_splits=req.traffic_splits,
            )
        )
        vectors, fingerprint = transform_training_batch(req.rows, DEFAULT_FEATURE_SCHEMA)
        return {"schema_fingerprint": fingerprint, "region": req.region, "vectors": vectors}
    except FeatureTransformError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


class CreditAgentPayload(BaseModel):
    request_id: str
    market: str
    principal_cents: int
    apr_bps: int
    term_months: int
    prompt_text: str
    context_docs: List[str]
    requested_tool: Optional[str] = None
    min_groundedness: float = 0.50


@app.post("/v1/credit-agent/evaluate")
def credit_agent_evaluate(req: CreditAgentPayload) -> Dict[str, Any]:
    try:
        res = evaluate_credit_agent_request(
            CreditAgentRequest(
                request_id=req.request_id,
                market=req.market,
                principal_cents=req.principal_cents,
                apr_bps=req.apr_bps,
                term_months=req.term_months,
                prompt_text=req.prompt_text,
                context_docs=tuple(req.context_docs),
                requested_tool=req.requested_tool,
                min_groundedness=req.min_groundedness,
            )
        )
        return res.__dict__
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CreditAgentError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


class IntakeClassifyPayload(BaseModel):
    message_id: str
    sender: str
    subject: str
    body: str
    target_board: str
    target_column: str
    operation: str = "upsert_item"


@app.post("/intake/classify")
def intake_classify(req: IntakeClassifyPayload) -> Dict[str, Any]:
    try:
        auth = OAuthServiceContext("svc-intake-bot", ("boards:write", "tickets:classify"), 900)
        pol = BoardWritePolicy(("grant_ops", "ip_filings"), ("triage", "urgent", "review"))
        res = classify_and_route_intake(
            InboundMessage(req.message_id, req.sender, req.subject, req.body, req.target_board, req.target_column, req.operation),
            auth,
            pol,
            engine=engine,
        )
        return {**res.__dict__, "guardrail_reasons": list(res.guardrail_reasons)}
    except IntakeConfigError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntakeDependencyError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/intake/evaluate")
def intake_evaluate() -> Dict[str, Any]:
    return run_intake_classifier_eval()


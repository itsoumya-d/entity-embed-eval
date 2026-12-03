"""Multimodal Entity Representation and Embedding Evaluation Engine."""

from .core import Entity, RepresentationEngine, cosine_similarity
from .evaluation import RelevancePair, BenchmarkResult, evaluate_embeddings
from .responsible_ai import (
    PolicyConfig,
    DeploymentCheckResult,
    DeploymentGateReport,
    ResponsibleAIGate,
)
from .compliance import (
    ComplianceDomain,
    ComplianceRule,
    AuditViolation,
    ComplianceAuditReport,
    RegulatoryComplianceAuditor,
    DEFAULT_COMPLIANCE_RULES,
)
from .verify_repair import (
    CheckResult,
    VerificationScore,
    RepairResult,
    load_rubric,
    verify_output,
    repair_output,
)
from .partner_adapter import FieldDiagnosticReport, PartnerSchemaAdapter
from .crm_automation import (
    ApprovalDecision,
    ApprovalStatus,
    CallInteraction,
    CRMAutomationGate,
    LeadProposal,
    UrgencyLevel,
)
from .learning_sandbox import (
    AgentLearningEnvironment,
    AgentStep,
    AgentTrajectory,
    GradingResult,
    TaskDefinition,
)
from .support_telemetry import (
    AgentLogEvent,
    DeploymentHealthReport,
    FollowTheSunHandoff,
    IncidentSeverity,
    SupportRegion,
    SupportTelemetryMonitor,
    TelemetryMonitoringError,
)
from .watch import check_source_freshness, load_watch_settings
from .model_selector import (
    CandidateEvaluation,
    CandidateSpec,
    EvalGatePolicy,
    SelectionDecision,
    load_eval_suite,
    select_best_variant,
)
from .stream_pipeline import (
    BoundedInferencePipeline,
    PipelineBudget,
    PipelineError,
    PipelineMetrics,
    StreamFrame,
    run_stream_benchmark,
)
from .cli import main as cli_main

__all__ = [
    "Entity",
    "RepresentationEngine",
    "cosine_similarity",
    "RelevancePair",
    "BenchmarkResult",
    "evaluate_embeddings",
    "PolicyConfig",
    "DeploymentCheckResult",
    "DeploymentGateReport",
    "ResponsibleAIGate",
    "ComplianceDomain",
    "ComplianceRule",
    "AuditViolation",
    "ComplianceAuditReport",
    "RegulatoryComplianceAuditor",
    "DEFAULT_COMPLIANCE_RULES",
    "CheckResult",
    "VerificationScore",
    "RepairResult",
    "load_rubric",
    "verify_output",
    "repair_output",
    "FieldDiagnosticReport",
    "PartnerSchemaAdapter",
    "ApprovalDecision",
    "ApprovalStatus",
    "CallInteraction",
    "CRMAutomationGate",
    "LeadProposal",
    "UrgencyLevel",
    "TaskDefinition",
    "AgentStep",
    "AgentTrajectory",
    "GradingResult",
    "AgentLearningEnvironment",
    "AgentLogEvent",
    "DeploymentHealthReport",
    "FollowTheSunHandoff",
    "IncidentSeverity",
    "SupportRegion",
    "SupportTelemetryMonitor",
    "TelemetryMonitoringError",
    "check_source_freshness",
    "cli_main",
    "load_watch_settings",
    "CandidateSpec",
    "EvalGatePolicy",
    "CandidateEvaluation",
    "SelectionDecision",
    "load_eval_suite",
    "select_best_variant",
    "BoundedInferencePipeline",
    "PipelineBudget",
    "PipelineError",
    "PipelineMetrics",
    "StreamFrame",
    "run_stream_benchmark",
]

"""Kubernetes deployment, pod, service selector, ingress, and microservice diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import re
from typing import Any, Callable, Optional

_CRASH_REASONS = frozenset({"CrashLoopBackOff", "OOMKilled", "ImagePullBackOff", "ErrImagePull"})
_SECRET_RE = re.compile(r"(?:token|secret|password|apikey)\s*[:=]\s*[^\s,;]+", re.IGNORECASE)


class K8sWorkloadError(ValueError):
    """Raised when workload, replica, resource, or pod diagnostic inputs are empty or invalid."""


class ClusterProbeError(RuntimeError):
    """Raised when an optional Kubernetes runtime probe fails or returns a malformed response."""


@dataclass(frozen=True)
class PodStatusSpec:
    name: str
    phase: str
    reason: str = "Ready"
    restarts: int = 0
    ready: bool = True


@dataclass(frozen=True)
class K8sWorkloadSpec:
    namespace: str
    service_name: str
    desired_replicas: int
    available_replicas: int
    service_selector: dict[str, str]
    pod_labels: dict[str, str]
    pods: tuple[PodStatusSpec, ...]
    ingress_service: Optional[str] = None
    helm_release: Optional[str] = None
    readiness_probe: bool = True
    liveness_probe: bool = True
    memory_request_mi: int = 256
    memory_limit_mi: int = 512
    restart_threshold: int = 5


@dataclass(frozen=True)
class WorkloadDiagnosticReport:
    namespace: str
    service_name: str
    healthy: bool
    severity: str
    findings: tuple[str, ...]
    action: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _redact(msg: str) -> str:
    return _SECRET_RE.sub("[REDACTED]", msg)


def _validate(spec: K8sWorkloadSpec) -> None:
    if not isinstance(spec, K8sWorkloadSpec):
        raise K8sWorkloadError("spec must be K8sWorkloadSpec")
    if not isinstance(spec.namespace, str) or not spec.namespace.strip():
        raise K8sWorkloadError("namespace must be a non-empty string")
    if not isinstance(spec.service_name, str) or not spec.service_name.strip():
        raise K8sWorkloadError("service_name must be a non-empty string")
    if spec.desired_replicas < 1:
        raise K8sWorkloadError("desired_replicas must be >= 1")
    if spec.available_replicas < 0 or spec.available_replicas > spec.desired_replicas:
        raise K8sWorkloadError("available_replicas must be within [0, desired_replicas]")
    if spec.memory_request_mi <= 0 or spec.memory_limit_mi <= 0:
        raise K8sWorkloadError("memory_request_mi and memory_limit_mi must be positive")
    if not isinstance(spec.service_selector, dict) or not spec.service_selector:
        raise K8sWorkloadError("service_selector must define at least one label")
    if not isinstance(spec.pod_labels, dict) or not spec.pod_labels:
        raise K8sWorkloadError("pod_labels must define at least one label")
    if not spec.pods:
        raise K8sWorkloadError("pods must contain at least one PodStatusSpec")
    for p in spec.pods:
        if not isinstance(p, PodStatusSpec) or not isinstance(p.name, str) or not p.name.strip():
            raise K8sWorkloadError("each pod entry must be PodStatusSpec with a non-empty name")
        if p.restarts < 0:
            raise K8sWorkloadError("pod restarts must be >= 0")


def diagnose_workload_rollout(
    spec: K8sWorkloadSpec,
    *,
    cluster_probe: Optional[Callable[[str, str], dict[str, Any]]] = None,
) -> WorkloadDiagnosticReport:
    """Validate Pod, Deployment, Service selector, Ingress, and optional cluster probe health."""
    _validate(spec)
    findings: list[str] = []

    if spec.available_replicas < spec.desired_replicas:
        findings.append("REPLICA_SHORTFALL")
    if any(spec.pod_labels.get(k) != v for k, v in spec.service_selector.items()):
        findings.append("SELECTOR_MISMATCH")
    if spec.ingress_service is not None and spec.ingress_service.strip() != spec.service_name.strip():
        findings.append("INGRESS_BACKEND_MISMATCH")
    if not spec.readiness_probe or not spec.liveness_probe:
        findings.append("MISSING_HEALTH_PROBES")
    if spec.memory_limit_mi < spec.memory_request_mi:
        findings.append("MEMORY_LIMIT_BELOW_REQUEST")
    if any(p.reason in _CRASH_REASONS or p.phase in {"Failed", "Unknown"} or not p.ready for p in spec.pods):
        findings.append("POD_CRASH_OR_OOM")
    if any(p.restarts >= spec.restart_threshold for p in spec.pods):
        findings.append("HIGH_RESTART_CHURN")

    if cluster_probe is not None:
        try:
            probe = cluster_probe(spec.namespace.strip(), spec.service_name.strip())
        except Exception as exc:
            raise ClusterProbeError(f"cluster probe failed: {_redact(str(exc))}") from exc
        if not isinstance(probe, dict) or not isinstance(probe.get("reachable"), bool):
            raise ClusterProbeError("cluster probe must return a dict with boolean 'reachable'")
        if not probe["reachable"]:
            findings.append("SERVICE_UNREACHABLE")

    healthy = not findings
    severity = "ok" if healthy else ("critical" if any(f in {"POD_CRASH_OR_OOM", "SELECTOR_MISMATCH", "SERVICE_UNREACHABLE"} for f in findings) else "warning")
    action = "no action required" if healthy else f"triage {', '.join(findings)}"
    return WorkloadDiagnosticReport(
        namespace=spec.namespace.strip(),
        service_name=spec.service_name.strip(),
        healthy=healthy,
        severity=severity,
        findings=tuple(findings),
        action=action,
    )


def _case(
    svc: str,
    desired: int = 2,
    avail: int = 2,
    selector: Optional[dict[str, str]] = None,
    labels: Optional[dict[str, str]] = None,
    ingress: Optional[str] = "__AUTO__",
    rprobe: bool = True,
    lprobe: bool = True,
    req_mi: int = 256,
    lim_mi: int = 512,
    pods: Optional[tuple[PodStatusSpec, ...]] = None,
) -> K8sWorkloadSpec:
    resolved_ingress = svc if ingress == "__AUTO__" else ingress
    return K8sWorkloadSpec(
        namespace="prod",
        service_name=svc,
        desired_replicas=desired,
        available_replicas=avail,
        service_selector=selector or {"app": svc},
        pod_labels=labels or {"app": svc},
        ingress_service=resolved_ingress,
        helm_release=f"{svc}-1.0",
        readiness_probe=rprobe,
        liveness_probe=lprobe,
        memory_request_mi=req_mi,
        memory_limit_mi=lim_mi,
        pods=pods or (PodStatusSpec("p0", "Running", "Ready", 0, True),),
    )


def run_k8s_diagnostics_eval() -> tuple[int, int, int]:
    """Run fixed 12-case diagnostics suite comparing replica-only checks vs full workload triage."""
    cases: list[tuple[K8sWorkloadSpec, bool]] = [
        (_case("api"), True),
        (_case("worker", desired=1, avail=1, ingress=None), True),
        (_case("auth"), True),
        (_case("edge", req_mi=512, lim_mi=512, pods=(PodStatusSpec("p0", "Running", "Ready", 4, True),)), True),
        (_case("down", avail=1), False),
        (_case("crash", pods=(PodStatusSpec("p0", "Running", "CrashLoopBackOff", 2, False),)), False),
        (_case("sel", selector={"app": "api"}, labels={"app": "legacy"}), False),
        (_case("ing", ingress="stale-svc"), False),
        (_case("noprobe", rprobe=False), False),
        (_case("oom", pods=(PodStatusSpec("p0", "Running", "OOMKilled", 1, False),)), False),
        (_case("churn", pods=(PodStatusSpec("p0", "Running", "Ready", 5, True),)), False),
        (_case("mem", req_mi=512, lim_mi=256), False),
    ]
    naive_ok = sum(int((s.available_replicas == s.desired_replicas) is exp) for s, exp in cases)
    gated_ok = sum(int(diagnose_workload_rollout(s).healthy is exp) for s, exp in cases)
    return naive_ok, gated_ok, len(cases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eval", action="store_true")
    p.parse_args()
    naive, gated, n = run_k8s_diagnostics_eval()
    print(f"k8s_diagnostics_eval: naive={naive}/{n} ({naive / n:.4f}) -> gated={gated}/{n} ({gated / n:.4f})")

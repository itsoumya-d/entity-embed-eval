"""Tests for Kubernetes workload & microservice diagnostics evaluator."""

from __future__ import annotations

import pytest

from entity_embed_eval.k8s_workload_diagnostics import (
    ClusterProbeError,
    K8sWorkloadError,
    K8sWorkloadSpec,
    PodStatusSpec,
    diagnose_workload_rollout,
    run_k8s_diagnostics_eval,
)


def _healthy_spec() -> K8sWorkloadSpec:
    return K8sWorkloadSpec(
        namespace="prod-api",
        service_name="inference-gateway",
        desired_replicas=2,
        available_replicas=2,
        service_selector={"app": "inference-gateway"},
        pod_labels={"app": "inference-gateway", "tier": "backend"},
        ingress_service="inference-gateway",
        helm_release="inference-gateway-1.4.0",
        readiness_probe=True,
        liveness_probe=True,
        memory_request_mi=256,
        memory_limit_mi=512,
        pods=(
            PodStatusSpec(name="gw-0", phase="Running", reason="Ready", restarts=0, ready=True),
            PodStatusSpec(name="gw-1", phase="Running", reason="Ready", restarts=1, ready=True),
        ),
    )


def test_normal_healthy_deployment_passes_with_probe() -> None:
    report = diagnose_workload_rollout(
        _healthy_spec(),
        cluster_probe=lambda ns, svc: {"reachable": ns == "prod-api" and svc == "inference-gateway"},
    )
    assert report.healthy is True
    assert report.severity == "ok"
    assert report.findings == ()
    assert report.action == "no action required"


def test_empty_inputs_raise_clear_errors() -> None:
    base = _healthy_spec()
    with pytest.raises(K8sWorkloadError, match="namespace"):
        diagnose_workload_rollout(
            K8sWorkloadSpec(**{**base.__dict__, "namespace": "   "})
        )
    with pytest.raises(K8sWorkloadError, match="pods"):
        diagnose_workload_rollout(
            K8sWorkloadSpec(**{**base.__dict__, "pods": ()})
        )


def test_malformed_inputs_raise_workload_error() -> None:
    base = _healthy_spec()
    with pytest.raises(K8sWorkloadError, match="desired_replicas"):
        diagnose_workload_rollout(K8sWorkloadSpec(**{**base.__dict__, "desired_replicas": 0}))
    with pytest.raises(K8sWorkloadError, match="available_replicas"):
        diagnose_workload_rollout(K8sWorkloadSpec(**{**base.__dict__, "available_replicas": 5}))
    with pytest.raises(K8sWorkloadError, match="PodStatusSpec"):
        diagnose_workload_rollout(K8sWorkloadSpec(**{**base.__dict__, "pods": ("bad-pod",)}))  # type: ignore[arg-type]


def test_boundary_values_for_restarts_and_memory_bounds() -> None:
    base = _healthy_spec()
    edge_ok = K8sWorkloadSpec(
        **{
            **base.__dict__,
            "memory_request_mi": 512,
            "memory_limit_mi": 512,
            "pods": (
                PodStatusSpec("gw-0", "Running", "Ready", restarts=4, ready=True),
                PodStatusSpec("gw-1", "Running", "Ready", restarts=0, ready=True),
            ),
        }
    )
    assert diagnose_workload_rollout(edge_ok).healthy is True

    edge_fail = K8sWorkloadSpec(
        **{
            **base.__dict__,
            "memory_request_mi": 512,
            "memory_limit_mi": 256,
            "pods": (
                PodStatusSpec("gw-0", "Running", "Ready", restarts=5, ready=True),
                PodStatusSpec("gw-1", "Running", "Ready", restarts=0, ready=True),
            ),
        }
    )
    rep = diagnose_workload_rollout(edge_fail)
    assert rep.healthy is False
    assert "MEMORY_LIMIT_BELOW_REQUEST" in rep.findings
    assert "HIGH_RESTART_CHURN" in rep.findings


def test_cluster_probe_failure_and_bad_payload_raise() -> None:
    def failing_probe(_ns: str, _svc: str) -> dict:
        raise TimeoutError("kube-apiserver timed out with token=secret123")

    with pytest.raises(ClusterProbeError, match=r"\[REDACTED\]"):
        diagnose_workload_rollout(_healthy_spec(), cluster_probe=failing_probe)

    with pytest.raises(ClusterProbeError, match="reachable"):
        diagnose_workload_rollout(_healthy_spec(), cluster_probe=lambda _n, _s: {"status": "maybe"})


def test_invariants_and_diagnostics_eval_suite() -> None:
    base = _healthy_spec()
    mismatched = K8sWorkloadSpec(
        **{
            **base.__dict__,
            "service_selector": {"app": "wrong-label"},
            "pods": (PodStatusSpec("gw-0", "Running", "OOMKilled", restarts=3, ready=False),),
            "desired_replicas": 1,
            "available_replicas": 1,
        }
    )
    rep = diagnose_workload_rollout(mismatched)
    assert rep.healthy is False
    assert "SELECTOR_MISMATCH" in rep.findings
    assert "POD_CRASH_OR_OOM" in rep.findings

    naive_ok, gated_ok, total = run_k8s_diagnostics_eval()
    assert total == 12
    assert naive_ok == 5
    assert gated_ok == 12

"""Adapter bridging entity-embed-eval with survey-analytics-privacy-runtime public APIs and files."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity

DEFAULT_MIN_K_BY_COUNTRY: Dict[str, int] = {
    "us": 5,
    "in": 10,
    "ie": 5,
    "au": 5,
    "nz": 6,
    "gb": 5,
}


class SurveyRuntimeError(RuntimeError):
    """Raised when invoking survey-analytics-privacy-runtime fails, times out, or returns invalid output."""


@dataclass(frozen=True)
class PrivacyCohortReport:
    """Privacy-gated cohort embedding and cross-cohort semantic drift report."""

    rows_in: int
    rows_embedded: int
    rows_redacted: int
    rows_rejected: int
    elapsed_ms: float
    records: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]
    drift: Dict[str, float]


def load_country_k_thresholds(packs_dir: str | Path) -> Dict[str, int]:
    """Read public data/packs/<country>/rules.json thresholds from survey-analytics-privacy-runtime."""
    base = Path(packs_dir)
    if not base.is_dir():
        raise SurveyRuntimeError(f"Country packs directory not found: {packs_dir}")
    thresholds: Dict[str, int] = {}
    for rules_file in sorted(base.glob("*/rules.json")):
        try:
            data = json.loads(rules_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SurveyRuntimeError(f"Malformed rules file {rules_file}: {exc}") from exc
        for rule in data.get("rules", []):
            if rule.get("metric") == "k_anonymity" and isinstance(rule.get("threshold"), int):
                thresholds[rules_file.parent.name.lower()] = int(rule["threshold"])
                break
    return thresholds


def invoke_survey_runtime(
    runtime_root: str | Path,
    survey_id: str,
    country: str,
    demographics: Dict[str, str],
    responses: Sequence[Dict[str, Any]],
    is_special_category: bool = False,
    timeout: float = 5.0,
) -> Dict[str, Any]:
    """Call public src.survey_runtime.PrivacyEnforcer & ClickHouseCohortCompiler via subprocess."""
    root = Path(runtime_root)
    if not (root / "src" / "survey_runtime").is_dir():
        raise SurveyRuntimeError(
            f"survey-analytics-privacy-runtime package not found under {runtime_root}; clone or set runtime_root"
        )
    if not survey_id.strip() or not country.strip():
        raise SurveyRuntimeError("survey_id and country must be non-empty strings")

    script = (
        "import json, sys; "
        "from dataclasses import asdict; "
        "from pathlib import Path; "
        "from src.survey_runtime import PrivacyEnforcer, SurveyResponse; "
        "from src.survey_runtime.clickhouse import ClickHouseCohortCompiler, QuerySpec; "
        "req = json.loads(sys.stdin.read()); "
        "root = Path(req['root']); "
        "enf = PrivacyEnforcer(country=req['country'], packs_dir=root / 'data' / 'packs'); "
        "resps = [SurveyResponse(r['response_id'], req['survey_id'], r['demographics'], r['scores']) for r in req['responses']]; "
        "coh = enf.evaluate_cohort(req['demographics'], resps, is_special_category=req['special']); "
        "dims = sorted(req['demographics'].keys()) or ['department']; "
        "mets = sorted({m for r in req['responses'] for m in r.get('scores', {})}) or ['engagement']; "
        "sql = ClickHouseCohortCompiler().compile(QuerySpec(req['survey_id'], dims, mets, k_threshold=enf.k_threshold)); "
        "out = asdict(coh); out['survey_id'] = req['survey_id']; out['country'] = enf.country; out['sql'] = sql; "
        "print(json.dumps(out))"
    )
    payload = json.dumps({
        "root": str(root),
        "survey_id": survey_id.strip(),
        "country": country.strip().lower(),
        "demographics": dict(demographics),
        "responses": list(responses),
        "special": bool(is_special_category),
    })
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{root}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else str(root)
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            input=payload,
            capture_output=True,
            text=True,
            env=env,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise SurveyRuntimeError(f"survey_runtime timed out after {timeout}s") from exc

    if proc.returncode != 0:
        raise SurveyRuntimeError(f"survey_runtime failed (exit {proc.returncode}): {proc.stderr.strip()}")
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise SurveyRuntimeError(f"Malformed JSON from survey_runtime: {exc}") from exc
    if not isinstance(data, dict):
        raise SurveyRuntimeError("survey_runtime output must be a JSON object")
    return data


def validate_aggregated_cohort(
    raw: Any,
    min_k_by_country: Optional[Dict[str, int]] = None,
) -> Tuple[bool, str]:
    """Validate an AggregatedCohort JSON record and prevent unanonymized/small-cell leakage."""
    if not isinstance(raw, dict):
        return False, "cohort record must be a JSON object"
    survey_id = raw.get("survey_id")
    if not isinstance(survey_id, str) or not survey_id.strip():
        return False, "missing or empty survey_id"
    country = raw.get("country")
    if not isinstance(country, str) or not country.strip():
        return False, "missing or empty country"
    demographics = raw.get("demographics")
    if not isinstance(demographics, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in demographics.items()):
        return False, "demographics must be a string-to-string dict"
    count = raw.get("respondent_count")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        return False, "respondent_count must be a non-negative integer"
    if raw.get("is_anonymized") is not True:
        return False, "unanonymized cohort refused (is_anonymized must be true)"
    avg = raw.get("average_scores")
    if not isinstance(avg, dict):
        return False, "average_scores must be a dict"
    reason = str(raw.get("redaction_reason", ""))
    if avg:
        k_map = min_k_by_country if min_k_by_country is not None else DEFAULT_MIN_K_BY_COUNTRY
        min_k = k_map.get(country.strip().lower(), 5)
        if count < min_k:
            return False, f"small-cell score leakage refused: count={count} < k={min_k} ({country.lower()})"
        for metric, val in avg.items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                return False, f"average_scores[{metric}] must be a finite number"
    elif not reason.strip():
        return False, "empty average_scores requires a non-empty redaction_reason"
    return True, ""


def cohort_to_entity(cohort: Dict[str, Any]) -> Entity:
    """Convert a cleared non-redacted AggregatedCohort dict into an Entity."""
    ok, reason = validate_aggregated_cohort(cohort)
    if not ok:
        raise ValueError(f"Invalid aggregated cohort: {reason}")
    if not cohort["average_scores"]:
        raise ValueError("Cannot embed a redacted cohort with empty average_scores")
    country = cohort["country"].strip().lower()
    dims = sorted((k, v) for k, v in cohort["demographics"].items())
    scores = sorted((k, float(v)) for k, v in cohort["average_scores"].items())
    themes = [str(t).strip().lower() for t in cohort.get("themes", []) if str(t).strip()]
    tokens = [f"survey {cohort['survey_id'].strip()}", f"country {country}"]
    tokens.extend(f"{k} {v}" for k, v in dims)
    tokens.extend(f"metric {k} {round(v, 2)}" for k, v in scores)
    tokens.extend(themes)
    dim_key = ",".join(f"{k}={v}" for k, v in dims) or "all"
    return Entity(
        id=f"{cohort['survey_id'].strip()}:{country}:{dim_key}",
        text=" ".join(tokens),
        entity_type="post",
        tags=[country] + themes[:6],
        metadata={"survey_id": cohort["survey_id"].strip(), "country": country},
    )


def load_fixture_cohorts(path: str | Path) -> List[Any]:
    """Load an array of AggregatedCohort JSON objects from disk."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Cohort fixture file not found: {path}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Cohort fixture file must contain a JSON array")
    return data


def run_privacy_embedding_pipeline(
    cohorts: Sequence[Any],
    engine: Optional[RepresentationEngine] = None,
    min_k_by_country: Optional[Dict[str, int]] = None,
) -> PrivacyCohortReport:
    """Gate cohorts by country k-anonymity rules, quarantine leaks/redactions, and embed cleared cohorts."""
    t0 = time.perf_counter()
    embedder = engine or RepresentationEngine(dim=64, calibrated=True)
    records: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    redacted_count = 0
    by_country: Dict[str, List[List[float]]] = {}

    for idx, raw in enumerate(cohorts):
        ok, reason = validate_aggregated_cohort(raw, min_k_by_country=min_k_by_country)
        if not ok:
            rejected.append({"index": idx, "reason": reason})
            continue
        if not raw["average_scores"]:
            redacted_count += 1
            continue
        ent = cohort_to_entity(raw)
        vec = embedder.embed(ent)
        country = raw["country"].strip().lower()
        by_country.setdefault(country, []).append(vec)
        records.append({
            "id": ent.id,
            "country": country,
            "respondent_count": raw["respondent_count"],
            "vector": [round(x, 6) for x in vec],
        })

    drift: Dict[str, float] = {}
    for country, vecs in sorted(by_country.items()):
        if len(vecs) >= 2:
            sims = [cosine_similarity(vecs[i - 1], vecs[i]) for i in range(1, len(vecs))]
            drift[country] = round(max(0.0, 1.0 - (sum(sims) / len(sims))), 6)
        else:
            drift[country] = 0.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return PrivacyCohortReport(
        rows_in=len(cohorts),
        rows_embedded=len(records),
        rows_redacted=redacted_count,
        rows_rejected=len(rejected),
        elapsed_ms=elapsed_ms,
        records=records,
        rejected=rejected,
        drift=drift,
    )

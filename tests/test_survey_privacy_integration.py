import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

_ADAPTER_PATH = (
    Path(__file__).resolve().parent.parent
    / "integrations"
    / "survey-analytics-privacy-runtime"
    / "adapter.py"
)
_SPEC = importlib.util.spec_from_file_location("survey_privacy_adapter", _ADAPTER_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["survey_privacy_adapter"] = _MOD
_SPEC.loader.exec_module(_MOD)

PrivacyCohortReport = _MOD.PrivacyCohortReport
SurveyRuntimeError = _MOD.SurveyRuntimeError
cohort_to_entity = _MOD.cohort_to_entity
invoke_survey_runtime = _MOD.invoke_survey_runtime
load_country_k_thresholds = _MOD.load_country_k_thresholds
load_fixture_cohorts = _MOD.load_fixture_cohorts
run_privacy_embedding_pipeline = _MOD.run_privacy_embedding_pipeline
validate_aggregated_cohort = _MOD.validate_aggregated_cohort

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "survey_cohorts.json"


def _make_stub_runtime(root: Path, *, sleep_sec: float = 0.0, bad_json: bool = False, fail_exit: bool = False) -> None:
    pkg = root / "src" / "survey_runtime"
    packs = root / "data" / "packs" / "us"
    pkg.mkdir(parents=True, exist_ok=True)
    packs.mkdir(parents=True, exist_ok=True)
    (packs / "rules.json").write_text(
        json.dumps({"rules": [{"id": "us-k", "metric": "k_anonymity", "threshold": 5}]}),
        encoding="utf-8",
    )
    (pkg / "__init__.py").write_text(
        f"""
import json, sys, time
from dataclasses import dataclass, field
@dataclass
class SurveyResponse:
    response_id: str
    survey_id: str
    demographics: dict
    scores: dict
@dataclass
class AggregatedCohort:
    demographics: dict
    respondent_count: int
    is_anonymized: bool
    average_scores: dict = field(default_factory=dict)
    redaction_reason: str = ""
    country: str = "us"
class PrivacyEnforcer:
    def __init__(self, country="us", packs_dir=None):
        self.country = country
        self.k_threshold = 5
    def evaluate_cohort(self, demographics, responses, is_special_category=False):
        if {sleep_sec} > 0:
            time.sleep({sleep_sec})
        if {fail_exit}:
            raise RuntimeError("boom")
        if {bad_json}:
            print("not-json"); sys.exit(0)
        k = 10 if is_special_category else self.k_threshold
        if len(responses) < k:
            return AggregatedCohort(demographics, len(responses), True, {{}}, f"below k={{k}}", self.country)
        avg = {{"engagement": round(sum(r.scores["engagement"] for r in responses)/len(responses), 2)}}
        return AggregatedCohort(demographics, len(responses), True, avg, "", self.country)
""",
        encoding="utf-8",
    )
    (pkg / "clickhouse.py").write_text(
        """
from dataclasses import dataclass
@dataclass
class QuerySpec:
    survey_id: str
    dimensions: list
    metrics: list
    k_threshold: int = 5
class ClickHouseCohortCompiler:
    def compile(self, spec):
        return f"SELECT count(*) FROM survey WHERE survey_id = '{spec.survey_id}' HAVING count(*) >= {spec.k_threshold}"
""",
        encoding="utf-8",
    )


def test_normal_fixture_batch_conservation():
    cohorts = load_fixture_cohorts(FIXTURE_PATH)
    report = run_privacy_embedding_pipeline(cohorts)
    assert isinstance(report, PrivacyCohortReport)
    assert report.rows_in == 8
    assert report.rows_embedded == 3
    assert report.rows_redacted == 2
    assert report.rows_rejected == 3
    assert report.rows_in == report.rows_embedded + report.rows_redacted + report.rows_rejected
    assert len(report.records) == 3
    assert report.elapsed_ms >= 0.0
    assert set(report.drift.keys()) == {"in", "nz", "us"}


def test_empty_and_malformed_inputs():
    empty = run_privacy_embedding_pipeline([])
    assert empty.rows_in == 0 and empty.rows_embedded == 0 and empty.rows_rejected == 0

    bad_cases = [
        "not-a-dict",
        {"survey_id": "s1", "country": "us", "demographics": {}, "respondent_count": 10, "is_anonymized": False, "average_scores": {"e": 4.0}},
        {"survey_id": "s1", "country": "in", "demographics": {"team": "ml"}, "respondent_count": 6, "is_anonymized": True, "average_scores": {"e": 4.0}},
        {"survey_id": "s1", "country": "us", "demographics": {}, "respondent_count": 8, "is_anonymized": True, "average_scores": {"e": float("nan")}},
    ]
    for item in bad_cases:
        ok, reason = validate_aggregated_cohort(item)
        assert not ok and len(reason) > 0


def test_boundary_exact_k_threshold():
    thresholds = {"us": 5, "in": 10}
    at_k = {
        "survey_id": "s-edge",
        "country": "us",
        "demographics": {"team": "infra"},
        "respondent_count": 5,
        "is_anonymized": True,
        "average_scores": {"engagement": 4.0},
        "redaction_reason": "",
    }
    below_k = dict(at_k, respondent_count=4)
    assert validate_aggregated_cohort(at_k, min_k_by_country=thresholds) == (True, "")
    ok_below, _ = validate_aggregated_cohort(below_k, min_k_by_country=thresholds)
    assert not ok_below
    ent = cohort_to_entity(at_k)
    assert ent.id == "s-edge:us:team=infra"


def test_runtime_subprocess_public_interface_and_failures(tmp_path):
    good = tmp_path / "good"
    _make_stub_runtime(good)
    thresholds = load_country_k_thresholds(good / "data" / "packs")
    assert thresholds == {"us": 5}

    responses = [{"response_id": f"r{i}", "demographics": {"team": "data"}, "scores": {"engagement": 4.5}} for i in range(6)]
    out = invoke_survey_runtime(good, "q4", "us", {"team": "data"}, responses)
    assert out["is_anonymized"] is True and out["respondent_count"] == 6 and "HAVING count(*) >= 5" in out["sql"]
    report = run_privacy_embedding_pipeline([out], min_k_by_country=thresholds)
    assert report.rows_embedded == 1

    with pytest.raises(SurveyRuntimeError):
        invoke_survey_runtime(tmp_path / "missing", "q4", "us", {"team": "data"}, responses)

    fail = tmp_path / "fail"
    _make_stub_runtime(fail, fail_exit=True)
    with pytest.raises(SurveyRuntimeError):
        invoke_survey_runtime(fail, "q4", "us", {"team": "data"}, responses)

    bad = tmp_path / "badjson"
    _make_stub_runtime(bad, bad_json=True)
    with pytest.raises(SurveyRuntimeError):
        invoke_survey_runtime(bad, "q4", "us", {"team": "data"}, responses)

    slow = tmp_path / "slow"
    _make_stub_runtime(slow, sleep_sec=0.3)
    with pytest.raises(SurveyRuntimeError):
        invoke_survey_runtime(slow, "q4", "us", {"team": "data"}, responses, timeout=0.05)


def test_conservation_and_determinism_property():
    cohorts = load_fixture_cohorts(FIXTURE_PATH)
    r1 = run_privacy_embedding_pipeline(cohorts)
    r2 = run_privacy_embedding_pipeline(cohorts)
    assert r1.rows_in == r1.rows_embedded + r1.rows_redacted + r1.rows_rejected
    assert [x["vector"] for x in r1.records] == [x["vector"] for x in r2.records]
    assert all(all(math.isfinite(v) for v in x["vector"]) for x in r1.records)


def test_runnable_example_cli():
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, "integrations/survey-analytics-privacy-runtime/example.py"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "rows_in=8 rows_embedded=3 rows_redacted=2 rows_rejected=3" in proc.stdout

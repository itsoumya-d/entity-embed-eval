"""End-to-end tests for the entity-eval agent skill CLI workflows."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from entity_embed_eval.cli import main

FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_agent_skill_embed_command(capsys):
    rc = main(["embed", "--text", "High refresh rate 144Hz monitor for gaming", "--tags", "gaming,hardware"])
    assert rc == 0
    p = json.loads(capsys.readouterr().out)
    assert p["dim"] == 64 and p["l2_norm"] == 1.0 and "gaming" in p["tags"] and len(p["vector"]) == 64


def test_agent_skill_compare_command(capsys):
    rc = main(["compare", "--text-a", "Kubernetes cluster devops", "--text-b", "Cloud container deployment", "--threshold", "0.20"])
    assert rc == 0
    p = json.loads(capsys.readouterr().out)
    assert p["is_match"] is True and p["similarity"] >= 0.20


def test_agent_skill_benchmark_command(capsys):
    rc = main(["benchmark", "--input", str(FIXTURES_DIR / "benchmark_sample.json"), "--threshold", "0.35"])
    assert rc == 0
    p = json.loads(capsys.readouterr().out)
    assert p["total_pairs"] == 3 and p["precision"] >= 0.80 and p["accuracy"] >= 0.80


def test_agent_skill_verify_command(capsys):
    rc = main(["verify", "--input", str(FIXTURES_DIR / "entity_sample.json")])
    assert rc == 0
    p = json.loads(capsys.readouterr().out)
    assert p["score"] == 100 and p["passed"] is True and len(p["checks"]) == 5


def test_agent_skill_repair_command(tmp_path, capsys):
    out_file = tmp_path / "repaired.json"
    rc = main(["repair", "--input", str(FIXTURES_DIR / "malformed_entity.json"), "--out", str(out_file)])
    assert rc == 0
    p = json.loads(capsys.readouterr().out)
    assert p["passed"] is True and p["final_score"] >= 80 and out_file.exists()


def test_agent_skill_invalid_input_error(capsys):
    assert main(["embed"]) == 1
    assert "Error" in capsys.readouterr().err


def test_agent_skill_missing_file_error(capsys):
    assert main(["benchmark", "--input", "/tmp/nonexistent_12345.json"]) == 1
    assert "Error" in capsys.readouterr().err


def test_agent_skill_cli_subprocess_invocation():
    res = subprocess.run([sys.executable, "-m", "entity_embed_eval.cli", "verify", "--input", str(FIXTURES_DIR / "entity_sample.json")], capture_output=True, text=True)
    assert res.returncode == 0 and json.loads(res.stdout)["passed"] is True

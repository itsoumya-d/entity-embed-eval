"""Offline tests for daily source watch and runtime freshness warnings."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from entity_embed_eval import check_source_freshness, load_watch_settings

_WATCH_PATH = Path(__file__).resolve().parent.parent / "scripts" / "watch.py"
_SPEC = importlib.util.spec_from_file_location("watch_script", _WATCH_PATH)
assert _SPEC and _SPEC.loader
watch_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(watch_script)


def _write_lock(path: Path, url: str, sha: str) -> None:
    path.write_text(
        json.dumps(
            {"sources": [{"country": "us", "topic": "hipaa", "source_url": url, "sha256": sha, "checked_on": "2026-12-01"}]}
        ),
        encoding="utf-8",
    )


def test_watch_writes_dated_file_on_one_line_change(tmp_path: Path) -> None:
    baseline_html = "<html><body><p>Rule alpha</p><p>Keep logs immutable.</p></body></html>"
    changed_html = "<html><body><p>Rule alpha</p><p>Keep logs encrypted and immutable.</p></body></html>"
    url = "https://example.gov/privacy"
    base_text = watch_script.strip_markup(baseline_html)
    base_hash = watch_script.hash_text(base_text)

    lock = tmp_path / "sources.lock.json"
    watch_dir = tmp_path / "watch"
    _write_lock(lock, url, base_hash)

    summary = watch_script.run_watch(
        lock,
        watch_dir,
        today="2026-12-02",
        fetcher=lambda _u: changed_html,
        previous_texts={url: base_text},
    )
    assert summary["changed"] == [url]
    dated = watch_dir / "us" / "2026-12-02.json"
    assert dated.is_file()
    payload = json.loads(dated.read_text(encoding="utf-8"))
    assert payload["old_hash"] == base_hash
    assert any("encrypted" in line for line in payload["changed_lines"])
    assert (watch_dir / "latest.json").is_file()


def test_watch_writes_nothing_when_source_unchanged(tmp_path: Path) -> None:
    html = "<html><body><p>Rule beta</p></body></html>"
    url = "https://example.gov/privacy"
    base_hash = watch_script.hash_text(watch_script.strip_markup(html))

    lock = tmp_path / "sources.lock.json"
    watch_dir = tmp_path / "watch"
    _write_lock(lock, url, base_hash)

    summary = watch_script.run_watch(lock, watch_dir, today="2026-12-02", fetcher=lambda _u: html)
    assert summary["changed"] == []
    assert not (watch_dir / "us" / "2026-12-02.json").exists()


def test_watch_exits_zero_and_logs_summary_on_network_failure(tmp_path: Path) -> None:
    lock = tmp_path / "sources.lock.json"
    watch_dir = tmp_path / "watch"
    _write_lock(lock, "https://example.gov/down", "abc123")

    def _timeout(_u: str) -> str:
        raise TimeoutError("connection timed out")

    summary = watch_script.run_watch(lock, watch_dir, today="2026-12-02", fetcher=_timeout)
    assert summary["changed"] == []
    assert len(summary["errors"]) == 1
    assert "TimeoutError" in summary["errors"][0]
    assert watch_script.main([str(tmp_path / "nonexistent.lock.json"), str(watch_dir)]) == 0


def test_runtime_freshness_warns_when_rules_older_than_latest_change(tmp_path: Path) -> None:
    watch_dir = tmp_path / "watch"
    watch_dir.mkdir(parents=True)
    (watch_dir / "latest.json").write_text(
        json.dumps({"us": {"url": "https://example.gov/privacy", "hash": "deadbeef", "changed_on": "2026-12-02"}}),
        encoding="utf-8",
    )
    country, tz_name = load_watch_settings()
    assert country == "us"
    assert tz_name

    with pytest.warns(UserWarning, match="predate upstream source change"):
        warns = check_source_freshness("us", rules_date="2026-11-01", watch_dir=watch_dir)
    assert len(warns) == 1
    assert check_source_freshness("us", rules_date="2026-12-02", watch_dir=watch_dir) == []


def test_watch_workflow_defines_daily_schedule_and_issue_trigger() -> None:
    wf = (Path(__file__).resolve().parent.parent / ".github" / "workflows" / "watch.yml").read_text(encoding="utf-8")
    assert "schedule:" in wf
    assert "cron:" in wf
    assert "gh issue create" in wf

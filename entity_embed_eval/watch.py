"""Runtime freshness check loading watch/latest.json using configured country and timezone."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings


def load_watch_settings(
    country: Optional[str] = None,
    timezone_name: Optional[str] = None,
) -> Tuple[str, str]:
    """Read country and timezone from arguments or env, defaulting timezone to local system tz."""
    resolved_country = (country or os.getenv("ENTITY_EVAL_COUNTRY") or "us").strip().lower()
    if timezone_name and timezone_name.strip():
        resolved_tz = timezone_name.strip()
    elif os.getenv("ENTITY_EVAL_TIMEZONE"):
        resolved_tz = os.environ["ENTITY_EVAL_TIMEZONE"].strip()
    else:
        resolved_tz = datetime.now().astimezone().tzname() or "UTC"
    return resolved_country, resolved_tz


def check_source_freshness(
    country: Optional[str] = None,
    timezone_name: Optional[str] = None,
    rules_date: str = "2026-11-01",
    watch_dir: Optional[Path] = None,
) -> List[str]:
    """Load watch/latest.json for the active country and warn if rules predate newest upstream change."""
    resolved_country, resolved_tz = load_watch_settings(country, timezone_name)
    root_watch = watch_dir or Path(__file__).resolve().parent.parent / "watch"
    latest_path = root_watch / "latest.json"
    if not latest_path.is_file():
        return []

    try:
        latest: Dict[str, Dict[str, str]] = json.loads(latest_path.read_text(encoding="utf-8"))
    except Exception:
        return []

    entry = latest.get(resolved_country)
    if not isinstance(entry, dict):
        return []

    changed_on = str(entry.get("changed_on", "")).strip()
    if changed_on and changed_on > rules_date:
        msg = (
            f"Compliance rules ({rules_date}) for '{resolved_country}' [tz={resolved_tz}] "
            f"predate upstream source change on {changed_on}: {entry.get('url', '')}"
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        return [msg]
    return []

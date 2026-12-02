#!/usr/bin/env python3
"""Daily source watcher checking sources.lock.json URLs without failing CI on unreachable hosts."""
from __future__ import annotations

from datetime import date, timezone
import difflib
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import sys
from typing import Callable, Dict, List, Optional
import urllib.request


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"script", "style"}:
            self._skip = False

    def handle_data(self, data: str) -> None:
        if not self._skip:
            stripped = data.strip()
            if stripped:
                self._parts.append(stripped)

    def text(self) -> str:
        return "\n".join(self._parts)


def strip_markup(raw_html: str) -> str:
    """Strip HTML tags and normalize non-empty text lines."""
    parser = _TextExtractor()
    parser.feed(raw_html)
    parser.close()
    return parser.text()


def hash_text(text: str) -> str:
    """Return canonical SHA-256 hex digest of stripped text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def default_fetcher(url: str, timeout: float = 15.0) -> str:
    """Fetch web page HTML with explicit timeout."""
    req = urllib.request.Request(url, headers={"User-Agent": "entity-embed-eval-watch/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def run_watch(
    lock_path: Path,
    watch_dir: Path,
    today: Optional[str] = None,
    fetcher: Callable[[str], str] = default_fetcher,
    previous_texts: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Check every source_url in sources.lock.json; write dated diff files only on hash changes."""
    today_str = today or date.today().isoformat()
    if not lock_path.is_file():
        return {"checked": 0, "changed": [], "errors": [f"Missing lock file: {lock_path}"]}

    try:
        lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {"checked": 0, "changed": [], "errors": [f"Invalid lock file: {exc}"]}

    sources = lock_data.get("sources", [])
    latest_path = watch_dir / "latest.json"
    latest: Dict[str, Dict[str, str]] = {}
    if latest_path.is_file():
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
        except Exception:
            latest = {}

    changed_urls: List[str] = []
    errors: List[str] = []
    prev_map = previous_texts or {}

    for entry in sources:
        url = str(entry.get("source_url", "")).strip()
        country = str(entry.get("country") or entry.get("topic") or "default").strip().lower()
        if not url:
            continue
        try:
            html = fetcher(url)
        except Exception as exc:
            errors.append(f"{url}: {type(exc).__name__}: {exc}")
            continue

        clean = strip_markup(html)
        new_hash = hash_text(clean)
        old_hash = latest.get(country, {}).get("hash") or str(entry.get("sha256", ""))

        if old_hash != new_hash:
            old_lines = prev_map.get(url, "").splitlines()
            new_lines = clean.splitlines()
            diff_lines = [
                line
                for line in difflib.unified_diff(old_lines, new_lines, lineterm="")
                if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))
            ]
            target_dir = watch_dir / country
            target_dir.mkdir(parents=True, exist_ok=True)
            diff_file = target_dir / f"{today_str}.json"
            diff_file.write_text(
                json.dumps(
                    {
                        "url": url,
                        "country": country,
                        "old_hash": old_hash,
                        "new_hash": new_hash,
                        "changed_lines": diff_lines,
                        "detected_at": f"{today_str}T00:00:00+00:00",
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            latest[country] = {"url": url, "hash": new_hash, "changed_on": today_str}
            latest_path.parent.mkdir(parents=True, exist_ok=True)
            latest_path.write_text(json.dumps(latest, indent=2) + "\n", encoding="utf-8")
            changed_urls.append(url)

    return {"checked": len(sources), "changed": changed_urls, "errors": errors}


def main(argv: Optional[List[str]] = None) -> int:
    root = Path(__file__).resolve().parent.parent
    lock = Path(argv[0]) if argv else root / "sources.lock.json"
    wdir = Path(argv[1]) if argv and len(argv) > 1 else root / "watch"
    summary = run_watch(lock, wdir, today=date.today().isoformat())
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""Adapter bridging entity-embed-eval with aeo_geo public HTTP and JSON crawl/audit schemas."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from entity_embed_eval.core import Entity, RepresentationEngine, cosine_similarity


class AeoGeoClientError(RuntimeError):
    """Raised when calling aeo_geo public endpoints or validating batch payloads fails."""


@dataclass(frozen=True)
class AeoGeoBridgeReport:
    """Calibrated document embedding and rewrite-lift report over an aeo_geo batch."""

    rows_in: int
    rows_indexed: int
    duplicates_skipped: int
    rows_rejected: int
    rewrite_cosine_lift: float
    elapsed_ms: float
    ranked_pages: List[Dict[str, Any]]
    rejected: List[Dict[str, Any]]


def validate_crawl_record(raw: Any, max_markdown_chars: int = 50000) -> Tuple[bool, str]:
    """Validate one page record against aeo_geo api/crawl-site.ts CrawlResult shape."""
    if not isinstance(raw, dict):
        return False, "page record must be a dict"
    url = raw.get("url")
    if not isinstance(url, str) or not url.strip():
        return False, "missing or empty url"
    markdown = raw.get("markdown")
    if not isinstance(markdown, str) or not markdown.strip():
        return False, "missing or empty markdown"
    if len(markdown) > max_markdown_chars:
        return False, f"markdown length {len(markdown)} exceeds max_markdown_chars={max_markdown_chars}"
    metadata = raw.get("metadata")
    if not isinstance(metadata, dict):
        return False, "metadata must be a dict"
    return True, ""


def fetch_aeo_crawl(base_url: str, target_url: str, timeout: float = 5.0) -> Dict[str, Any]:
    """Call public POST <base_url>/api/crawl-site endpoint without copying aeo_geo code."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise AeoGeoClientError("base_url must be a non-empty string")
    if not isinstance(target_url, str) or not target_url.strip():
        raise AeoGeoClientError("target_url must be a non-empty string")
    endpoint = f"{base_url.rstrip('/')}/api/crawl-site"
    req = urllib.request.Request(
        endpoint,
        data=json.dumps({"action": "SCRAPE", "url": target_url.strip()}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        host = urllib.parse.urlparse(endpoint).hostname
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.build_opener()
        )
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                raise AeoGeoClientError(f"aeo_geo returned HTTP {resp.status}")
            payload = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise AeoGeoClientError(f"failed invoking {endpoint}: {exc}") from exc
    ok, err = validate_crawl_record(payload)
    if not ok:
        raise AeoGeoClientError(f"invalid response from {endpoint}: {err}")
    return payload


def load_fixture_batch(path: str | Path) -> Dict[str, Any]:
    """Load an exported JSON batch matching aeo_geo crawl and audit schemas."""
    p = Path(path)
    if not p.is_file():
        raise AeoGeoClientError(f"fixture file not found: {path}")
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AeoGeoClientError(f"malformed fixture JSON {path}: {exc}") from exc


def run_aeo_geo_embedding_pipeline(
    batch: Dict[str, Any], max_markdown_chars: int = 50000
) -> AeoGeoBridgeReport:
    """Embed validated aeo_geo pages with RepresentationEngine and measure rewrite cosine lift."""
    t0 = time.perf_counter()
    if not isinstance(batch, dict):
        raise AeoGeoClientError("batch must be a dict")
    query_text = batch.get("targetQuery")
    if not isinstance(query_text, str) or not query_text.strip():
        raise AeoGeoClientError("targetQuery must be a non-empty string")
    pages = batch.get("pages")
    if not isinstance(pages, list) or len(pages) == 0:
        raise AeoGeoClientError("pages must be a non-empty list")

    engine = RepresentationEngine(dim=64)
    query_vec = engine.embed(Entity(id="target-query", text=query_text.strip(), entity_type="topic"))

    seen_urls: Set[str] = set()
    duplicates_skipped = 0
    ranked_pages: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for idx, page in enumerate(pages):
        ok, err = validate_crawl_record(page, max_markdown_chars=max_markdown_chars)
        if not ok:
            rejected.append({"index": idx, "url": page.get("url") if isinstance(page, dict) else None, "reason": err})
            continue
        url = page["url"].strip()
        if url in seen_urls:
            duplicates_skipped += 1
            continue
        seen_urls.add(url)
        doc_vec = engine.embed(Entity(id=url, text=page["markdown"].strip(), entity_type="post"))
        sim = round(float(cosine_similarity(query_vec, doc_vec)), 4)
        ranked_pages.append({"url": url, "pageType": page.get("pageType", "unknown"), "cosine_similarity": sim})

    ranked_pages.sort(key=lambda r: r["cosine_similarity"], reverse=True)

    lifts: List[float] = []
    for rw in batch.get("rewrites") or []:
        if isinstance(rw, dict) and isinstance(rw.get("original"), str) and isinstance(rw.get("rewrite"), str):
            orig_vec = engine.embed(Entity(id="orig", text=rw["original"], entity_type="post"))
            new_vec = engine.embed(Entity(id="rewrite", text=rw["rewrite"], entity_type="post"))
            lifts.append(float(cosine_similarity(query_vec, new_vec)) - float(cosine_similarity(query_vec, orig_vec)))
    mean_lift = round(sum(lifts) / len(lifts), 4) if lifts else 0.0

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return AeoGeoBridgeReport(
        rows_in=len(pages),
        rows_indexed=len(ranked_pages),
        duplicates_skipped=duplicates_skipped,
        rows_rejected=len(rejected),
        rewrite_cosine_lift=mean_lift,
        elapsed_ms=elapsed_ms,
        ranked_pages=ranked_pages,
        rejected=rejected,
    )

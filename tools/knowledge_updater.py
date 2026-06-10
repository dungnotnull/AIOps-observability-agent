"""
Research Paper Crawler — feeds SECOND-KNOWLEDGE-BRAIN.md weekly.

Sources:
  - ArXiv API: cs.DC, cs.LG, cs.NI categories (observability, anomaly, AIOps)
  - Semantic Scholar: NSDI + USENIX SREcon queries
  - GitHub Releases: Coroot + Prometheus changelogs
  - RSS feeds: Honeycomb, Lightstep engineering blogs

Schedule: Weekly Sunday 02:00 UTC (APScheduler)
"""

import asyncio
import hashlib
import json
import logging
import re
import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

try:
    import feedparser
    FEEDPARSER_AVAILABLE = True
except ImportError:
    FEEDPARSER_AVAILABLE = False

try:
    from apscheduler.schedulers.asyncio import AsyncIOScheduler
    APSCHEDULER_AVAILABLE = True
except ImportError:
    APSCHEDULER_AVAILABLE = False


ARXIV_CATEGORIES = ["cs.DC", "cs.LG", "cs.NI"]
ARXIV_KEYWORDS = [
    "anomaly detection", "AIOps", "observability", "root cause analysis",
    "SLO", "SLI", "microservices", "distributed systems", "time series",
    "LSTM", "Prophet", "forecasting", "incident management",
]

SEMANTIC_SCHOLAR_QUERIES = [
    "distributed systems anomaly detection NSDI",
    "SLO breach prediction machine learning",
    "AIOps root cause analysis microservices",
    "observability eBPF Kubernetes",
]

GITHUB_REPOS = [
    "coroot/coroot",
    "prometheus/prometheus",
    "open-telemetry/opentelemetry-collector",
]

RSS_FEEDS = [
    "https://www.honeycomb.io/blog/feed",
    "https://lightstep.com/blog/feed",
]


class KnowledgeUpdater:
    """
    Crawls research sources and appends new findings to SECOND-KNOWLEDGE-BRAIN.md.
    """

    def __init__(
        self,
        knowledge_brain_path: str | Path,
        db_path: str | Path | None = None,
    ):
        self.knowledge_brain_path = Path(knowledge_brain_path)
        self.db_path = db_path
        self._seen_hashes: set[str] = set()
        self._load_existing_hashes()

    def _load_existing_hashes(self):
        """Load known URL hashes to avoid duplicates."""
        if self.db_path:
            try:
                import sqlite3
                with sqlite3.connect(str(self.db_path)) as conn:
                    rows = conn.execute("SELECT url_hash FROM knowledge_hashes").fetchall()
                    self._seen_hashes = {r[0] for r in rows}
                logger.debug("Loaded %d existing knowledge hashes", len(self._seen_hashes))
            except Exception:
                pass

    def _hash_url(self, url: str) -> str:
        return hashlib.sha256(url.encode()).hexdigest()[:16]

    def _is_new(self, url: str) -> bool:
        h = self._hash_url(url)
        return h not in self._seen_hashes

    def _mark_seen(self, url: str, title: str = "", source: str = ""):
        h = self._hash_url(url)
        self._seen_hashes.add(h)
        if self.db_path:
            try:
                import sqlite3
                with sqlite3.connect(str(self.db_path)) as conn:
                    conn.execute(
                        "INSERT OR IGNORE INTO knowledge_hashes (url_hash, title, source) VALUES (?,?,?)",
                        (h, title, source),
                    )
            except Exception:
                pass

    async def run(self) -> int:
        """Run the full crawl pipeline. Returns number of new entries added."""
        logger.info("Starting knowledge crawl...")
        all_entries: list[dict[str, Any]] = []

        # Parallel crawl
        results = await asyncio.gather(
            self._crawl_arxiv(),
            self._crawl_semantic_scholar(),
            self._crawl_github_releases(),
            self._crawl_rss_feeds(),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, list):
                all_entries.extend(result)
            elif isinstance(result, Exception):
                logger.warning("Crawl source failed: %s", result)

        # Score and filter
        scored = [(self._score_entry(e), e) for e in all_entries if self._is_new(e.get("url", ""))]
        scored.sort(key=lambda x: x[0], reverse=True)
        top_entries = [e for _, e in scored[:10]]

        if not top_entries:
            logger.info("No new entries to add.")
            return 0

        # Append to SECOND-KNOWLEDGE-BRAIN.md
        self._append_to_knowledge_brain(top_entries)

        # Mark as seen
        for e in top_entries:
            self._mark_seen(e.get("url", ""), e.get("title", ""), e.get("source", ""))

        logger.info("Knowledge update complete: %d new entries added.", len(top_entries))
        return len(top_entries)

    async def _crawl_arxiv(self) -> list[dict]:
        """Fetch recent papers from ArXiv API for target categories."""
        entries = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=90)

        for cat in ARXIV_CATEGORIES:
            url = (
                f"http://export.arxiv.org/api/query?"
                f"search_query=cat:{cat}+AND+({'+OR+'.join(kw.replace(' ', '+') for kw in ARXIV_KEYWORDS[:5])})"
                f"&sortBy=submittedDate&sortOrder=descending&max_results=10"
            )
            try:
                data = await asyncio.get_event_loop().run_in_executor(
                    None, self._fetch_url, url
                )
                parsed = self._parse_arxiv_response(data, cutoff)
                entries.extend(parsed)
                logger.debug("ArXiv %s: %d papers", cat, len(parsed))
            except Exception as exc:
                logger.warning("ArXiv crawl failed for %s: %s", cat, exc)

        return entries

    def _parse_arxiv_response(self, xml_text: str, cutoff: datetime) -> list[dict]:
        """Parse ArXiv Atom XML response."""
        entries = []
        entry_blocks = re.findall(r'<entry>(.*?)</entry>', xml_text, re.DOTALL)
        for block in entry_blocks:
            title = re.search(r'<title>(.*?)</title>', block, re.DOTALL)
            summary = re.search(r'<summary>(.*?)</summary>', block, re.DOTALL)
            link = re.search(r'<id>(.*?)</id>', block)
            published = re.search(r'<published>(.*?)</published>', block)
            authors_raw = re.findall(r'<name>(.*?)</name>', block)

            if not (title and link):
                continue

            pub_str = published.group(1).strip() if published else ""
            try:
                pub_date = datetime.fromisoformat(pub_str.replace("Z", "+00:00"))
                if pub_date < cutoff:
                    continue
            except ValueError:
                pass

            entries.append({
                "title": re.sub(r'\s+', ' ', title.group(1)).strip(),
                "abstract": re.sub(r'\s+', ' ', summary.group(1)).strip() if summary else "",
                "url": link.group(1).strip(),
                "authors": authors_raw[:3],
                "published": pub_str,
                "source": "arxiv",
                "type": "research_paper",
            })
        return entries

    async def _crawl_semantic_scholar(self) -> list[dict]:
        """Query Semantic Scholar API for observability research."""
        entries = []
        for query in SEMANTIC_SCHOLAR_QUERIES[:2]:  # limit API calls
            url = (
                "https://api.semanticscholar.org/graph/v1/paper/search?"
                f"query={urllib.request.quote(query)}&limit=5"
                "&fields=title,abstract,year,authors,externalIds,url"
            )
            try:
                data = await asyncio.get_event_loop().run_in_executor(
                    None, self._fetch_json, url
                )
                for paper in data.get("data", []):
                    if not paper.get("title"):
                        continue
                    paper_url = paper.get("url") or f"https://www.semanticscholar.org/paper/{paper.get('paperId', '')}"
                    entries.append({
                        "title": paper.get("title", ""),
                        "abstract": (paper.get("abstract") or "")[:300],
                        "url": paper_url,
                        "authors": [a.get("name", "") for a in paper.get("authors", [])[:3]],
                        "published": str(paper.get("year", "")),
                        "source": "semantic_scholar",
                        "type": "research_paper",
                    })
            except Exception as exc:
                logger.warning("Semantic Scholar query failed: %s", exc)
        return entries

    async def _crawl_github_releases(self) -> list[dict]:
        """Fetch latest GitHub release notes for tracked repos."""
        entries = []
        for repo in GITHUB_REPOS:
            url = f"https://api.github.com/repos/{repo}/releases/latest"
            try:
                data = await asyncio.get_event_loop().run_in_executor(
                    None, self._fetch_json, url
                )
                if data.get("html_url"):
                    entries.append({
                        "title": f"{repo} release: {data.get('tag_name', 'latest')}",
                        "abstract": (data.get("body") or "")[:300],
                        "url": data["html_url"],
                        "authors": [],
                        "published": data.get("published_at", ""),
                        "source": "github_releases",
                        "type": "release_notes",
                    })
            except Exception as exc:
                logger.debug("GitHub release fetch failed for %s: %s", repo, exc)
        return entries

    async def _crawl_rss_feeds(self) -> list[dict]:
        """Fetch posts from engineering blog RSS feeds."""
        if not FEEDPARSER_AVAILABLE:
            return []
        entries = []
        for feed_url in RSS_FEEDS:
            try:
                feed = await asyncio.get_event_loop().run_in_executor(
                    None, feedparser.parse, feed_url
                )
                for entry in feed.entries[:3]:
                    entries.append({
                        "title": entry.get("title", ""),
                        "abstract": re.sub(r'<[^>]+>', '', entry.get("summary", ""))[:300],
                        "url": entry.get("link", ""),
                        "authors": [entry.get("author", "")],
                        "published": entry.get("published", ""),
                        "source": "engineering_blog",
                        "type": "blog_post",
                    })
            except Exception as exc:
                logger.debug("RSS feed failed for %s: %s", feed_url, exc)
        return entries

    def _score_entry(self, entry: dict) -> float:
        """Score entry by recency (0.6) × keyword relevance (0.4)."""
        # Recency score
        recency = 0.5
        try:
            pub_str = entry.get("published", "")
            if pub_str:
                from dateutil import parser as dp
                pub_date = dp.parse(pub_str).replace(tzinfo=timezone.utc) if "+" not in pub_str and "Z" not in pub_str else dp.parse(pub_str)
                age_days = (datetime.now(timezone.utc) - pub_date).days
                recency = max(0, 1.0 - age_days / 90.0)
        except Exception:
            pass

        # Relevance score: count keyword matches in title + abstract
        text = (entry.get("title", "") + " " + entry.get("abstract", "")).lower()
        matches = sum(1 for kw in ARXIV_KEYWORDS if kw.lower() in text)
        relevance = min(1.0, matches / 5.0)

        return 0.6 * recency + 0.4 * relevance

    def _append_to_knowledge_brain(self, entries: list[dict]):
        """Append new entries to SECOND-KNOWLEDGE-BRAIN.md."""
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        new_lines = [
            f"\n| {today} | Knowledge Crawler | {len(entries)} new entries | Auto-crawled from ArXiv/Semantic Scholar/GitHub/blogs |\n"
        ]

        papers = [e for e in entries if e.get("type") == "research_paper"]
        releases = [e for e in entries if e.get("type") == "release_notes"]
        blogs = [e for e in entries if e.get("type") == "blog_post"]

        if papers:
            new_lines.append(f"\n### New Research Papers — {today}\n")
            for p in papers:
                authors = ", ".join(p.get("authors", [])[:3]) or "Unknown"
                new_lines.append(
                    f"| {p.get('title', 'N/A')} | {authors} | {p.get('published', 'N/A')[:4]} | "
                    f"{p.get('source', 'N/A').title()} | [{p.get('url', '#')}]({p.get('url', '#')}) | "
                    f"{p.get('abstract', 'N/A')[:100]}... | AIOps/Observability |\n"
                )

        if releases:
            new_lines.append(f"\n### Release Notes — {today}\n")
            for r in releases:
                new_lines.append(
                    f"- **{r.get('title', 'N/A')}**: {r.get('abstract', 'N/A')[:150]} "
                    f"[Link]({r.get('url', '#')})\n"
                )

        if blogs:
            new_lines.append(f"\n### Engineering Blog Posts — {today}\n")
            for b in blogs:
                new_lines.append(
                    f"- **{b.get('title', 'N/A')}**: {b.get('abstract', 'N/A')[:150]} "
                    f"[Link]({b.get('url', '#')})\n"
                )

        with open(self.knowledge_brain_path, "a", encoding="utf-8") as f:
            f.writelines(new_lines)

    def _fetch_url(self, url: str) -> str:
        req = urllib.request.Request(url, headers={"User-Agent": "coroot-enhanced/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode("utf-8")

    def _fetch_json(self, url: str) -> dict:
        return json.loads(self._fetch_url(url))

    def start_scheduler(self):
        """Start APScheduler for weekly Sunday 02:00 UTC crawl."""
        if not APSCHEDULER_AVAILABLE:
            logger.warning("APScheduler not available — manual run only")
            return
        scheduler = AsyncIOScheduler()
        scheduler.add_job(self.run, "cron", day_of_week="sun", hour=2, minute=0)
        scheduler.start()
        logger.info("Knowledge updater scheduled: weekly Sunday 02:00 UTC")
        return scheduler


if __name__ == "__main__":
    ROOT = Path(__file__).parent.parent
    updater = KnowledgeUpdater(
        knowledge_brain_path=ROOT / "SECOND-KNOWLEDGE-BRAIN.md",
        db_path=ROOT / "data" / "memory.db",
    )
    added = asyncio.run(updater.run())
    print(f"Done. {added} new entries added.")

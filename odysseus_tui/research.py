"""Deep research: plan searches, read sources, take notes, write a cited report.

Every model step goes through `complete(prompt, system) -> str`, so research
runs on whatever model the chat uses (and its token cost is counted there).
"""
from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from typing import Awaitable, Callable
from urllib.parse import urlparse

Complete = Callable[[str, str], Awaitable[str]]
Search = Callable[[str], Awaitable[list[dict]]]
Fetch = Callable[[str], Awaitable[tuple[str, str, str]]]
Status = Callable[[str], None]

SOURCES_PER_ROUND = 5
PAGE_CHARS = 8000

PLAN_SYSTEM = "You plan web research. Reply with a JSON array of strings and nothing else."
NOTES_SYSTEM = "You extract facts for a research report. Be concise and factual; never invent anything."
WRITE_SYSTEM = (
    "You write research reports in Markdown from numbered source notes. Cite every factual claim with the "
    "source number in square brackets, like [2] or [1][3]. Use only the notes; say so where they disagree or "
    "leave a question open. Write in the language of the research question. Do not add a sources list."
)


def parse_queries(text: str, limit: int) -> list[str]:
    """Search queries from a model reply: a JSON array, or failing that one per line."""
    match = re.search(r"\[.*\]", text, re.S)
    queries = None
    if match:
        try:
            queries = json.loads(match.group(0))  # an empty array means "nothing more to search"
        except ValueError:
            queries = None
    if not isinstance(queries, list):
        queries = [re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip(' "') for line in text.splitlines()]
    seen, out = set(), []
    for q in queries:
        q = str(q).strip()
        if q and q.lower() not in seen and len(q) < 200:
            seen.add(q.lower())
            out.append(q)
    return out[:limit]


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:60] or "research"


async def run_research(topic: str, depth: int, complete: Complete, search: Search, fetch: Fetch,
                       status: Status = lambda s: None) -> tuple[str, list[dict]]:
    """Returns (report markdown with a Sources section, sources)."""
    sources: list[dict] = []  # {n, url, title, notes}
    seen_urls: set[str] = set()
    status("planning searches")
    queries = parse_queries(await complete(
        f"Research question: {topic}\n\nWrite 3 to 5 web search queries that together cover this question "
        f"well (different angles, include the current year if recency matters). Today is {time.strftime('%Y-%m-%d')}.",
        PLAN_SYSTEM), 5) or [topic]

    for round_no in range(1, depth + 1):
        status(f"round {round_no}/{depth}: searching {len(queries)} quer{'y' if len(queries) == 1 else 'ies'}")
        candidates: list[dict] = []
        for results in await asyncio.gather(*(search(q) for q in queries), return_exceptions=True):
            if isinstance(results, Exception):
                continue
            for r in results:
                url = r.get("url", "")
                host = urlparse(url).netloc
                if url and url not in seen_urls and host:
                    seen_urls.add(url)
                    candidates.append(r)
        # Prefer variety: at most two pages per site per round.
        picked, per_host = [], {}
        for r in candidates:
            host = urlparse(r["url"]).netloc
            if per_host.get(host, 0) < 2:
                per_host[host] = per_host.get(host, 0) + 1
                picked.append(r)
            if len(picked) == SOURCES_PER_ROUND:
                break

        status(f"round {round_no}/{depth}: reading {len(picked)} pages")
        pages = await asyncio.gather(*(fetch(r["url"]) for r in picked), return_exceptions=True)
        for r, page in zip(picked, pages):
            if isinstance(page, Exception):
                text, url, title = r.get("description", ""), r["url"], r.get("title", "")
            else:
                url, title, text = page
                title = title or r.get("title", "")
            if not text.strip():
                continue
            status(f"round {round_no}/{depth}: notes on source {len(sources) + 1} ({urlparse(url).netloc})")
            notes = await complete(
                f"Research question: {topic}\n\nSource: {title}\n{url}\n\n---\n{text}\n---\n\n"
                "List the facts from this source that help answer the question, as short bullet points "
                "(at most 10). Keep numbers, dates and names exact. If nothing is relevant, reply NONE.",
                NOTES_SYSTEM)
            if notes.strip().upper().startswith("NONE"):
                continue
            sources.append({"n": len(sources) + 1, "url": url, "title": title or url, "notes": notes.strip()})

        if round_no < depth and sources:
            status(f"round {round_no}/{depth}: looking for gaps")
            known = "\n\n".join(f"[{s['n']}] {s['title']}\n{s['notes']}" for s in sources)
            queries = parse_queries(await complete(
                f"Research question: {topic}\n\nNotes so far:\n{known}\n\nWhat important parts of the question "
                "are still unanswered or need confirming? Write up to 3 new web search queries for them, or an "
                "empty array if the notes already cover it.", PLAN_SYSTEM), 3)
            if not queries:
                break

    if not sources:
        return f"# {topic}\n\nNo usable sources were found for this question.", []
    status(f"writing the report from {len(sources)} sources")
    known = "\n\n".join(f"[{s['n']}] {s['title']} — {s['url']}\n{s['notes']}" for s in sources)
    report = await complete(
        f"Research question: {topic}\n\nSource notes:\n\n{known}\n\nWrite the report: a title, a short direct "
        "answer first, then the details in sections. Cite sources as [n].", WRITE_SYSTEM)
    report = report.strip()
    if not report.startswith("#"):
        report = f"# {topic}\n\n{report}"
    report += "\n\n## Sources\n\n" + "\n".join(f"{s['n']}. [{s['title']}]({s['url']})" for s in sources)
    return report, sources


class ResearchLibrary:
    """Reports saved as Markdown files, newest first."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def save(self, topic: str, report: str, model: str) -> Path:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{time.strftime('%Y-%m-%d-%H%M')}-{slugify(topic)}.md"
        header = f"<!-- topic: {topic} | model: {model} | {time.strftime('%Y-%m-%d %H:%M')} -->\n"
        path.write_text(header + report)
        return path

    def list(self) -> list[Path]:
        return sorted(self.root.glob("*.md"), reverse=True) if self.root.exists() else []

    def read(self, name: str) -> tuple[Path, str] | None:
        matches = [p for p in self.list() if p.stem == name or p.name == name or name in p.stem]
        if len(matches) != 1:
            return None
        text = matches[0].read_text()
        return matches[0], re.sub(r"^<!--.*?-->\n", "", text, count=1)

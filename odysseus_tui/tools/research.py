"""research / research_library: deep web research with saved, cited reports."""
from __future__ import annotations

from ..research import ResearchLibrary, run_research
from . import Tool, ToolError, clip, params
from .web import brave_search, fetch_page


def research_tools(http, brave_key: str, library: ResearchLibrary, complete, status, model_name) -> list[Tool]:
    async def search(query: str) -> list[dict]:
        data = await brave_search(http, brave_key, query, 6)
        return (data.get("web") or {}).get("results") or []

    async def fetch(url: str):
        from ..research import PAGE_CHARS
        return await fetch_page(http, url, PAGE_CHARS)

    async def research(args: dict) -> str:
        depth = max(1, min(int(args.get("depth") or 1), 3))
        report, sources = await run_research(args["topic"], depth, complete, search, fetch, status)
        if not sources:
            raise ToolError("no usable sources were found; try rephrasing the topic")
        path = library.save(args["topic"], report, model_name())
        return clip(f"Report saved to the research library as {path.stem} ({len(sources)} sources). "
                    f"Present it to the user, keeping the [n] citations and the Sources list.\n\n{report}", 30000)

    async def research_library(args: dict) -> str:
        if args["action"] == "list":
            return "\n".join(p.stem for p in library.list()[:50]) or "No saved research reports."
        if not args.get("name"):
            raise ToolError("read needs name (from list)")
        found = library.read(args["name"])
        if found is None:
            raise ToolError(f"no single report matches {args['name']!r}")
        return clip(found[1], 30000)

    return [
        Tool("research",
             "Deep research: plans searches, reads several web sources and writes a cited report (saved to the "
             "user's research library). Slow and uses many model calls; use it when the user asks for research, a "
             "comparison or a thorough answer, and web_search for quick facts. depth 1 = one round (~5 sources), "
             "2-3 = follow-up rounds for gaps.",
             params(["topic"], topic={"type": "string", "description": "The research question, specific and complete"},
                    depth={"type": "integer", "description": "1-3 (default 1)"}),
             research),
        Tool("research_library", "List or read saved research reports.",
             params(["action"], action={"type": "string", "enum": ["list", "read"]},
                    name={"type": "string", "description": "Report name from list (for read)"}),
             research_library),
    ]

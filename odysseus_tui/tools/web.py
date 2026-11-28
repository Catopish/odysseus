"""web_search (Brave Search API) and web_fetch."""
from __future__ import annotations

import asyncio
import html
import ipaddress
import re
import socket
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import httpx

from . import Tool, ToolError, clip, params

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
FRESHNESS = {"day": "pd", "week": "pw", "month": "pm", "year": "py"}
USER_AGENT = "Mozilla/5.0 (compatible; odysseus-tui)"
_TAGS = re.compile(r"<[^>]+>")


def _strip(text: str) -> str:
    return html.unescape(_TAGS.sub("", text or "")).strip()


def format_brave(data: dict) -> str:
    results = (data.get("web") or {}).get("results") or []
    if not results:
        return "No results."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. {_strip(r.get('title', ''))}\n   {r.get('url', '')}")
        meta = " · ".join(x for x in (r.get("age", ""), _strip(r.get("description", ""))) if x)
        if meta:
            lines.append(f"   {meta}")
        for extra in (r.get("extra_snippets") or [])[:2]:
            lines.append(f"   … {_strip(extra)}")
    return "\n".join(lines)


class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "template", "iframe", "head"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre", "blockquote", "table"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "li":
            self.parts.append("- ")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        elif tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(markup: str) -> tuple[str, str]:
    parser = _TextExtractor()
    parser.feed(markup)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return parser.title.strip(), "\n".join(line.strip() for line in text.splitlines()).strip()


async def _check_public(url: str) -> None:
    """Refuse URLs that resolve to this machine or the private network, so a
    page the model read cannot steer it into local services."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ToolError("only http(s) URLs can be fetched")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(parsed.hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror as e:
        raise ToolError(f"could not resolve {parsed.hostname}") from e
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise ToolError(f"{parsed.hostname} is a private or local address; not fetching it")


async def brave_search(http: httpx.AsyncClient, brave_key: str, query: str, count: int = 8,
                       freshness: str = "") -> dict:
    """Raw Brave Search response for one query."""
    params_ = {"q": query, "count": max(1, min(count, 20))}
    if freshness:
        params_["freshness"] = FRESHNESS[freshness]
    r = await http.get(BRAVE_URL, params=params_, timeout=20,
                       headers={"Accept": "application/json", "X-Subscription-Token": brave_key})
    if r.status_code in (401, 403):
        raise ToolError("Brave rejected the API key")
    if r.status_code == 429:
        raise ToolError("Brave rate limit reached; wait a moment before searching again")
    if r.status_code >= 400:
        raise ToolError(f"Brave search failed: HTTP {r.status_code}")
    return r.json()


async def fetch_page(http: httpx.AsyncClient, url: str, limit: int, check_url=_check_public) -> tuple[str, str, str]:
    """(final url, title, readable text) for an HTML or text page, following safe redirects."""
    for _ in range(6):
        await check_url(url)
        r = await http.get(url, headers={"User-Agent": USER_AGENT}, timeout=25, follow_redirects=False)
        if r.is_redirect and r.headers.get("location"):
            url = urljoin(url, r.headers["location"])
            continue
        break
    else:
        raise ToolError("too many redirects")
    if r.status_code >= 400:
        raise ToolError(f"HTTP {r.status_code} fetching {url}")
    ctype = r.headers.get("content-type", "").lower()
    if "html" in ctype or (not ctype and r.text.lstrip().startswith("<")):
        title, text = html_to_text(r.text)
        return url, title, clip(text, limit)
    if ctype.startswith("text/") or "json" in ctype or "xml" in ctype:
        return url, "", clip(r.text, limit)
    raise ToolError(f"cannot read {ctype or 'this content type'} (only HTML and text)")


def web_tools(http: httpx.AsyncClient, brave_key: str, check_url=_check_public) -> list[Tool]:
    async def web_search(args: dict) -> str:
        return format_brave(await brave_search(http, brave_key, args["query"], int(args.get("count") or 8),
                                               args.get("freshness") or ""))

    async def web_fetch(args: dict) -> str:
        limit = max(1000, min(int(args.get("max_chars") or 12000), 40000))
        url, title, text = await fetch_page(http, args["url"], limit, check_url)
        return (f"# {title}\n{url}\n\n" if title else f"{url}\n\n") + text

    tools = [
        Tool(
            "web_fetch",
            "Fetch a web page by URL and return its readable text. Use after web_search to read a result in full.",
            params(["url"], url={"type": "string", "description": "http(s) URL"},
                   max_chars={"type": "integer", "description": "Maximum characters to return (default 12000)"}),
            web_fetch,
        )
    ]
    if brave_key:
        tools.insert(0, Tool(
            "web_search",
            "Search the web with Brave Search. Returns titles, URLs and snippets. Use for anything current or "
            "that you are unsure about, then cite the URLs you rely on.",
            params(
                ["query"],
                query={"type": "string", "description": "Search query"},
                count={"type": "integer", "description": "Number of results, 1-20 (default 8)"},
                freshness={"type": "string", "enum": list(FRESHNESS), "description": "Only results from the last day/week/month/year"},
            ),
            web_search,
        ))
    return tools

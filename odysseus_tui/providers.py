"""Streaming clients for the model servers the TUI talks to directly.

Every provider yields the same `Delta` events, so the UI never cares whether a
reply came from Ollama, llama.cpp, an OpenAI-compatible API or Anthropic.
"""
from __future__ import annotations

import asyncio
import json
import re
import uuid
from dataclasses import dataclass
from typing import AsyncIterator

import httpx

from .config import Endpoint

# Probed on startup and whenever the model picker opens.
LOCAL_SERVERS = (
    ("Ollama", "ollama", "http://localhost:11434"),
    ("llama.cpp", "openai", "http://localhost:8080/v1"),
    ("LM Studio", "openai", "http://localhost:1234/v1"),
)

# Local models can take minutes to load before the first token arrives.
STREAM_TIMEOUT = httpx.Timeout(10.0, read=600.0)

# Models that accept the server-side refusal fallback on the Claude API.
ANTHROPIC_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


class ProviderError(Exception):
    pass


@dataclass
class Delta:
    kind: str  # text | reasoning | tool_call | usage | raw | notice
    text: str = ""
    data: dict | None = None


class ThinkSplitter:
    """Separate inline <think>...</think> reasoning from answer text.

    Models served without a reasoning parser (common with llama.cpp) emit their
    chain of thought inline; tags can be split across stream chunks.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf = ""
        self.inside = False

    def _kind(self) -> str:
        return "reasoning" if self.inside else "text"

    def feed(self, chunk: str) -> list[tuple[str, str]]:
        self.buf += chunk
        out: list[tuple[str, str]] = []
        while True:
            tag = self.CLOSE if self.inside else self.OPEN
            i = self.buf.find(tag)
            if i >= 0:
                if i:
                    out.append((self._kind(), self.buf[:i]))
                self.buf = self.buf[i + len(tag):]
                self.inside = not self.inside
                continue
            hold = next((k for k in range(len(tag) - 1, 0, -1) if self.buf.endswith(tag[:k])), 0)
            emit = self.buf[: len(self.buf) - hold]
            if emit:
                out.append((self._kind(), emit))
            self.buf = self.buf[len(self.buf) - hold:]
            return out

    def flush(self) -> list[tuple[str, str]]:
        out = [(self._kind(), self.buf)] if self.buf else []
        self.buf = ""
        return out


def _headers(ep: Endpoint) -> dict:
    return {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}


def _error_text(body: bytes, status: int, request_id: str = "") -> str:
    suffix = f" (request id {request_id})" if request_id else ""
    try:
        data = json.loads(body)
    except ValueError:
        text = body.decode(errors="replace").strip()
        return (f"HTTP {status}: {text[:300]}" if text else f"HTTP {status}") + suffix
    err = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(err, dict):
        err = err.get("message") or json.dumps(err)
    return f"HTTP {status}: {err}{suffix}"


def _request_id(r: httpx.Response) -> str:
    return r.headers.get("x-request-id") or r.headers.get("request-id") or ""


# Conversation messages are stored provider-neutral:
#   {"role": "user" | "assistant", "content": str}
#   assistant turns may add "tool_calls": [{"id", "name", "arguments": dict}]
#   {"role": "tool", "tool_call_id", "name", "content", "is_error"?}
# and are converted to each wire format here.

_TOOLS_UNSUPPORTED = re.compile(r"(does not support tools|tools? (param|parameter)s? requires|--jinja|tool.{0,40}not supported)", re.I)


def tools_unsupported(error: str) -> bool:
    return bool(_TOOLS_UNSUPPORTED.search(error))


def _call_id() -> str:
    return f"call_{uuid.uuid4().hex[:16]}"


def _parse_arguments(raw) -> dict | str:
    if isinstance(raw, dict):
        return raw
    if not raw or not str(raw).strip():
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return str(raw)
    return value if isinstance(value, dict) else str(raw)


def _openai_messages(messages: list[dict], system: str) -> list[dict]:
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": m.get("content") or "",
                "tool_calls": [
                    {"id": c["id"], "type": "function",
                     "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    for c in m["tool_calls"]
                ],
            })
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _ollama_messages(messages: list[dict], system: str) -> list[dict]:
    out = [{"role": "system", "content": system}] if system else []
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
        elif m["role"] == "assistant":
            msg = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                msg["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}} for c in m["tool_calls"]]
            if m.get("reasoning"):
                # Reasoning models (gpt-oss especially) lose the thread mid tool chain
                # without their earlier thinking, e.g. garbling arguments.
                msg["thinking"] = m["reasoning"]
            out.append(msg)
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _function_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function", "function": t} for t in tools]


async def list_models(client: httpx.AsyncClient, ep: Endpoint, timeout: float = 10.0) -> list[str]:
    if ep.models:
        return list(ep.models)
    if ep.kind == "anthropic":
        sdk = _anthropic_client(ep)
        return [m.id async for m in sdk.models.list()]
    if ep.kind == "ollama":
        r = await client.get(f"{ep.url}/api/tags", timeout=timeout)
        r.raise_for_status()
        data = r.json()
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            raise ProviderError("not an Ollama /api/tags response")
        return sorted(str(m["name"]) for m in data["models"] if isinstance(m, dict) and m.get("name"))
    r = await client.get(f"{ep.url}/models", headers=_headers(ep), timeout=timeout)
    r.raise_for_status()
    data = r.json()
    items = data.get("data") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise ProviderError("not an OpenAI-compatible /models response")
    return sorted(str(m["id"]) for m in items if isinstance(m, dict) and m.get("id"))


async def detect_local(client: httpx.AsyncClient, skip_urls: set[str] = frozenset()) -> list[Endpoint]:
    """Return the local servers that answer like a model server.

    A port being open is not enough: something else (e.g. a SearXNG container
    on :8080) may own it, so the models listing has to parse.
    """

    async def probe(name: str, kind: str, url: str) -> Endpoint | None:
        if url in skip_urls:
            return None
        ep = Endpoint(name=name, kind=kind, url=url, local=True)
        try:
            await list_models(client, ep, timeout=1.5)
        except (httpx.HTTPError, ValueError, ProviderError):
            return None
        return ep

    found = await asyncio.gather(*(probe(*s) for s in LOCAL_SERVERS))
    return [ep for ep in found if ep]


async def stream_chat(
    client: httpx.AsyncClient,
    ep: Endpoint,
    model: str,
    messages: list[dict],
    system: str = "",
    max_tokens: int = 64000,
    tools: list[dict] | None = None,
) -> AsyncIterator[Delta]:
    """Stream one model turn. `tools` are neutral {"name", "description",
    "parameters"} schemas; requested calls arrive as "tool_call" deltas at the
    end of the turn."""
    if ep.kind == "ollama":
        gen = _stream_ollama(client, ep, model, messages, system, tools)
    elif ep.kind == "anthropic":
        gen = _stream_anthropic(ep, model, messages, system, max_tokens, tools)
    else:
        gen = _stream_openai(client, ep, model, messages, system, tools)
    async for delta in gen:
        yield delta


async def _stream_openai(client, ep, model, messages, system, tools) -> AsyncIterator[Delta]:
    body = {
        "model": model,
        "messages": _openai_messages(messages, system),
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = _function_tools(tools)
    if ep.max_tokens:
        body["max_tokens"] = ep.max_tokens
    splitter = ThinkSplitter()
    calls: dict[int, dict] = {}
    async with client.stream(
        "POST", f"{ep.url}/chat/completions", json=body, headers=_headers(ep), timeout=STREAM_TIMEOUT
    ) as r:
        if r.status_code >= 400:
            raise ProviderError(_error_text(await r.aread(), r.status_code, _request_id(r)))
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            if chunk.get("error"):
                err = chunk["error"]
                raise ProviderError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
            if chunk.get("usage"):
                u = chunk["usage"]
                cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                yield Delta("usage", data={"input": u.get("prompt_tokens"), "output": u.get("completion_tokens"),
                                           "cached": cached})
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if isinstance(reasoning, str) and reasoning:
                    yield Delta("reasoning", reasoning)
                if delta.get("content"):
                    for kind, text in splitter.feed(delta["content"]):
                        yield Delta(kind, text)
                for tc in delta.get("tool_calls") or []:
                    call = calls.setdefault(tc.get("index", len(calls)), {"id": "", "name": "", "args": ""})
                    call["id"] = tc.get("id") or call["id"]
                    fn = tc.get("function") or {}
                    call["name"] = call["name"] or fn.get("name") or ""
                    if isinstance(fn.get("arguments"), dict):
                        call["args"] = fn["arguments"]
                    elif fn.get("arguments"):
                        call["args"] += fn["arguments"]
    for kind, text in splitter.flush():
        yield Delta(kind, text)
    for index in sorted(calls):
        c = calls[index]
        yield Delta("tool_call", data={"id": c["id"] or _call_id(), "name": c["name"], "arguments": _parse_arguments(c["args"])})


async def _stream_ollama(client, ep, model, messages, system, tools) -> AsyncIterator[Delta]:
    body = {"model": model, "messages": _ollama_messages(messages, system), "stream": True}
    if ep.context:
        # Ollama's default 4096-token context silently truncates longer chats.
        body["options"] = {"num_ctx": ep.context}
    if tools:
        body["tools"] = _function_tools(tools)
    splitter = ThinkSplitter()
    calls: list[dict] = []
    async with client.stream("POST", f"{ep.url}/api/chat", json=body, timeout=STREAM_TIMEOUT) as r:
        if r.status_code >= 400:
            raise ProviderError(_error_text(await r.aread(), r.status_code))
        async for line in r.aiter_lines():
            if not line.strip():
                continue
            try:
                chunk = json.loads(line)
            except ValueError:
                continue
            if chunk.get("error"):
                raise ProviderError(str(chunk["error"]))
            msg = chunk.get("message") or {}
            if msg.get("thinking"):
                yield Delta("reasoning", msg["thinking"])
            if msg.get("content"):
                for kind, text in splitter.feed(msg["content"]):
                    yield Delta(kind, text)
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                calls.append({"id": tc.get("id") or _call_id(), "name": fn.get("name", ""),
                              "arguments": _parse_arguments(fn.get("arguments"))})
            if chunk.get("done"):
                usage = {"input": chunk.get("prompt_eval_count"), "output": chunk.get("eval_count")}
                if chunk.get("eval_count") and chunk.get("eval_duration"):
                    usage["tps"] = chunk["eval_count"] / (chunk["eval_duration"] / 1e9)
                yield Delta("usage", data=usage)
    for kind, text in splitter.flush():
        yield Delta(kind, text)
    for call in calls:
        yield Delta("tool_call", data=call)


_anthropic_clients: dict[tuple[str, str], object] = {}


def _anthropic_client(ep: Endpoint):
    try:
        import anthropic
    except ImportError as e:
        raise ProviderError("Anthropic endpoints need the SDK: pip install anthropic") from e
    key = (ep.url, ep.api_key)
    if key not in _anthropic_clients:
        _anthropic_clients[key] = anthropic.AsyncAnthropic(api_key=ep.api_key or None, base_url=ep.url or None)
    return _anthropic_clients[key]


def _anthropic_messages(messages: list[dict]) -> list[dict]:
    # Earlier Claude turns are replayed with their original content blocks so
    # thinking blocks go back unchanged; turns from other providers are rebuilt.
    out: list[dict] = []
    for m in messages:
        if m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            if m.get("is_error"):
                block["is_error"] = True
            prev = out[-1] if out else None
            if prev and prev["role"] == "user" and isinstance(prev["content"], list) \
                    and all(b.get("type") == "tool_result" for b in prev["content"]):
                prev["content"].append(block)  # all results for one turn go in one message
            else:
                out.append({"role": "user", "content": [block]})
        elif m["role"] == "assistant" and m.get("anthropic_content"):
            out.append({"role": "assistant", "content": m["anthropic_content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"], "input": c["arguments"]} for c in m["tool_calls"]]
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


async def _stream_anthropic(ep, model, messages, system, max_tokens, tools) -> AsyncIterator[Delta]:
    import anthropic

    sdk = _anthropic_client(ep)
    params = {
        "model": model,
        "max_tokens": ep.max_tokens or max_tokens,
        "messages": _anthropic_messages(messages),
        "thinking": {"type": "adaptive", "display": "summarized"},
    }
    if system:
        params["system"] = system
    if tools:
        params["tools"] = [
            {"name": t["name"], "description": t["description"], "input_schema": t["parameters"], "eager_input_streaming": True}
            for t in tools
        ]
    api = sdk.messages
    if model in ANTHROPIC_FALLBACK_MODELS and not ep.url:
        api = sdk.beta.messages
        params.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")

    for attempt in range(2):
        emitted = False
        try:
            async with api.stream(**params) as stream:
                async for event in stream:
                    if event.type != "content_block_delta":
                        continue
                    if event.delta.type == "thinking_delta" and event.delta.thinking:
                        emitted = True
                        yield Delta("reasoning", event.delta.thinking)
                    elif event.delta.type == "text_delta" and event.delta.text:
                        emitted = True
                        yield Delta("text", event.delta.text)
                final = await stream.get_final_message()
            break
        except anthropic.BadRequestError as e:
            # Older Claude models reject adaptive thinking; retry once without it.
            if attempt == 0 and not emitted and "thinking" in str(e.message).lower():
                params.pop("thinking")
                continue
            raise ProviderError(f"HTTP {e.status_code}: {e.message}") from e
        except anthropic.APIStatusError as e:
            raise ProviderError(f"HTTP {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise ProviderError(f"connection failed: {e}") from e
        except ValueError as e:
            # Eagerly streamed tool input that never became valid JSON.
            raise ProviderError(f"the model produced malformed tool input: {e}") from e

    yield Delta("raw", data={"content": final.to_dict()["content"]})
    u = final.usage
    cache_read = getattr(u, "cache_read_input_tokens", None) or 0
    cache_write = getattr(u, "cache_creation_input_tokens", None) or 0
    yield Delta("usage", data={"input": u.input_tokens + cache_read + cache_write, "output": u.output_tokens,
                               "cached": cache_read})
    if final.stop_reason == "refusal":
        yield Delta("notice", "declined (refusal)")
    elif final.stop_reason == "max_tokens":
        # A tool call cut off here may have partial input; never run it.
        yield Delta("notice", "hit max_tokens")
    else:
        for block in final.content:
            if block.type == "tool_use":
                yield Delta("tool_call", data={"id": block.id, "name": block.name, "arguments": block.input})

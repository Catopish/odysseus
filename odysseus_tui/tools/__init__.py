"""Tools the model can call. Each tool is a JSON-schema description plus an
async function returning text for the model. Tools with `confirm` show the
user what is about to happen and only run once they approve."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable

import httpx

from ..config import Config

MAX_RESULT_CHARS = 20000


class ToolError(Exception):
    """A failure the model should see and can recover from."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    run: Callable[[dict], Awaitable[str]]
    # Text shown to the user for approval (may be awaitable); returning None skips the prompt.
    confirm: Callable[[dict], "str | Awaitable[str] | None"] | None = None

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def params(required: list[str] | None = None, **properties: dict) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


_TYPES = {"string": str, "integer": int, "boolean": bool, "array": list, "object": dict, "number": (int, float)}


def validate_args(schema: dict, args) -> str | None:
    """Check (and lightly coerce, in place) the model's arguments.

    Returns a message the model can act on when they don't fit the schema.
    Small models often send 5 as "5" or a UID as a number, so those are fixed
    up rather than rejected.
    """
    if not isinstance(args, dict):
        return "arguments must be a JSON object"
    missing = [k for k in schema.get("required", []) if args.get(k) in (None, "")]
    if missing:
        return f"missing required argument(s): {', '.join(missing)}"
    for key in list(args):
        spec = schema["properties"].get(key)
        if spec is None:
            return f"unknown argument {key!r}"
        value, kind = args[key], spec.get("type")
        if value is None:
            del args[key]
            continue
        if kind == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
            value = str(value)
        elif kind == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            value = int(value)
        elif kind == "integer" and isinstance(value, float) and value.is_integer():
            value = int(value)
        elif kind == "boolean" and isinstance(value, str) and value.lower() in ("true", "false"):
            value = value.lower() == "true"
        expected = _TYPES.get(kind)
        if expected and (not isinstance(value, expected) or (kind in ("integer", "number") and isinstance(value, bool))):
            return f"argument {key!r} must be {kind}"
        if "enum" in spec and value not in spec["enum"]:
            return f"argument {key!r} must be one of {', '.join(map(str, spec['enum']))}"
        args[key] = value
    return None


def clip(text: str, limit: int = MAX_RESULT_CHARS) -> str:
    return text if len(text) <= limit else text[:limit] + f"\n\n[truncated — {len(text) - limit} more characters]"


def build_tools(config: Config, http: httpx.AsyncClient, memory=None, notes=None, research=None,
                workspace=None) -> dict[str, Tool]:
    """`research`, when given, is a dict of research_tools' library/complete/status/model_name hooks."""
    from .calc import calc_tools
    from .email import email_tools
    from .memory import memory_tools
    from .notes import notes_tools
    from .research import research_tools
    from .web import web_tools
    from .workspace import workspace_tools

    tools = calc_tools() + web_tools(http, config.brave_api_key)
    if memory is not None:
        tools += memory_tools(memory)
    if notes is not None:
        tools += notes_tools(notes)
    if research is not None and config.brave_api_key:
        tools += research_tools(http, config.brave_api_key, **research)
    if config.email:
        tools += email_tools(config.email)
    if workspace is not None:
        tools += workspace_tools(workspace)
    return {t.name: t for t in tools}

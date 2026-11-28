"""manage_memory: the model reads and updates the user's long-term memory."""
from __future__ import annotations

from ..memory import CATEGORIES, MemoryStore
from . import Tool, ToolError, params


def _line(m: dict) -> str:
    return f"[{m['id']}] ({m.get('category', 'fact')}) {m['text']}"


def memory_tools(store: MemoryStore) -> list[Tool]:
    async def manage_memory(args: dict) -> str:
        action = args["action"]
        if action == "list":
            items = [m for m in store.all() if not args.get("category") or m.get("category") == args["category"]]
            return "\n".join(_line(m) for m in items) or "No memories saved."
        if action == "search":
            if not args.get("text"):
                raise ToolError("search needs text")
            return "\n".join(_line(m) for m in store.search(args["text"])) or "No matching memories."
        if action == "add":
            if not args.get("text"):
                raise ToolError("add needs text")
            memory, created = store.add(args["text"], args.get("category") or "fact")
            return f"{'Saved' if created else 'Already saved'}: {_line(memory)}"
        if not args.get("memory_id"):
            raise ToolError(f"{action} needs memory_id (from list or search)")
        if action == "edit":
            memory = store.edit(args["memory_id"], args.get("text"), args.get("category"))
            if memory is None:
                raise ToolError(f"no single memory matches id {args['memory_id']!r}")
            return f"Updated: {_line(memory)}"
        memory = store.delete(args["memory_id"])
        if memory is None:
            raise ToolError(f"no single memory matches id {args['memory_id']!r}")
        return f"Deleted: {_line(memory)}"

    return [Tool(
        "manage_memory",
        "The user's long-term memory, kept across chats: list, search, add, edit or delete short facts. "
        "Add lasting facts and preferences the user shares about themselves (name, job, tools they use, how "
        "they like answers). Never store passwords, keys, codes or other secrets.",
        params(
            ["action"],
            action={"type": "string", "enum": ["list", "search", "add", "edit", "delete"]},
            text={"type": "string", "description": "Memory text (add/edit) or search query (search)"},
            memory_id={"type": "string", "description": "Memory id for edit/delete (a unique prefix is enough)"},
            category={"type": "string", "enum": list(CATEGORIES), "description": "Category (add/edit, or list filter)"},
        ),
        manage_memory,
    )]

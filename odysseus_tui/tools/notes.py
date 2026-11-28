"""manage_notes: notes and checklists the user can also browse with F5."""
from __future__ import annotations

from ..notes import NotesStore, checklist, parse_due, summary_line
from . import Tool, ToolError, clip, params


def _full(note: dict) -> str:
    lines = [summary_line(note), ""]
    items = checklist(note["content"])
    if items:
        lines.append("Checklist (index: state text):")
        lines += [f"  {i}: {'[x]' if done else '[ ]'} {text}" for i, (_, done, text) in enumerate(items)]
        lines.append("")
    lines.append(note["content"] or "(empty)")
    return clip("\n".join(lines))


def _body(args: dict) -> str | None:
    content = args.get("content")
    items = args.get("checklist_items")
    if items:
        lines = [f"- [{'x' if isinstance(i, dict) and i.get('done') else ' '}] {i['text'] if isinstance(i, dict) else i}"
                 for i in items]
        content = ((content.rstrip() + "\n\n") if content else "") + "\n".join(lines)
    return content


def _title(args: dict, body: str) -> str:
    """The given title, else the label, else the first plain line of the body."""
    if (args.get("title") or "").strip():
        return args["title"].strip()
    if (args.get("label") or "").strip():
        return args["label"].strip().capitalize()
    for line in body.splitlines():
        text = line.strip().lstrip("#-*[] xX").strip()
        if text:
            return text[:60]
    return "Untitled"


def notes_tools(store: NotesStore) -> list[Tool]:
    def need(args: dict) -> dict:
        note_id = args.get("id") or ""
        if not note_id:
            raise ToolError(f"{args['action']} needs id (from list or search)")
        note = store.find(note_id)
        if note is None:
            raise ToolError(f"no single note matches id {note_id!r}")
        return note

    def due(args: dict) -> str | None:
        if args.get("due_date") is None:
            return None
        if args["due_date"] == "":
            return ""
        try:
            return parse_due(args["due_date"])
        except ValueError as e:
            raise ToolError(str(e)) from e

    async def manage_notes(args: dict) -> str:
        action = args["action"]
        if action == "list":
            notes = store.ordered(archived=bool(args.get("archived")), label=args.get("label") or "")
            return "\n".join(summary_line(n) for n in notes) or "No notes."
        if action == "search":
            if not args.get("query"):
                raise ToolError("search needs query")
            return "\n".join(summary_line(n) for n in store.search(args["query"])) or "No matching notes."
        if action == "get":
            return _full(need(args))
        if action == "add":
            if not args.get("title") and not args.get("content") and not args.get("checklist_items"):
                raise ToolError("add needs a title, content or checklist_items")
            body = _body(args) or ""
            note = store.add(_title(args, body), body, label=args.get("label"),
                             pinned=args.get("pinned"), due_date=due(args))
            return "Saved note:\n" + _full(note)
        if action == "update":
            note = need(args)
            content = _body(args)
            updated = store.update(note["id"], title=args.get("title"), content=content, label=args.get("label"),
                                   pinned=args.get("pinned"), archived=args.get("archived"), due_date=due(args))
            return "Updated note:\n" + _full(updated)
        if action == "toggle_item":
            note = need(args)
            if args.get("index") is None:
                raise ToolError("toggle_item needs index (0-based, from get)")
            try:
                updated = store.toggle_item(note["id"], int(args["index"]), args.get("done"))
            except IndexError as e:
                raise ToolError(str(e)) from e
            return "Updated checklist:\n" + _full(updated)
        note = need(args)
        store.delete(note["id"])
        return f"Deleted note “{note['title']}”."

    def confirm_delete(args: dict) -> str:
        note = store.find(args.get("id") or "")
        return f"Delete the note “{note['title']}”? This cannot be undone." if note else f"Delete note {args.get('id')}?"

    action = {"type": "string", "enum": ["list", "search", "get", "add", "update", "toggle_item", "delete"]}
    base = dict(
        id={"type": "string", "description": "Note id (a unique prefix is enough)"},
        query={"type": "string", "description": "Text to find (search)"},
        title={"type": "string"},
        content={"type": "string", "description": "Markdown body; checklist lines are '- [ ] item' / '- [x] item'"},
        checklist_items={"type": "array", "description": "To-do items appended to the body as a checklist",
                         "items": {"type": "object", "properties": {"text": {"type": "string"}, "done": {"type": "boolean"}},
                                   "required": ["text"]}},
        label={"type": "string", "description": "Category label (also a list filter)"},
        pinned={"type": "boolean"},
        archived={"type": "boolean", "description": "update: archive/unarchive; list: show archived notes"},
        due_date={"type": "string", "description": "Reminder in the user's local time, 'YYYY-MM-DD HH:MM' "
                                                   "(convert phrases like 'tomorrow 9am' yourself); '' clears it"},
        index={"type": "integer", "description": "toggle_item: 0-based checklist index from get"},
        done={"type": "boolean", "description": "toggle_item: target state; omit to flip"},
    )
    del_tool = Tool(  # same function, but deleting asks the user first
        "delete_note", "Delete a note permanently. The user must approve.",
        params(["id"], id=base["id"]), lambda a: manage_notes({**a, "action": "delete"}), confirm=confirm_delete)
    return [
        Tool("manage_notes",
             "The user's notes and to-do checklists (they can also browse them with F5): list, search, get, add, "
             "update (edit, pin, archive, set a reminder with due_date), toggle_item (check a to-do). "
             "Use delete_note to delete.",
             params(["action"], action={**action, "enum": action["enum"][:-1]}, **base), manage_notes),
        del_tool,
    ]

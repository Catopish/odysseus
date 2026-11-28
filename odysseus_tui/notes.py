"""Notes and checklists, stored locally; checklist items are `- [ ]` / `- [x]` lines in the body."""
from __future__ import annotations

import json
import os
import re
import time
import uuid
from datetime import datetime
from pathlib import Path

CHECK_LINE = re.compile(r"^(\s*[-*] \[)([ xX])(\] )(.*)$")


def checklist(content: str) -> list[tuple[int, bool, str]]:
    """[(line number, done, text)] for every checklist line."""
    out = []
    for i, line in enumerate(content.splitlines()):
        m = CHECK_LINE.match(line)
        if m:
            out.append((i, m.group(2) != " ", m.group(4)))
    return out


def parse_due(value: str) -> str:
    """Normalise a due date to local ISO 'YYYY-MM-DDTHH:MM'. A bare date means 09:00."""
    value = value.strip()
    try:
        dt = datetime.fromisoformat(value)
    except ValueError as e:
        raise ValueError(f"due_date must look like 2026-11-29 09:00 (got {value!r})") from e
    if dt.tzinfo is not None:  # e.g. 2026-11-29T09:00:00+07:00 -> local time
        dt = dt.astimezone().replace(tzinfo=None)
    if len(value) == 10:
        dt = dt.replace(hour=9)
    return dt.strftime("%Y-%m-%dT%H:%M")


class NotesStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def all(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return []
        return data if isinstance(data, list) else []

    def _save(self, notes: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(notes, ensure_ascii=False, indent=1))
        os.replace(tmp, self.path)

    def ordered(self, archived: bool = False, label: str = "") -> list[dict]:
        notes = [n for n in self.all() if bool(n.get("archived")) == archived
                 and (not label or (n.get("label") or "").lower() == label.lower())]
        return sorted(notes, key=lambda n: (not n.get("pinned"), -n.get("updated", 0)))

    def find(self, note_id: str) -> dict | None:
        note_id = note_id.strip()
        matches = [n for n in self.all() if note_id and n["id"].startswith(note_id)]
        return matches[0] if len(matches) == 1 else None

    def add(self, title: str, content: str = "", **fields) -> dict:
        now = time.time()
        note = {"id": uuid.uuid4().hex[:8], "title": title.strip() or "Untitled", "content": content,
                "label": "", "pinned": False, "archived": False, "due_date": "", "reminded": False,
                "created": now, "updated": now}
        note.update({k: v for k, v in fields.items() if v is not None})
        self._save(self.all() + [note])
        return note

    def update(self, note_id: str, **fields) -> dict | None:
        notes = self.all()
        target = self.find(note_id)
        if target is None:
            return None
        for n in notes:
            if n["id"] == target["id"]:
                if "due_date" in fields and fields["due_date"] != n.get("due_date"):
                    n["reminded"] = False
                n.update({k: v for k, v in fields.items() if v is not None})
                n["updated"] = time.time()
                self._save(notes)
                return n
        return None

    def delete(self, note_id: str) -> dict | None:
        target = self.find(note_id)
        if target is not None:
            self._save([n for n in self.all() if n["id"] != target["id"]])
        return target

    def search(self, query: str) -> list[dict]:
        words = query.lower().split()
        scored = []
        for n in self.all():
            hay = f"{n['title']} {n['content']} {n.get('label', '')}".lower()
            score = sum(w in hay for w in words)
            if score:
                scored.append((score, n))
        return [n for _, n in sorted(scored, key=lambda x: (-x[0], -x[1].get("updated", 0)))]

    def toggle_item(self, note_id: str, index: int, done: bool | None = None) -> dict | None:
        note = self.find(note_id)
        if note is None:
            return None
        items = checklist(note["content"])
        if not 0 <= index < len(items):
            raise IndexError(f"item {index} does not exist; the note has {len(items)} checklist item(s)")
        line_no, current, _ = items[index]
        lines = note["content"].splitlines()
        m = CHECK_LINE.match(lines[line_no])
        mark = "x" if (not current if done is None else done) else " "
        lines[line_no] = f"{m.group(1)}{mark}{m.group(3)}{m.group(4)}"
        return self.update(note["id"], content="\n".join(lines))

    def due_reminders(self, now: datetime | None = None) -> list[dict]:
        """Notes whose reminder time has passed and that haven't been announced yet."""
        now_s = (now or datetime.now()).strftime("%Y-%m-%dT%H:%M")
        return [n for n in self.all() if n.get("due_date") and not n.get("reminded")
                and not n.get("archived") and n["due_date"] <= now_s]

    def mark_reminded(self, note_id: str) -> None:
        self.update(note_id, reminded=True)


def summary_line(note: dict) -> str:
    items = checklist(note["content"])
    bits = [f"[{note['id']}]", "📌" if note.get("pinned") else "", note["title"]]
    if note.get("label"):
        bits.append(f"({note['label']})")
    if items:
        bits.append(f"— {sum(d for _, d, _ in items)}/{len(items)} done")
    if note.get("due_date"):
        bits.append(f"— due {note['due_date'].replace('T', ' ')}")
    if note.get("archived"):
        bits.append("— archived")
    return " ".join(b for b in bits if b)

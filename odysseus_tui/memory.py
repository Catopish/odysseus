"""Long-term memory: short facts about the user that carry across chats."""
from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

CATEGORIES = ("fact", "event", "contact", "preference")


class MemoryStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def all(self) -> list[dict]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return []
        return data if isinstance(data, list) else []

    def _save(self, items: list[dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, ensure_ascii=False, indent=1))
        os.replace(tmp, self.path)

    def find(self, memory_id: str) -> dict | None:
        matches = [m for m in self.all() if m["id"].startswith(memory_id.strip())] if memory_id.strip() else []
        return matches[0] if len(matches) == 1 else None

    def add(self, text: str, category: str = "fact") -> tuple[dict, bool]:
        """Returns (memory, created); an identical memory is not stored twice."""
        items = self.all()
        text = " ".join(text.split())
        for m in items:
            if m["text"].lower() == text.lower():
                return m, False
        memory = {"id": uuid.uuid4().hex[:8], "text": text, "category": category, "created": time.time()}
        items.append(memory)
        self._save(items)
        return memory, True

    def edit(self, memory_id: str, text: str | None = None, category: str | None = None) -> dict | None:
        items = self.all()
        target = self.find(memory_id)
        if target is None:
            return None
        for m in items:
            if m["id"] == target["id"]:
                if text:
                    m["text"] = " ".join(text.split())
                if category:
                    m["category"] = category
                m["updated"] = time.time()
                self._save(items)
                return m
        return None

    def delete(self, memory_id: str) -> dict | None:
        target = self.find(memory_id)
        if target is None:
            return None
        self._save([m for m in self.all() if m["id"] != target["id"]])
        return target

    def search(self, query: str) -> list[dict]:
        words = [w for w in query.lower().split() if w]
        scored = []
        for m in self.all():
            hay = f"{m['text']} {m.get('category', '')}".lower()
            score = sum(w in hay for w in words)
            if score:
                scored.append((score, m))
        return [m for _, m in sorted(scored, key=lambda x: -x[0])]

    def prompt_block(self, with_ids: bool, limit_chars: int = 4000) -> str:
        """The memories as a system-prompt section, newest last, capped in size."""
        lines, size = [], 0
        for m in reversed(self.all()):
            line = f"- {'[' + m['id'] + '] ' if with_ids else ''}({m.get('category', 'fact')}) {m['text']}"
            if size + len(line) > limit_chars:
                break
            lines.append(line)
            size += len(line) + 1
        return "\n".join(reversed(lines))

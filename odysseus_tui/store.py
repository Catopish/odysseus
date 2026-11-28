"""Chat sessions persisted as one JSON file each under the data dir."""
from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    title: str = "New chat"
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    endpoint: str = ""
    model: str = ""
    preset: str = ""
    messages: list[dict] = field(default_factory=list)

    def history(self) -> list[dict]:
        """Messages worth sending back to the model: no failed or empty turns."""
        return [
            m for m in self.messages
            if not m.get("error") and (m.get("content") or m.get("tool_calls") or m["role"] == "tool")
        ]


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1))
    os.replace(tmp, path)


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.sessions_dir = root / "sessions"

    def _path(self, session_id: str) -> Path:
        return self.sessions_dir / f"{session_id}.json"

    def list(self) -> list[Session]:
        sessions = []
        for p in self.sessions_dir.glob("*.json"):
            try:
                raw = json.loads(p.read_text())
                sessions.append(Session(**{k: raw[k] for k in Session.__dataclass_fields__ if k in raw}))
            except (OSError, ValueError, TypeError):
                continue
        return sorted(sessions, key=lambda s: s.updated, reverse=True)

    def save(self, session: Session) -> None:
        session.updated = time.time()
        _write_json(self._path(session.id), asdict(session))

    def delete(self, session_id: str) -> None:
        self._path(session_id).unlink(missing_ok=True)

    def load_state(self) -> dict:
        try:
            return json.loads((self.root / "state.json").read_text())
        except (OSError, ValueError):
            return {}

    def save_state(self, **values) -> None:
        _write_json(self.root / "state.json", {**self.load_state(), **values})

"""The odysseus-tui application: sessions sidebar, streaming chat, model picker."""
from __future__ import annotations

import argparse
import asyncio
import inspect
import sys
import time
from pathlib import Path

import httpx
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Footer, Header, Label, OptionList, Static
from textual.widgets.option_list import Option

from . import __version__, providers
from .config import Config, ConfigError, Endpoint, config_path, data_dir, load_config
from .launcher import LocalServers
from .memory import MemoryStore
from .notes import NotesStore
from .research import ResearchLibrary
from .tools.workspace import Workspace, usable_workspace
from .usage import chat_totals, context_window, fmt_rp, fmt_tokens, helipod_cost, is_helipod, usage_bar
from .store import Session, Store
from .tools import Tool, ToolError, build_tools, validate_args
from .widgets import (
    Approve, AssistantMessage, ChatInput, Confirm, MemoryViewer, ModelPicker, NotesScreen, PresetPicker, TextPrompt,
    ToolCallView, UserMessage,
)

MAX_TOOL_ROUNDS = 12


def _title_from(text: str) -> str:
    line = " ".join(text.split())
    return line[:40] + ("…" if len(line) > 40 else "")


def _stats(usage: dict, elapsed: float, first_token: float | None, notice: str = "", cost: float | None = None) -> str:
    parts = []
    out = usage.get("output")
    if usage.get("input"):
        cached = f" ({fmt_tokens(usage['cached'])} cached)" if usage.get("cached") else ""
        parts.append(f"↑{fmt_tokens(usage['input'])}{cached} ↓{fmt_tokens(out or 0)}")
    elif out:
        parts.append(f"{out} tok")
    if out:
        tps = usage.get("tps")
        if not tps and first_token is not None and elapsed - first_token > 0:
            tps = out / (elapsed - first_token)
        if tps:
            parts.append(f"{tps:.1f} tok/s")
    parts.append(f"{elapsed:.1f}s")
    if cost is not None:
        parts.append(f"≈{fmt_rp(cost)}")
    if notice:
        parts.append(notice)
    return "  ·  ".join(parts)


class OdysseusTUI(App):
    TITLE = "Odysseus"
    CSS_PATH = "app.tcss"
    BINDINGS = [
        Binding("ctrl+n", "new_chat", "New chat"),
        Binding("ctrl+o", "pick_model", "Model"),
        Binding("ctrl+b", "toggle_sidebar", "Chats"),
        Binding("ctrl+r", "regenerate", "Retry"),
        Binding("ctrl+g", "copy_last", "Copy reply"),
        Binding("ctrl+t", "toggle_tools", "Tools"),
        Binding("f2", "rename_chat", "Rename"),
        Binding("f3", "pick_preset", "Preset"),
        Binding("f4", "show_memory", "Memory"),
        Binding("f5", "show_notes", "Notes"),
        Binding("escape", "stop", "Stop", show=False),
    ]

    def __init__(self, config: Config, store: Store, http: httpx.AsyncClient | None = None) -> None:
        super().__init__()
        self.config = config
        self.store = store
        self.endpoints: dict[str, Endpoint] = {ep.name: ep for ep in config.endpoints}
        self.sessions: list[Session] = []
        self.session = Session()
        self.model: tuple[str, str] | None = None
        self.http = http
        self.tools: dict[str, Tool] = {}
        self.servers = LocalServers(store.root / "logs")
        self.memory = MemoryStore(store.root / "memory.json") if config.memory else None
        self.notes = NotesStore(store.root / "notes.json")
        self.research_library = ResearchLibrary(store.root / "research")
        self._tool_usage: list[dict] | None = None  # model usage by the running tool (research)
        self._tool_status = lambda text: None
        root = Path(config.workspace).expanduser() if config.workspace else Path.cwd()
        self.workspace = Workspace(root) if usable_workspace(root) else None
        self.tools_on = config.tools
        self.no_tool_models: set[tuple[str, str]] = set()

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="body"):
            with Vertical(id="sidebar"):
                yield Label("Chats", classes="sidebar-title")
                yield OptionList(id="sessions")
                yield Label("d delete · F2 rename", classes="sidebar-hint")
            with Vertical(id="main"):
                yield VerticalScroll(id="chat")
                yield Static("", id="usage-bar")
                yield ChatInput(id="input", placeholder="Message…  (Enter send · Shift+Enter newline)")
        yield Footer()

    async def on_mount(self) -> None:
        self.http = self.http or httpx.AsyncClient()
        self.tools = build_tools(self.config, self.http, memory=self.memory, notes=self.notes, research=dict(
            library=self.research_library, complete=self.complete, status=lambda t: self._tool_status(t),
            model_name=lambda: self.model[1] if self.model else ""), workspace=self.workspace)
        self.sessions = self.store.list()
        state = self.store.load_state()
        if self.config.default_model and "/" in self.config.default_model:
            self.model = tuple(self.config.default_model.split("/", 1))
        elif state.get("endpoint") and state.get("model"):
            self.model = (state["endpoint"], state["model"])
        if self.sessions:
            await self.open_session(self.sessions[0])
        else:
            await self.open_session(Session())
        self.query_one(ChatInput).focus()
        for warning in self.config.warnings:
            self.notify(warning, severity="warning", timeout=10)
        self.check_reminders()
        self.set_interval(30, self.check_reminders)
        self.startup_detect()

    async def on_unmount(self) -> None:
        await asyncio.to_thread(self.servers.stop_all)
        if self.http:
            await self.http.aclose()

    # ── endpoints & models ────────────────────────────────────────────

    async def refresh_endpoints(self) -> None:
        if not self.config.auto_detect:
            return
        configured = {ep.url for ep in self.config.endpoints}
        found = await providers.detect_local(self.http, configured)
        for name in [n for n, ep in self.endpoints.items() if ep.local]:
            del self.endpoints[name]
        for ep in found:
            if ep.kind == "ollama":
                ep.context = self.config.ollama_context
            self.endpoints.setdefault(ep.name, ep)

    async def load_models(self) -> list[tuple[str, list[str], str, str]]:
        """[(endpoint name, models, error, note)] for the model picker."""
        await self.refresh_endpoints()

        async def one(ep: Endpoint):
            try:
                note = ""
                if ep.launch:
                    note = "running" if self.servers.running(ep.name) else "starts when picked"
                return ep.name, await providers.list_models(self.http, ep), "", note
            except Exception as e:  # any failure just marks that endpoint unavailable
                return ep.name, [], str(e) or type(e).__name__, ""

        return list(await asyncio.gather(*(one(ep) for ep in self.endpoints.values())))

    @work(exclusive=True, group="detect")
    async def startup_detect(self) -> None:
        await self.refresh_endpoints()
        if self.model is None or self.model[0] not in self.endpoints:
            for name, models, _, _ in await self.load_models():
                if models:
                    self.set_model((name, models[0]))
                    break
        self.update_title()
        self.show_welcome()

    def set_model(self, choice: tuple[str, str]) -> None:
        self.model = choice
        self.store.save_state(endpoint=choice[0], model=choice[1])
        self.update_title()

    def update_title(self) -> None:
        tools = "  ·  tools " + ("on" if self.tools_on else "off") if self.tools else ""
        model = f"{self.model[1]} · {self.model[0]}" if self.model else "no model — Ctrl+O to choose"
        preset = f"  ·  preset {self.session.preset}" if self.session.preset else ""
        self.sub_title = model + preset + tools

    # ── sessions ──────────────────────────────────────────────────────

    def refresh_sidebar(self) -> None:
        options = self.query_one("#sessions", OptionList)
        options.clear_options()
        for s in self.sessions:
            options.add_option(Option(Text(s.title, overflow="ellipsis", no_wrap=True), id=s.id))
        for i, s in enumerate(self.sessions):
            if s.id == self.session.id:
                options.highlighted = i

    async def open_session(self, session: Session) -> None:
        self.workers.cancel_group(self, "generate")
        self.session = session
        if session.endpoint and session.model:
            self.model = (session.endpoint, session.model)
        self.update_title()
        await self.render_messages()
        self.show_welcome()
        self.refresh_sidebar()

    async def render_messages(self) -> None:
        chat = self.query_one("#chat", VerticalScroll)
        await chat.remove_children()
        widgets = []
        for m in self.session.messages:
            if m["role"] == "user":
                widgets.append(UserMessage(m["content"]))
            elif m["role"] == "tool":
                widgets.append(ToolCallView(m.get("name", "tool"), m.get("arguments", {}), m["content"], m.get("is_error", False)))
            elif m.get("content") or m.get("reasoning") or m.get("error"):
                widgets.append(AssistantMessage(
                    m.get("model", "assistant"), m.get("content", ""), m.get("reasoning", ""),
                    m.get("stats", ""), m.get("error", ""),
                ))
        await chat.mount_all(widgets)
        chat.anchor()
        self.update_usage_bar()

    def show_welcome(self) -> None:
        chat = self.query_one("#chat", VerticalScroll)
        existing = chat.query("#welcome")
        if self.session.messages:
            existing.remove()
            return
        local = [ep.name for ep in self.endpoints.values() if ep.local]
        cloud = [ep.name + (" (starts on demand)" if ep.launch else "") for ep in self.endpoints.values() if not ep.local]
        lines = [f"[b]Odysseus TUI[/b] {__version__}", ""]
        lines.append(f"Local servers: {', '.join(local) if local else 'none found (Ollama :11434, llama.cpp :8080, LM Studio :1234)'}")
        lines.append(f"Configured models: {', '.join(cloud) if cloud else 'none (add [[models]] to the config)'}")
        lines.append(f"Tools: {self.tools_summary()}")
        lines.append(f"Config: {config_path()}")
        lines += ["", "Ctrl+O model  ·  Ctrl+N new chat  ·  Ctrl+B chats  ·  Ctrl+T tools  ·  F3 preset  ·  F4 memory  ·  F5 notes  ·  Esc stop  ·  Ctrl+R retry  ·  Ctrl+Q quit"]
        if existing:
            existing.first(Static).update("\n".join(lines))
        else:
            chat.mount(Static("\n".join(lines), id="welcome"))

    def update_usage_bar(self) -> None:
        bar = self.query_one("#usage-bar", Static)
        ep_name, model = (self.session.endpoint, self.session.model) if self.session.model else (self.model or ("", ""))
        text, level = usage_bar(chat_totals(self.session.messages), context_window(self.endpoints.get(ep_name), model))
        bar.update(text)
        bar.display = bool(text)
        bar.set_class(level == "warn", "warn")
        bar.set_class(level == "full", "full")

    def persist(self) -> None:
        self.update_usage_bar()
        if not self.session.messages:
            return
        self.store.save(self.session)
        if self.session not in self.sessions:
            self.sessions.insert(0, self.session)
        self.sessions.sort(key=lambda s: s.updated, reverse=True)
        self.refresh_sidebar()

    @on(OptionList.OptionSelected, "#sessions")
    async def session_selected(self, event: OptionList.OptionSelected) -> None:
        session = next((s for s in self.sessions if s.id == event.option.id), None)
        if session and session is not self.session:
            await self.open_session(session)
        self.query_one(ChatInput).focus()

    def on_key(self, event) -> None:
        if self.focused is self.query_one("#sessions") and event.key in ("delete", "d"):
            event.stop()
            self.action_delete_chat()

    # ── chatting ──────────────────────────────────────────────────────

    @on(ChatInput.Submitted)
    async def send(self, event: ChatInput.Submitted) -> None:
        if self.is_generating():
            self.query_one(ChatInput).text = event.text
            self.notify("Still answering — press Esc to stop.", severity="warning")
            return
        if self.model is None:
            self.query_one(ChatInput).text = event.text
            self.action_pick_model()
            return
        if not self.session.messages:
            self.session.title = _title_from(event.text)
        self.session.messages.append({"role": "user", "content": event.text})
        chat = self.query_one("#chat", VerticalScroll)
        for w in chat.query("#welcome"):
            w.remove()
        await chat.mount(UserMessage(event.text))
        chat.anchor()
        self.persist()
        self.generate()

    def is_generating(self) -> bool:
        return any(w.group == "generate" and w.is_running for w in self.workers)

    def tools_summary(self) -> str:
        if not self.tools:
            return "none"
        parts = ["calculator"] + (["memory"] if "manage_memory" in self.tools else []) + ["notes"]
        if "web_search" in self.tools:
            parts.append("web search (Brave)")
        if "research" in self.tools:
            parts.append("deep research")
        parts.append("web fetch")
        if self.config.email:
            parts.append("email (" + ", ".join(a.name for a in self.config.email) + ")")
        if self.workspace is not None:
            parts.append(f"files{' + git' if self.workspace.git_root else ''} in {self.workspace.root}")
        return ", ".join(parts) + ("" if self.tools_on else "  [off — Ctrl+T]")

    def preset(self):
        return next((p for p in self.config.presets if p.name == self.session.preset), None)

    def system_prompt(self, with_tools: bool) -> str:
        preset = self.preset()
        base = preset.system_prompt if preset else self.config.system_prompt
        parts = [base] if base else []
        if self.memory is not None:
            can_edit = with_tools and "manage_memory" in self.tools
            remembered = self.memory.prompt_block(with_ids=can_edit)
            if remembered:
                parts.append("What you remember about the user from earlier chats"
                             + (" (update with manage_memory)" if can_edit else "") + ":\n" + remembered)
            elif can_edit:
                parts.append("You have a long-term memory (manage_memory). Save lasting facts the user shares "
                             "about themselves; never save secrets.")
        if with_tools:
            offset = time.strftime("%z")
            parts.append(f"Today is {time.strftime('%A, %Y-%m-%d')}; the user's local time is about "
                         f"{time.strftime('%H:%M')} (UTC{offset[:3]}:{offset[3:]}).")
            parts.append("Use the calculate tool for any arithmetic rather than doing it in your head.")
            if "web_search" in self.tools:
                parts.append("Use web_search for current or uncertain facts and cite the URLs you rely on.")
            if self.workspace is not None:
                ws = self.workspace
                parts.append(f"The user's workspace is {ws.root}" + (" (a git repository)" if ws.git_root else "")
                             + ". File tools are confined to it. Read before you answer questions about the code; "
                             "git_add, git_commit, git_switch and git_stash need the user's approval, and there is no push.")
            if "research" in self.tools:
                parts.append("When the user asks you to research something or wants a thorough, sourced answer, "
                             "use the research tool rather than many web_search calls.")
            if self.config.email:
                parts.append(
                    "You can read and manage the user's email. Save replies with draft_email unless the user "
                    "explicitly asks to send; send_email and delete_email need the user's approval. For more than "
                    "one message, use a single bulk_email call (by uids or a filter), never one call per message."
                )
        return "\n\n".join(parts)

    @work(exclusive=True, group="generate")
    async def generate(self) -> None:
        session = self.session
        ep_name, model = self.model
        ep = self.endpoints.get(ep_name)
        if ep is None:
            await self.refresh_endpoints()
            ep = self.endpoints.get(ep_name)
        session.endpoint, session.model = ep_name, model

        for _ in range(MAX_TOOL_ROUNDS):
            use_tools = bool(self.tools) and self.tools_on and (ep_name, model) not in self.no_tool_models
            record = await self.model_turn(session, ep, ep_name, model, use_tools)
            if record.get("error") and use_tools and providers.tools_unsupported(record["error"]):
                self.no_tool_models.add((ep_name, model))
                self.notify(f"{model} doesn't support tools here; answering without them.", severity="warning")
                session.messages.remove(record)
                if session is self.session:
                    await self.render_messages()
                continue
            if not record.get("tool_calls") or record.get("error"):
                return
            await self.run_tool_calls(session, record["tool_calls"])
        self.notify(f"Stopped after {MAX_TOOL_ROUNDS} tool rounds.", severity="warning")

    async def model_turn(self, session: Session, ep: Endpoint | None, ep_name: str, model: str, use_tools: bool) -> dict:
        chat = self.query_one("#chat", VerticalScroll)
        widget = AssistantMessage(model)
        await chat.mount(widget)
        chat.anchor()
        record: dict = {"role": "assistant", "content": "", "model": model, "endpoint": ep_name}
        text, reasoning, calls, usage, notice = [], [], [], {}, ""
        started, first_token = time.monotonic(), None

        def tick() -> None:
            # Long prompts (e.g. several emails) can take a minute to read before any output.
            widget.set_status(f"waiting for model… {time.monotonic() - started:.0f}s")

        tick()
        waiting = widget.set_interval(1, tick)
        schemas = [t.schema() for t in self.tools.values()] if use_tools else None
        try:
            if ep is None:
                raise providers.ProviderError(f"endpoint {ep_name!r} is not available — is the server running?")
            if ep.launch:
                waiting.pause()
                await self.servers.ensure(ep, self.http, widget.set_status)
                started = time.monotonic()  # stats measure the model, not the server start
                tick()
                waiting.resume()
            async for d in providers.stream_chat(
                self.http, ep, model, session.history(), self.system_prompt(use_tools), self.config.max_tokens, schemas
            ):
                if d.kind in ("text", "reasoning") and first_token is None:
                    first_token = time.monotonic() - started
                    waiting.stop()
                    widget.set_status("")
                if d.kind == "text":
                    text.append(d.text)
                    await widget.add_text(d.text)
                elif d.kind == "reasoning":
                    reasoning.append(d.text)
                    widget.add_reasoning(d.text)
                elif d.kind == "tool_call":
                    calls.append(d.data)
                elif d.kind == "usage":
                    usage.update({k: v for k, v in d.data.items() if v is not None})
                elif d.kind == "raw":
                    record["anthropic_content"] = d.data["content"]
                elif d.kind == "notice":
                    notice = d.text
        except asyncio.CancelledError:
            notice = "stopped"
            record.pop("anthropic_content", None)
            calls = []
            raise
        except (providers.ProviderError, httpx.HTTPError) as e:
            record["error"] = str(e) or type(e).__name__
        finally:
            waiting.stop()
            if not (text or reasoning or calls or record.get("error")) and notice != "stopped":
                record["error"] = "The model returned an empty reply (no text or tool call). Press Ctrl+R to retry."
            record["content"] = "".join(text)
            if reasoning:
                record["reasoning"] = "".join(reasoning)
            if calls:
                record["tool_calls"] = calls
            if usage.get("input") or usage.get("output"):
                record["usage"] = {k: usage[k] for k in ("input", "output", "cached") if usage.get(k)}
                if is_helipod(ep):
                    record["cost"] = helipod_cost(model, record["usage"])
            record["stats"] = _stats(usage, time.monotonic() - started, first_token, notice, record.get("cost"))
            if record["content"] or record.get("error") or reasoning or calls:
                session.messages.append(record)
            if session is self.session:
                if record["content"] or record.get("error") or reasoning:
                    await asyncio.shield(widget.finish(record["stats"], record.get("error", "")))
                else:
                    await widget.remove()
                self.persist()
            else:
                self.store.save(session)
        return record

    async def run_tool_calls(self, session: Session, calls: list[dict]) -> None:
        chat = self.query_one("#chat", VerticalScroll)
        pending = list(calls)
        try:
            while pending:
                call = pending[0]
                view = ToolCallView(call["name"], call["arguments"], running=True)
                if session is self.session:
                    await chat.mount(view)
                    chat.anchor()
                self._tool_usage, self._tool_status = [], view.progress
                try:
                    result, is_error = await self.run_tool(call)
                finally:
                    used, self._tool_usage, self._tool_status = self._tool_usage, None, lambda text: None
                view.finish(result, is_error)
                pending.pop(0)
                message = {
                    "role": "tool", "tool_call_id": call["id"], "name": call["name"],
                    "arguments": call["arguments"], "content": result, "is_error": is_error,
                }
                if used:  # model calls made inside the tool count towards the chat's usage
                    message["usage"] = {k: sum(u.get(k) or 0 for u in used) for k in ("input", "output", "cached")}
                    message["requests"] = len(used)
                    costs = [u["cost"] for u in used if u.get("cost") is not None]
                    if costs:
                        message["cost"] = sum(costs)
                session.messages.append(message)
                if session is self.session:
                    self.persist()
                else:
                    self.store.save(session)
        finally:
            # Every requested call needs an answer or the next request is invalid.
            for call in pending:
                session.messages.append({
                    "role": "tool", "tool_call_id": call["id"], "name": call["name"],
                    "arguments": call["arguments"], "content": "Not run: the turn was interrupted.", "is_error": True,
                })
            if pending:
                self.store.save(session)

    async def run_tool(self, call: dict) -> tuple[str, bool]:
        tool = self.tools.get(call["name"])
        if tool is None:
            return f"Error: there is no tool named {call['name']!r}.", True
        args = call["arguments"]
        problem = validate_args(tool.parameters, args)
        if problem:
            return f"Error: {problem}.", True
        try:
            if tool.confirm:
                prompt = tool.confirm(args)
                if inspect.isawaitable(prompt):
                    prompt = await prompt
                if prompt is not None and not await self.push_screen_wait(Approve(f"Allow {tool.name}?", prompt)):
                    return "The user declined this action.", True
            return await tool.run(args), False
        except ToolError as e:
            return f"Error: {e}", True
        except Exception as e:  # a tool bug must not take down the app; the model sees the failure
            self.log.error(f"tool {tool.name} crashed: {e!r}")
            return f"Error: {type(e).__name__}: {e}", True

    async def complete(self, prompt: str, system: str = "") -> str:
        """One tool-free request to the chat's current model (used by research)."""
        if self.model is None:
            raise ToolError("no model selected")
        ep_name, model = self.model
        ep = self.endpoints.get(ep_name)
        if ep is None:
            raise ToolError(f"endpoint {ep_name!r} is not available")
        if ep.launch:
            await self.servers.ensure(ep, self.http, self._tool_status)
        text, usage = [], {}
        async for d in providers.stream_chat(self.http, ep, model, [{"role": "user", "content": prompt}], system,
                                             self.config.max_tokens):
            if d.kind == "text":
                text.append(d.text)
            elif d.kind == "usage":
                usage.update({k: v for k, v in d.data.items() if v is not None})
        if self._tool_usage is not None:
            usage["cost"] = helipod_cost(model, usage) if is_helipod(ep) else None
            self._tool_usage.append(usage)
        return "".join(text)

    def action_stop(self) -> None:
        if self.is_generating():
            self.workers.cancel_group(self, "generate")

    async def action_regenerate(self) -> None:
        if self.is_generating() or not self.session.messages:
            return
        while self.session.messages and self.session.messages[-1]["role"] != "user":
            self.session.messages.pop()
        if not self.session.messages:
            return
        await self.render_messages()
        self.generate()

    def action_copy_last(self) -> None:
        reply = next((m["content"] for m in reversed(self.session.messages) if m["role"] == "assistant" and m.get("content")), "")
        if reply:
            self.copy_to_clipboard(reply)
            self.notify("Copied last reply.")

    # ── commands ──────────────────────────────────────────────────────

    async def action_new_chat(self) -> None:
        await self.open_session(Session())
        self.query_one(ChatInput).focus()

    def action_pick_model(self) -> None:
        def chosen(choice: tuple[str, str] | None) -> None:
            if choice:
                self.set_model(choice)
            self.query_one(ChatInput).focus()

        self.push_screen(ModelPicker(self.model), chosen)

    def action_toggle_tools(self) -> None:
        if not self.tools:
            self.notify("No tools configured.")
            return
        self.tools_on = not self.tools_on
        self.update_title()
        self.notify(f"Tools {'on' if self.tools_on else 'off'}.")

    def action_pick_preset(self) -> None:
        def chosen(name: str | None) -> None:
            if name is None:
                return
            self.session.preset = name
            preset = self.preset()
            if preset and preset.model:
                self.set_model(tuple(preset.model.split("/", 1)))
            if preset and preset.tools is not None and self.tools:
                self.tools_on = preset.tools
            self.update_title()
            self.persist()
            self.notify(f"Preset: {name}" if name else "No preset")
            self.query_one(ChatInput).focus()

        if not self.config.presets:
            self.notify("No presets yet — add [[presets]] to config.toml.")
            return
        self.push_screen(PresetPicker(self.config.presets, self.session.preset), chosen)

    def check_reminders(self) -> None:
        for note in self.notes.due_reminders():
            self.notes.mark_reminded(note["id"])
            self.bell()
            self.notify(f"{note['title']}  (due {note['due_date'].replace('T', ' ')}) — F5 to open notes",
                        title="⏰ Reminder", severity="warning", timeout=60)

    def action_show_notes(self) -> None:
        self.push_screen(NotesScreen(self.notes))

    def action_show_memory(self) -> None:
        if self.memory is None:
            self.notify("Memory is off (memory = false in config.toml).")
            return
        self.push_screen(MemoryViewer(self.memory))

    def action_toggle_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar")
        sidebar.toggle_class("hidden")
        if not sidebar.has_class("hidden"):
            self.query_one("#sessions").focus()

    def action_rename_chat(self) -> None:
        if not self.session.messages:
            return

        def renamed(title: str | None) -> None:
            if title:
                self.session.title = title
                self.persist()

        self.push_screen(TextPrompt("Rename chat", self.session.title), renamed)

    def action_delete_chat(self) -> None:
        options = self.query_one("#sessions", OptionList)
        if options.highlighted is None:
            return
        target = self.sessions[options.highlighted]

        async def confirmed(ok: bool | None) -> None:
            if not ok:
                return
            self.store.delete(target.id)
            self.sessions.remove(target)
            if target is self.session:
                await self.open_session(self.sessions[0] if self.sessions else Session())
            else:
                self.refresh_sidebar()

        self.push_screen(Confirm(f"Delete “{target.title}”?"), confirmed)


async def _print_models(config: Config) -> int:
    app_eps = {ep.name: ep for ep in config.endpoints}
    async with httpx.AsyncClient() as http:
        if config.auto_detect:
            for ep in await providers.detect_local(http, {ep.url for ep in config.endpoints}):
                app_eps.setdefault(ep.name, ep)
        if not app_eps:
            print("no endpoints found", file=sys.stderr)
            return 1
        for ep in app_eps.values():
            try:
                models = await providers.list_models(http, ep)
                for m in models:
                    print(f"{ep.name}/{m}")
            except Exception as e:
                print(f"{ep.name}: unavailable ({e})", file=sys.stderr)
    return 0


def _check_email(config: Config) -> int:
    from .tools.email import Mailbox

    for warning in config.warnings:
        print(warning, file=sys.stderr)
    if not config.email:
        print(f"no usable [[email]] accounts in {config_path()}", file=sys.stderr)
        return 1
    status = 0
    for account in config.email:
        print(f"{account.name}: {account.address}")
        try:
            print(Mailbox(account).check())
        except ToolError as e:
            print(f"  failed: {e}", file=sys.stderr)
            status = 1
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="odysseus-tui",
        description="Terminal chat client that talks to Ollama, llama.cpp, OpenAI-compatible APIs and Anthropic directly.",
    )
    parser.add_argument("--config", type=Path, help=f"config file (default {config_path()})")
    parser.add_argument("--list-models", action="store_true", help="print every reachable model and exit")
    parser.add_argument("--check-email", action="store_true", help="log in to each email account, show detected folders, and exit")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except ConfigError as e:
        print(f"odysseus-tui: {e}", file=sys.stderr)
        return 2
    if args.list_models:
        return asyncio.run(_print_models(config))
    if args.check_email:
        return _check_email(config)
    OdysseusTUI(config, Store(data_dir())).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Widgets for the chat transcript, input box and modal dialogs."""
from __future__ import annotations

from rich.text import Text
from textual import events, on, work
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Collapsible, Input, Label, Markdown, OptionList, Static, TextArea
from textual.widgets.option_list import Option


class ChatInput(TextArea):
    """Enter sends; Shift+Enter or Ctrl+J inserts a newline."""

    class Submitted(Message):
        def __init__(self, text: str) -> None:
            super().__init__()
            self.text = text

    async def _on_key(self, event: events.Key) -> None:
        if event.key == "enter":
            event.prevent_default()
            event.stop()
            text = self.text.strip()
            if text:
                self.post_message(self.Submitted(text))
                self.clear()
            return
        if event.key in ("shift+enter", "ctrl+j"):
            event.prevent_default()
            event.stop()
            self.insert("\n")
            return
        await super()._on_key(event)


class UserMessage(Static):
    def __init__(self, text: str) -> None:
        super().__init__(Text(text), classes="message user")


class AssistantMessage(Vertical):
    def __init__(self, label: str, content: str = "", reasoning: str = "", stats: str = "", error: str = "") -> None:
        super().__init__(classes="message assistant")
        self._label = label
        self._content = content
        self._reasoning = reasoning
        self._stats = stats
        self._error = error
        self._stream = None

    def compose(self) -> ComposeResult:
        yield Label(self._label, classes="role")
        with Collapsible(title="Thought", collapsed=True, classes="reasoning"):
            yield Static(Text(self._reasoning), classes="reasoning-text")
        yield Markdown(self._content, classes="body")
        if self._error:
            yield Static(Text(self._error), classes="error")
        yield Static(self._stats, classes="stats")

    def on_mount(self) -> None:
        self.query_one(Collapsible).display = bool(self._reasoning)
        self.query_one(".stats", Static).display = bool(self._stats)

    def set_status(self, text: str) -> None:
        stats = self.query_one(".stats", Static)
        stats.update(text)
        stats.display = bool(text)

    def add_reasoning(self, text: str) -> None:
        self._reasoning += text
        box = self.query_one(Collapsible)
        box.display = True
        box.title = "Thinking…"
        self.query_one(".reasoning-text", Static).update(Text(self._reasoning))

    async def add_text(self, text: str) -> None:
        if self._stream is None:
            self.query_one(Collapsible).title = "Thought"
            self._stream = Markdown.get_stream(self.query_one(Markdown))
        await self._stream.write(text)

    async def finish(self, stats: str, error: str = "") -> None:
        if self._stream is not None:
            await self._stream.stop()
            self._stream = None
        self.query_one(Collapsible).title = "Thought"
        if error:
            self.mount(Static(Text(error), classes="error"), before=self.query_one(".stats"))
        self.set_status(stats)


def _short_args(args) -> str:
    if not isinstance(args, dict):
        return str(args)[:60]
    parts = [f"{k}={v!r}" if not isinstance(v, str) else f"{k}={v[:40]!r}" for k, v in args.items() if k != "body"]
    text = ", ".join(parts)
    return text[:90] + ("…" if len(text) > 90 else "")


class ToolCallView(Collapsible):
    """One tool call: a one-line title, expandable to show what came back."""

    def __init__(self, name: str, args, result: str = "", is_error: bool = False, running: bool = False) -> None:
        self.call_name = name
        self.call_args = args
        self.result = Static(Text(result), classes="tool-result")
        super().__init__(self.result, title=self._title_text(running, is_error), collapsed=True, classes="tool-call")

    def _title_text(self, running: bool, is_error: bool) -> str:
        mark = "…" if running else ("✗" if is_error else "✓")
        return f"{mark} {self.call_name}({_short_args(self.call_args)})"

    def finish(self, result: str, is_error: bool) -> None:
        self.title = self._title_text(False, is_error)
        self.result.update(Text(result))
        self.set_class(is_error, "failed")


class Approve(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "dismiss(True)", "Approve"),
        Binding("n,escape", "dismiss(False)", "Decline"),
    ]

    def __init__(self, title: str, details: str) -> None:
        super().__init__()
        self.approve_title = title
        self.details = details

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog approve"):
            yield Label(self.approve_title, classes="dialog-title")
            with VerticalScroll(classes="approve-details"):
                yield Static(Text(self.details))
            yield Label("[b]y[/b] approve   [b]n[/b] decline", classes="hint")


class ModelPicker(ModalScreen[tuple[str, str] | None]):
    """Lists every model on every reachable endpoint; type to filter."""

    BINDINGS = [Binding("escape", "dismiss(None)", "Close")]

    def __init__(self, current: tuple[str, str] | None) -> None:
        super().__init__()
        self.current = current
        self.entries: list[tuple[str, list[str], str, str]] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="picker", classes="dialog"):
            yield Label("Choose a model", classes="dialog-title")
            yield Input(placeholder="Filter models…", id="picker-filter")
            yield OptionList(id="picker-list")
            yield Static("Looking for model servers…", id="picker-status")

    def on_mount(self) -> None:
        self.load()

    @work(exclusive=True)
    async def load(self) -> None:
        self.entries = await self.app.load_models()
        self.render_options("")

    def render_options(self, query: str) -> None:
        options = self.query_one(OptionList)
        options.clear_options()
        query = query.lower()
        total = 0
        highlight = None
        for ep_name, models, error, note in self.entries:
            shown = [m for m in models if query in m.lower() or query in ep_name.lower()]
            if error and not query:
                options.add_option(Option(Text.assemble((ep_name, "bold"), ("  " + error, "red")), disabled=True))
                continue
            if not shown:
                continue
            options.add_option(Option(Text.assemble((ep_name, "bold"), ("  " + note if note else "", "dim")), disabled=True))
            for model in shown:
                if (ep_name, model) == self.current:
                    highlight = options.option_count
                options.add_option(Option(Text("  " + model), id=f"{ep_name}\x00{model}"))
                total += 1
        status = self.query_one("#picker-status", Static)
        if total:
            status.update(f"{total} model{'s' * (total != 1)}  ·  ↑↓ choose  ·  Enter select  ·  Esc close")
        elif not self.entries:
            status.update(
                "No model servers found. Start Ollama (ollama serve) or llama.cpp "
                "(llama-server -m model.gguf), or add endpoints to the config file."
            )
        else:
            status.update("No models match.")
        if highlight is not None:
            options.highlighted = highlight
        elif total:
            options.action_first()

    @on(Input.Changed, "#picker-filter")
    def filter_changed(self, event: Input.Changed) -> None:
        self.render_options(event.value)

    def on_key(self, event: events.Key) -> None:
        if event.key in ("up", "down") and self.focused is self.query_one(Input):
            options = self.query_one(OptionList)
            options.action_cursor_down() if event.key == "down" else options.action_cursor_up()
            event.stop()

    @on(Input.Submitted, "#picker-filter")
    def submit_filter(self) -> None:
        options = self.query_one(OptionList)
        if options.highlighted is not None:
            self.choose(options.get_option_at_index(options.highlighted))

    @on(OptionList.OptionSelected, "#picker-list")
    def option_selected(self, event: OptionList.OptionSelected) -> None:
        self.choose(event.option)

    def choose(self, option: Option) -> None:
        if option.id and not option.disabled:
            ep_name, model = option.id.split("\x00", 1)
            self.dismiss((ep_name, model))


class TextPrompt(ModalScreen[str | None]):
    BINDINGS = [Binding("escape", "dismiss(None)", "Cancel")]

    def __init__(self, title: str, value: str = "") -> None:
        super().__init__()
        self.prompt_title = title
        self.value = value

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog small"):
            yield Label(self.prompt_title, classes="dialog-title")
            yield Input(value=self.value)

    @on(Input.Submitted)
    def submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value.strip() or None)


class Confirm(ModalScreen[bool]):
    BINDINGS = [
        Binding("y,enter", "dismiss(True)", "Yes"),
        Binding("n,escape", "dismiss(False)", "No"),
    ]

    def __init__(self, question: str) -> None:
        super().__init__()
        self.question = question

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog small"):
            yield Label(self.question, classes="dialog-title")
            yield Label("[b]y[/b] yes   [b]n[/b] no", classes="hint")

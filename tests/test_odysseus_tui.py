"""odysseus-tui: provider stream parsing, local detection, config, sessions, and an app smoke test."""
import json

import pytest

pytest.importorskip("textual")
httpx = pytest.importorskip("httpx")

from odysseus_tui import providers  # noqa: E402
from odysseus_tui.config import ConfigError, Endpoint, load_config  # noqa: E402
from odysseus_tui.store import Session, Store  # noqa: E402


def _sse(*chunks):
    lines = [f"data: {json.dumps(c)}\n\n" for c in chunks] + ["data: [DONE]\n\n"]
    return "".join(lines).encode()


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _collect(gen):
    return [d async for d in gen]


# ── ThinkSplitter ──────────────────────────────────────────────────────

def _split(chunks):
    s = providers.ThinkSplitter()
    out = [p for c in chunks for p in s.feed(c)] + s.flush()
    merged = {"text": "", "reasoning": ""}
    for kind, text in out:
        merged[kind] += text
    return merged


def test_think_tags_split_from_answer():
    assert _split(["<think>plan it</think>Answer"]) == {"text": "Answer", "reasoning": "plan it"}


def test_think_tags_split_across_chunks():
    assert _split(["<thi", "nk>pl", "an</th", "ink>Ans", "wer"]) == {"text": "Answer", "reasoning": "plan"}


def test_plain_text_with_angle_brackets_passes_through():
    assert _split(["a < b and <thin", "g> stays"]) == {"text": "a < b and <thing> stays", "reasoning": ""}


# ── OpenAI-compatible (llama.cpp, LM Studio, vLLM, OpenAI) ──────────────

async def test_openai_stream_text_reasoning_and_usage():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"reasoning_content": "hmm"}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
        ))

    ep = Endpoint("llama.cpp", "openai", "http://x/v1", api_key="k")
    async with _client(handler) as http:
        deltas = await _collect(providers.stream_chat(http, ep, "m", [{"role": "user", "content": "hi"}], "sys"))

    assert "".join(d.text for d in deltas if d.kind == "text") == "Hello"
    assert [d.text for d in deltas if d.kind == "reasoning"] == ["hmm"]
    assert [d.data for d in deltas if d.kind == "usage"] == [{"input": 5, "output": 2}]
    assert seen["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert seen["auth"] == "Bearer k"


async def test_openai_error_status_raises_provider_error():
    def handler(request):
        return httpx.Response(404, json={"error": {"message": "model not found"}})

    ep = Endpoint("x", "openai", "http://x/v1")
    async with _client(handler) as http:
        with pytest.raises(providers.ProviderError, match="model not found"):
            await _collect(providers.stream_chat(http, ep, "m", [{"role": "user", "content": "hi"}]))


async def test_history_strips_extra_fields():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse())

    ep = Endpoint("x", "openai", "http://x/v1")
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning": "r", "anthropic_content": [{"type": "text", "text": "a"}]},
    ]
    async with _client(handler) as http:
        await _collect(providers.stream_chat(http, ep, "m", history))
    assert seen["body"]["messages"] == [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]


# ── Ollama native ──────────────────────────────────────────────────────

async def test_ollama_stream_thinking_and_speed():
    def handler(request):
        assert request.url.path == "/api/chat"
        lines = [
            {"message": {"role": "assistant", "content": "", "thinking": "consider"}, "done": False},
            {"message": {"role": "assistant", "content": "Yes"}, "done": False},
            {"message": {"role": "assistant", "content": ""}, "done": True,
             "prompt_eval_count": 3, "eval_count": 10, "eval_duration": 2_000_000_000},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(l) for l in lines).encode())

    ep = Endpoint("Ollama", "ollama", "http://localhost:11434")
    async with _client(handler) as http:
        deltas = await _collect(providers.stream_chat(http, ep, "qwen3", [{"role": "user", "content": "hi"}]))
    assert [(d.kind, d.text) for d in deltas if d.kind in ("text", "reasoning")] == [("reasoning", "consider"), ("text", "Yes")]
    usage = next(d.data for d in deltas if d.kind == "usage")
    assert usage["output"] == 10 and usage["tps"] == pytest.approx(5.0)


# ── local detection ────────────────────────────────────────────────────

async def test_detect_local_ignores_non_model_servers():
    def handler(request):
        if request.url.port == 11434:
            return httpx.Response(200, json={"models": [{"name": "llama3.2:3b"}]})
        if request.url.port == 8080:  # e.g. SearXNG answering on llama.cpp's port
            return httpx.Response(200, text="<!DOCTYPE html><html>search</html>")
        raise httpx.ConnectError("refused", request=request)

    async with _client(handler) as http:
        found = await providers.detect_local(http)
        assert [ep.name for ep in found] == ["Ollama"]
        assert await providers.list_models(http, found[0]) == ["llama3.2:3b"]


# ── config ─────────────────────────────────────────────────────────────

def test_config_endpoints_and_env_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_KEY", "secret")
    for var in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    path = tmp_path / "config.toml"
    path.write_text(
        'system_prompt = "be brief"\n'
        '[[endpoints]]\nname = "groq"\nurl = "https://api.groq.com/openai/v1/"\napi_key_env = "GROQ_KEY"\n'
        '[[endpoints]]\nname = "box"\nkind = "ollama"\nurl = "http://box:11434/api"\n'
    )
    cfg = load_config(path)
    assert cfg.system_prompt == "be brief"
    groq, box = cfg.endpoints
    assert (groq.kind, groq.url, groq.api_key) == ("openai", "https://api.groq.com/openai/v1", "secret")
    assert box.url == "http://box:11434"


def test_config_adds_cloud_endpoint_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cfg = load_config(tmp_path / "missing.toml")
    assert [(e.name, e.kind) for e in cfg.endpoints] == [("Anthropic", "anthropic")]


def test_config_rejects_unknown_kind(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[[endpoints]]\nname = "x"\nkind = "gemini"\nurl = "http://x"\n')
    with pytest.raises(ConfigError, match="kind"):
        load_config(path)


# ── sessions ───────────────────────────────────────────────────────────

def test_store_roundtrip_and_history_filter(tmp_path):
    store = Store(tmp_path)
    s = Session(title="t", messages=[
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "error": "HTTP 500"},
        {"role": "assistant", "content": "a"},
    ])
    store.save(s)
    (loaded,) = store.list()
    assert loaded.id == s.id and loaded.messages == s.messages
    assert [m["content"] for m in loaded.history()] == ["q", "a"]
    store.delete(s.id)
    assert store.list() == []


# ── app smoke test ─────────────────────────────────────────────────────

async def test_app_streams_reply_and_saves_session(tmp_path, monkeypatch):
    from odysseus_tui.app import OdysseusTUI
    from odysseus_tui.config import Config
    from odysseus_tui.widgets import AssistantMessage

    monkeypatch.setenv("ODYSSEUS_TUI_CONFIG", str(tmp_path / "none.toml"))

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "tiny"}]})
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"content": "<think>ok</think>**Hi** there"}}]},
            {"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": 3}},
        ))

    config = Config(endpoints=[Endpoint("fake", "openai", "http://fake/v1")], auto_detect=False)
    store = Store(tmp_path / "data")
    app = OdysseusTUI(config, store, http=_client(handler))
    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        assert app.model == ("fake", "tiny")
        await pilot.press(*"hello", "enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(app.query(AssistantMessage)) == 1

    (saved,) = store.list()
    assert saved.title == "hello"
    reply = saved.messages[-1]
    assert reply["content"] == "**Hi** there" and reply["reasoning"] == "ok"
    assert reply["stats"].startswith("3 tok")


# ── tool calling ───────────────────────────────────────────────────────

async def test_openai_tool_call_arguments_streamed_in_pieces():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=_sse(
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "web_search", "arguments": '{"que'}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": 'ry": "python"}'}}]}}]},
        ))

    ep = Endpoint("x", "openai", "http://x/v1")
    tools = [{"name": "web_search", "description": "d", "parameters": {"type": "object", "properties": {}}}]
    async with _client(handler) as http:
        deltas = await _collect(providers.stream_chat(http, ep, "m", [{"role": "user", "content": "q"}], tools=tools))
    assert [d.data for d in deltas if d.kind == "tool_call"] == [{"id": "call_1", "name": "web_search", "arguments": {"query": "python"}}]
    assert seen["body"]["tools"][0] == {"type": "function", "function": tools[0]}


async def test_ollama_tool_calls_and_history_format():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        line = {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "read_email", "arguments": {"uid": "42"}}}]}, "done": True}
        return httpx.Response(200, content=json.dumps(line).encode())

    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "list_emails", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "list_emails", "content": "[uid 42] hi"},
    ]
    ep = Endpoint("Ollama", "ollama", "http://localhost:11434")
    async with _client(handler) as http:
        deltas = await _collect(providers.stream_chat(http, ep, "m", history, tools=[{"name": "read_email", "description": "", "parameters": {}}]))
    (call,) = [d.data for d in deltas if d.kind == "tool_call"]
    assert call["name"] == "read_email" and call["arguments"] == {"uid": "42"} and call["id"].startswith("call_")
    sent = seen["body"]["messages"]
    assert sent[1]["tool_calls"] == [{"function": {"name": "list_emails", "arguments": {}}}]
    assert sent[2] == {"role": "tool", "content": "[uid 42] hi", "tool_name": "list_emails"}


def test_anthropic_history_groups_tool_results_in_one_user_turn():
    history = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "checking", "tool_calls": [
            {"id": "t1", "name": "a", "arguments": {"x": 1}}, {"id": "t2", "name": "b", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "a", "content": "one"},
        {"role": "tool", "tool_call_id": "t2", "name": "b", "content": "bad", "is_error": True},
    ]
    out = providers._anthropic_messages(history)
    assert out[1]["content"] == [
        {"type": "text", "text": "checking"},
        {"type": "tool_use", "id": "t1", "name": "a", "input": {"x": 1}},
        {"type": "tool_use", "id": "t2", "name": "b", "input": {}},
    ]
    assert len(out) == 3 and out[2]["role"] == "user"
    assert [b["tool_use_id"] for b in out[2]["content"]] == ["t1", "t2"]
    assert out[2]["content"][1]["is_error"] is True


def test_tools_unsupported_errors_detected():
    assert providers.tools_unsupported('HTTP 400: registry.ollama.ai/library/gemma3:12b does not support tools')
    assert providers.tools_unsupported("HTTP 500: tools param requires --jinja flag")
    assert not providers.tools_unsupported("HTTP 404: model not found")


def test_validate_args_coerces_and_rejects():
    from odysseus_tui.tools import params, validate_args

    schema = params(["uid"], uid={"type": "string"}, limit={"type": "integer"}, read={"type": "boolean"},
                    freshness={"type": "string", "enum": ["day", "week"]})
    args = {"uid": 7, "limit": "5", "read": "false"}
    assert validate_args(schema, args) is None and args == {"uid": "7", "limit": 5, "read": False}
    assert "missing" in validate_args(schema, {"limit": 1})
    assert "unknown" in validate_args(schema, {"uid": "1", "bogus": 1})
    assert "one of" in validate_args(schema, {"uid": "1", "freshness": "hour"})


# ── web tools ──────────────────────────────────────────────────────────

async def test_web_search_uses_brave_key_and_formats_results():
    from odysseus_tui.tools.web import web_tools

    seen = {}

    def handler(request):
        seen["token"] = request.headers.get("x-subscription-token")
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"web": {"results": [
            {"title": "Python <strong>3.15</strong>", "url": "https://python.org", "description": "Release &amp; notes", "age": "2 days ago"}]}})

    async with _client(handler) as http:
        tools = {t.name: t for t in web_tools(http, "brave-key")}
        out = await tools["web_search"].run({"query": "python", "count": 50, "freshness": "week"})
    assert seen["token"] == "brave-key"
    assert seen["params"] == {"q": "python", "count": "20", "freshness": "pw"}
    assert out == "1. Python 3.15\n   https://python.org\n   2 days ago · Release & notes"


async def test_web_search_absent_without_key():
    from odysseus_tui.tools.web import web_tools

    async with _client(lambda r: httpx.Response(500)) as http:
        assert [t.name for t in web_tools(http, "")] == ["web_fetch"]


async def test_web_fetch_refuses_local_addresses():
    from odysseus_tui.tools import ToolError
    from odysseus_tui.tools.web import web_tools

    async with _client(lambda r: httpx.Response(200, text="secret")) as http:
        (fetch,) = web_tools(http, "")
        for url in ("http://127.0.0.1:11434/api/tags", "http://192.168.1.1/", "file:///etc/passwd"):
            with pytest.raises(ToolError):
                await fetch.run({"url": url})


async def test_web_fetch_follows_redirects_and_extracts_text():
    from odysseus_tui.tools.web import web_tools

    async def allow(url):
        return None

    def handler(request):
        if request.url.path == "/old":
            return httpx.Response(301, headers={"location": "/new"})
        return httpx.Response(200, headers={"content-type": "text/html"}, text=(
            "<html><head><title>Doc</title><style>x{}</style></head>"
            "<body><script>evil()</script><h1>Hello</h1><p>World &amp; more</p><ul><li>a</li></ul></body></html>"))

    async with _client(handler) as http:
        (fetch,) = web_tools(http, "", check_url=allow)
        out = await fetch.run({"url": "https://example.com/old"})
    assert out.startswith("# Doc\nhttps://example.com/new")
    assert "Hello" in out and "World & more" in out and "- a" in out
    assert "evil" not in out and "x{}" not in out


# ── email helpers ──────────────────────────────────────────────────────

def test_special_folders_found_from_list_response():
    from odysseus_tui.tools.email import find_special, parse_list

    folders = parse_list([
        b'(\\HasNoChildren) "/" "INBOX"',
        b'(\\HasNoChildren \\Drafts) "/" "[Gmail]/Drafts"',
        b'(\\HasNoChildren \\All) "/" "[Gmail]/All Mail"',
        b'(\\HasNoChildren \\Trash) "/" "[Gmail]/Trash"',
        b'(\\HasNoChildren) "." Sent',
    ])
    assert find_special(folders, "drafts") == "[Gmail]/Drafts"
    assert find_special(folders, "archive") == "[Gmail]/All Mail"
    assert find_special(folders, "trash") == "[Gmail]/Trash"
    assert find_special(folders, "sent") == "Sent"  # by name when the server has no flags


def test_icloud_folder_names_found_without_flags():
    from odysseus_tui.tools.email import find_special, parse_list

    folders = parse_list([b'() "/" "INBOX"', b'() "/" "Drafts"', b'() "/" "Sent Messages"',
                          b'() "/" "Deleted Messages"', b'() "/" "Archive"', b'() "/" "Junk"'])
    assert [find_special(folders, r) for r in ("drafts", "sent", "archive", "trash")] == \
        ["Drafts", "Sent Messages", "Archive", "Deleted Messages"]


def test_fetch_response_parsed_into_summaries():
    from odysseus_tui.tools.email import parse_fetch, summarize

    header = b"From: Ana <ana@example.com>\r\nSubject: =?utf-8?q?Caf=C3=A9?=\r\nDate: Tue, 24 Nov 2026 09:30:00 +0000\r\n\r\n"
    data = [(b"3 (UID 42 FLAGS (\\Flagged) BODY[HEADER.FIELDS (FROM SUBJECT DATE)] {99}", header), b")"]
    ((uid, flags, payload),) = parse_fetch(data)
    line = summarize(uid, flags, payload)
    assert line.startswith("[uid 42] (unread) ★ 2026-11-24")
    assert "Ana <ana@example.com> — Café" in line


def test_reply_threads_and_prefixes_subject():
    from email import message_from_bytes, policy

    from odysseus_tui.config import EmailAccount
    from odysseus_tui.tools.email import build_message

    acct = EmailAccount("me", "me@example.com", "imap.example.com", "smtp.example.com", "pw")
    original = message_from_bytes(
        b"From: ana@example.com\r\nSubject: Lunch\r\nMessage-ID: <abc@example.com>\r\n\r\nhi", policy=policy.default)
    msg = build_message(acct, "ana@example.com", "", "Sounds good", original=original)
    assert msg["Subject"] == "Re: Lunch"
    assert msg["In-Reply-To"] == "<abc@example.com>" and msg["References"] == "<abc@example.com>"
    assert msg["From"] == "me@example.com"
    acct.display_name = "Al"
    assert build_message(acct, "a@x.com", "s", "b")["From"] == "Al <me@example.com>"


def test_email_account_config(tmp_path, monkeypatch):
    monkeypatch.setenv("MAIL_PW", "app-password")
    path = tmp_path / "config.toml"
    path.write_text('[[email]]\nname = "work"\naddress = "me@x.com"\nimap_host = "imap.x.com"\n'
                    'smtp_host = "smtp.x.com"\nsmtp_port = 587\npassword_env = "MAIL_PW"\n')
    (acct,) = load_config(path).email
    assert (acct.login, acct.password, acct.smtp_port, acct.imap_port) == ("me@x.com", "app-password", 587, 993)
    path.write_text('[[email]]\nname = "work"\naddress = "me@x.com"\nimap_host = "i"\nsmtp_host = "s"\n')
    cfg = load_config(path)  # a missing password skips the account instead of failing startup
    assert cfg.email == [] and "no password" in cfg.warnings[0]
    # A password pasted into password_env must never be echoed back.
    path.write_text('[[email]]\nname = "work"\naddress = "me@x.com"\nimap_host = "i"\nsmtp_host = "s"\n'
                    'password_env = "abcd efgh ijkl mnop"\n')
    (warning,) = load_config(path).warnings
    assert "abcd" not in warning and "NAME of an environment variable" in warning


# ── app tool loop ──────────────────────────────────────────────────────

async def test_app_runs_tool_with_approval_then_answers(tmp_path, monkeypatch):
    from odysseus_tui.app import OdysseusTUI
    from odysseus_tui.config import Config
    from odysseus_tui.tools import Tool, params
    from odysseus_tui.widgets import ToolCallView

    monkeypatch.setenv("ODYSSEUS_TUI_CONFIG", str(tmp_path / "none.toml"))
    requests = []

    def handler(request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "tiny"}]})
        body = json.loads(request.content)
        requests.append(body)
        if len(requests) == 1:
            return httpx.Response(200, content=_sse({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "send_email", "arguments": '{"to": "ana@x.com", "body": "hi"}'}}]}}]}))
        return httpx.Response(200, content=_sse({"choices": [{"delta": {"content": "Sent it."}}]}))

    sent = []

    async def fake_send(args):
        sent.append(args)
        return "Sent."

    config = Config(endpoints=[Endpoint("fake", "openai", "http://fake/v1")], auto_detect=False)
    store = Store(tmp_path / "data")
    app = OdysseusTUI(config, store, http=_client(handler))
    async with app.run_test() as pilot:
        await pilot.pause()
        await app.workers.wait_for_complete()
        app.tools = {"send_email": Tool("send_email", "Send", params(["to", "body"], to={"type": "string"}, body={"type": "string"}),
                                        fake_send, confirm=lambda a: f"To: {a['to']}")}
        await pilot.press(*"email ana", "enter")
        for _ in range(50):
            await pilot.pause(0.02)
            if app.screen.__class__.__name__ == "Approve":
                break
        assert app.screen.__class__.__name__ == "Approve"
        await pilot.press("y")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert len(app.query(ToolCallView)) == 1

    assert sent == [{"to": "ana@x.com", "body": "hi"}]
    second = requests[1]["messages"]
    assert second[-2]["tool_calls"][0]["function"]["name"] == "send_email"
    assert second[-1] == {"role": "tool", "tool_call_id": "c1", "content": "Sent."}
    roles = [m["role"] for m in store.list()[0].messages]
    assert roles == ["user", "assistant", "tool", "assistant"]


def test_env_file_next_to_config_supplies_passwords(tmp_path, monkeypatch):
    monkeypatch.delenv("TUI_TEST_PW", raising=False)
    monkeypatch.setenv("TUI_TEST_SHELL", "from-shell")
    (tmp_path / ".env").write_text(
        '# comment\nexport TUI_TEST_PW="pass word"\nTUI_TEST_SHELL=from-file\nnot a line\n')
    path = tmp_path / "config.toml"
    path.write_text('[[email]]\nname = "w"\naddress = "me@x.com"\nimap_host = "i"\nsmtp_host = "s"\n'
                    'password_env = "TUI_TEST_PW"\n')
    (acct,) = load_config(path).email
    assert acct.password == "pass word"
    import os
    assert os.environ["TUI_TEST_SHELL"] == "from-shell"  # the shell wins
    monkeypatch.delenv("TUI_TEST_PW")


def test_empty_imap_search_is_no_messages_not_a_crash():
    from odysseus_tui.tools import ToolError
    from odysseus_tui.tools.email import search_uids

    assert search_uids("OK", [None]) == []  # iCloud: no matches
    assert search_uids("OK", [b""]) == []
    assert search_uids("OK", [b"4 9 12"]) == [b"4", b"9", b"12"]
    with pytest.raises(ToolError):
        search_uids("NO", [b"bad criteria"])


def test_search_combines_unread_with_date():
    from odysseus_tui.config import EmailAccount
    from odysseus_tui.tools.email import Mailbox

    class FakeConn:
        capabilities = ()

        def select(self, folder, readonly=True):
            return "OK", [b"3"]

        def uid(self, command, *args):
            self.last = (command, args)
            return "OK", [None]

    conn = FakeConn()
    box = Mailbox(EmailAccount("a", "a@x.com", "i", "s", "pw"))
    box.imap = lambda: __import__("contextlib").nullcontext(conn)
    assert box.search("INBOX", 20, "", "", "2026-11-27", unread_only=True) == "No messages."
    assert conn.last == ("SEARCH", (None, "UNSEEN", "SINCE", "27-Nov-2026"))

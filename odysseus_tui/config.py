"""Configuration for odysseus-tui.

Local servers (Ollama on :11434, llama.cpp on :8080, LM Studio on :1234) are
detected automatically, and cloud endpoints are added when their API key is in
the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY). Anything
else goes in ~/.config/odysseus-tui/config.toml (or $ODYSSEUS_TUI_CONFIG):

    system_prompt = "You are a concise assistant."
    default_model = "Ollama/qwen3:8b"     # "<endpoint name>/<model>"
    auto_detect = true                    # probe the local ports above
    max_tokens = 64000                    # output cap for Anthropic models
    ollama_context = 16384                # context Ollama loads models with (its own default is 4096)

Models — one [[models]] entry per model (or per provider, to list all its
models). Three shapes:

    # 1. A cloud API. `provider` fills in the URL and the key's env var
    #    (see PROVIDERS below); put the key itself in .env.
    [[models]]
    name = "deepseek"
    provider = "deepseek"                 # key from $DEEPSEEK_API_KEY
    model = "deepseek-chat"               # omit to list every model the API offers

    # 2. A server the TUI starts when you pick the model and stops when you
    #    quit (only one TUI-started server runs at a time). {port} is
    #    replaced with `port`.
    [[models]]
    name = "bonsai"
    port = 8090
    command = "~/llama/bin/llama-server -m ~/models/bonsai.gguf -ngl 99 -c 65536 --jinja --port {port}"
    ready_timeout = 300                   # seconds to wait for the model to load

    # 3. A server elsewhere, e.g. on the local network.
    [[models]]
    name = "gpu-box"
    url = "http://192.168.1.20:8080/v1"   # OpenAI-compatible (llama.cpp, vLLM, LM Studio, ...)
    # kind = "ollama"                     # for an Ollama host: url = "http://192.168.1.30:11434"

Any entry can also set api_key / api_key_env, kind (openai | ollama |
anthropic) and url to override the preset, and max_tokens to cap output
(reasoning models spend part of it thinking, so keep it generous), and context
(the model's context window, shown in the chat usage bar; read from -c for
launched llama.cpp servers and known for Helipod models). The older [[endpoints]] section
(name, kind, url, api_key(_env), models = [...]) still works.

Presets — saved system prompts, chosen per chat with F3. A preset can also
pick a model and turn tools on or off:

    [[presets]]
    name = "translator"
    system_prompt = "Translate everything the user writes between English and Indonesian."
    model = "helipod/qwen3.7-flash"       # optional, "<endpoint name>/<model>"
    tools = false                         # optional

memory = true                             # remember facts about you across chats (F4 to view)
workspace = "~/coding/odysseus"           # folder for file and git tools (default: where you start the TUI)

Secrets can live in a .env file next to this config (KEY=VALUE lines, e.g.
GMAIL_APP_PASSWORD=...); variables already exported in the shell take priority.

Tools: web_search needs a Brave key (brave_api_key or $BRAVE_API_KEY);
email tools appear once an account is configured:

    [[email]]
    name = "personal"
    address = "al@example.com"
    imap_host = "imap.gmail.com"          # SSL, port 993 unless imap_port is set
    smtp_host = "smtp.gmail.com"          # port 465 = SSL, 587 = STARTTLS
    password_env = "GMAIL_APP_PASSWORD"   # or password = "..."
    # username defaults to address; display_name sets the sender name;
    # drafts/sent/archive/trash folders are detected from the server, or set
    # drafts_folder = "..." etc.
    #
    # iCloud (including iCloud+ custom domains): imap_host = "imap.mail.me.com",
    # smtp_host = "smtp.mail.me.com", smtp_port = 587, username = your
    # @icloud.com address, and an app-specific password from account.apple.com.
"""
from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

KINDS = ("openai", "ollama", "anthropic")

# provider preset -> (kind, base url, env var holding the key)
PROVIDERS = {
    "anthropic": ("anthropic", "", "ANTHROPIC_API_KEY"),
    "openai": ("openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("openai", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "qwen": ("openai", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "openrouter": ("openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("openai", "https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "mistral": ("openai", "https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
    "gemini": ("openai", "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "xai": ("openai", "https://api.x.ai/v1", "XAI_API_KEY"),
    "moonshot": ("openai", "https://api.moonshot.ai/v1", "MOONSHOT_API_KEY"),
    "together": ("openai", "https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    # Helipod AI Gateway: Claude, GPT, Gemini, DeepSeek, GLM, Kimi, Qwen, ... behind one key.
    "helipod": ("openai", "https://ai.helipod.io/v1", "HELIPOD_AI_KEY"),
    "ollama": ("ollama", "http://localhost:11434", ""),
}


def config_path() -> Path:
    return Path(os.environ.get("ODYSSEUS_TUI_CONFIG", "~/.config/odysseus-tui/config.toml")).expanduser()


def data_dir() -> Path:
    return Path(os.environ.get("ODYSSEUS_TUI_DATA", "~/.local/share/odysseus-tui")).expanduser()


@dataclass
class Launch:
    """How to start a model server that the TUI owns."""
    command: str
    port: int
    ready_timeout: float = 300.0


@dataclass
class Endpoint:
    name: str
    kind: str
    url: str
    api_key: str = ""
    models: list[str] = field(default_factory=list)
    local: bool = False
    launch: Launch | None = None
    max_tokens: int | None = None  # per-model output cap; None = the server's default
    context: int | None = None  # context window in tokens, for the chat usage bar


@dataclass
class EmailAccount:
    name: str
    address: str
    imap_host: str
    smtp_host: str
    password: str
    username: str = ""
    display_name: str = ""
    imap_port: int = 993
    smtp_port: int = 465
    drafts_folder: str = ""
    sent_folder: str = ""
    archive_folder: str = ""
    trash_folder: str = ""

    @property
    def login(self) -> str:
        return self.username or self.address


@dataclass
class Preset:
    name: str
    system_prompt: str
    model: str = ""
    tools: bool | None = None


@dataclass
class Config:
    endpoints: list[Endpoint] = field(default_factory=list)
    system_prompt: str = ""
    default_model: str = ""
    auto_detect: bool = True
    max_tokens: int = 64000
    ollama_context: int = 16384
    tools: bool = True
    brave_api_key: str = ""
    email: list[EmailAccount] = field(default_factory=list)
    presets: list[Preset] = field(default_factory=list)
    memory: bool = True
    workspace: str = ""
    warnings: list[str] = field(default_factory=list)


class ConfigError(Exception):
    pass


# Cloud endpoints that appear without any config once their key is exported.
_ENV_ENDPOINTS = (
    ("Anthropic", "anthropic", "", "ANTHROPIC_API_KEY"),
    ("OpenAI", "openai", "https://api.openai.com/v1", "OPENAI_API_KEY"),
    ("OpenRouter", "openai", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
)


def _endpoint(raw: dict, index: int) -> Endpoint:
    name = str(raw.get("name") or "").strip()
    if not name:
        raise ConfigError(f"endpoints[{index}] needs a name")
    kind = str(raw.get("kind") or "openai").strip().lower()
    if kind not in KINDS:
        raise ConfigError(f"endpoint {name!r}: kind must be one of {', '.join(KINDS)}")
    url = str(raw.get("url") or "").strip().rstrip("/")
    if not url and kind != "anthropic":
        raise ConfigError(f"endpoint {name!r} needs a url")
    if kind == "ollama" and url.endswith("/api"):
        url = url[: -len("/api")]
    api_key = str(raw.get("api_key") or "")
    if not api_key and raw.get("api_key_env"):
        api_key = os.environ.get(str(raw["api_key_env"]), "")
    models = [str(m) for m in raw.get("models") or []]
    return Endpoint(name=name, kind=kind, url=url, api_key=api_key, models=models)


class MissingPassword(ConfigError):
    pass


class MissingKey(ConfigError):
    pass


def _model_entry(raw: dict, index: int) -> Endpoint:
    name = str(raw.get("name") or "").strip()
    if not name:
        raise ConfigError(f"models[{index}] needs a name")
    provider = str(raw.get("provider") or "").strip().lower()
    if provider and provider not in PROVIDERS:
        raise ConfigError(f"model {name!r}: unknown provider {provider!r} (known: {', '.join(PROVIDERS)})")
    kind, url, key_env = PROVIDERS.get(provider, ("openai", "", ""))
    kind = str(raw.get("kind") or kind).strip().lower()
    if kind not in KINDS:
        raise ConfigError(f"model {name!r}: kind must be one of {', '.join(KINDS)}")

    model = raw.get("model")
    models = [str(m) for m in model] if isinstance(model, list) else [str(model)] if model else []

    launch = None
    if raw.get("command"):
        port = raw.get("port")
        if not isinstance(port, int):
            m = re.search(r"--port[ =](\d+)", str(raw["command"]))
            port = int(m.group(1)) if m else None
        if not port:
            raise ConfigError(f"model {name!r}: set port (the command's server port)")
        launch = Launch(str(raw["command"]), port, float(raw.get("ready_timeout") or 300))
        url = f"http://127.0.0.1:{port}/v1"
        models = models or [name]  # single-model servers answer to any model name
    url = str(raw.get("url") or url).strip().rstrip("/")
    if not url and kind != "anthropic":
        raise ConfigError(f"model {name!r} needs a provider, url or command")
    if kind == "ollama" and url.endswith("/api"):
        url = url[: -len("/api")]

    api_key = str(raw.get("api_key") or "")
    key_env = str(raw.get("api_key_env") or key_env)
    if not api_key and key_env:
        api_key = os.environ.get(key_env, "")
        if not api_key and not launch and kind != "ollama":
            raise MissingKey(f"model {name!r} skipped: no API key (add {key_env}=... to .env)")
    max_tokens = int(raw["max_tokens"]) if raw.get("max_tokens") else None
    context = int(raw["context"]) if raw.get("context") else None
    if context is None and launch:
        m = re.search(r"(?:^|\s)(?:-c|--ctx-size)[ =](\d+)", launch.command)
        context = int(m.group(1)) if m and int(m.group(1)) > 0 else None
    return Endpoint(name=name, kind=kind, url=url, api_key=api_key, models=models, launch=launch,
                    max_tokens=max_tokens, context=context)


def _email_account(raw: dict, index: int) -> EmailAccount:
    name = str(raw.get("name") or raw.get("address") or "").strip()
    missing = [k for k in ("address", "imap_host", "smtp_host") if not raw.get(k)]
    if not name or missing:
        raise ConfigError(f"email[{index}] needs name, address, imap_host and smtp_host")
    password = str(raw.get("password") or "")
    if not password and raw.get("password_env"):
        password = os.environ.get(str(raw["password_env"]), "")
    if not password:
        env = str(raw.get("password_env") or "")
        if not env:
            hint = "set password or password_env"
        elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", env):
            hint = f"export {env}"
        else:
            # Never echo it: this is usually the password itself pasted into the wrong key.
            hint = "password_env must be the NAME of an environment variable; to put the password in this file use password = \"...\""
        raise MissingPassword(f"email account {name!r} skipped: no password ({hint})")
    folders = {k: str(raw.get(k) or "") for k in ("drafts_folder", "sent_folder", "archive_folder", "trash_folder")}
    return EmailAccount(
        name=name,
        address=str(raw["address"]),
        imap_host=str(raw["imap_host"]),
        smtp_host=str(raw["smtp_host"]),
        password=password,
        username=str(raw.get("username") or ""),
        display_name=str(raw.get("display_name") or ""),
        imap_port=int(raw.get("imap_port") or 993),
        smtp_port=int(raw.get("smtp_port") or 465),
        **folders,
    )


def load_env_file(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file into os.environ.

    Variables already set in the shell win. Values are never logged.
    """
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        os.environ.setdefault(key, value)


def load_config(path: Path | None = None) -> Config:
    path = path or config_path()
    load_env_file(path.parent / ".env")
    raw: dict = {}
    if path.exists():
        try:
            raw = tomllib.loads(path.read_text())
        except tomllib.TOMLDecodeError as e:
            raise ConfigError(f"{path}: {e}") from e

    warnings, email = [], []
    endpoints = [_endpoint(e, i) for i, e in enumerate(raw.get("endpoints") or [])]
    for i, m in enumerate(raw.get("models") or []):
        try:
            endpoints.append(_model_entry(m, i))
        except MissingKey as w:
            warnings.append(str(w))
    names = [e.name for e in endpoints]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ConfigError(f"duplicate model/endpoint names: {', '.join(dupes)}")
    ollama_context = int(raw.get("ollama_context") or 16384)
    for e in endpoints:
        if e.kind == "ollama" and not e.context:
            e.context = ollama_context
    configured_urls = {e.url for e in endpoints}
    for name, kind, url, env in _ENV_ENDPOINTS:
        key = os.environ.get(env, "")
        if key and name not in names and url not in configured_urls:
            if kind == "anthropic" and any(e.kind == "anthropic" and not e.url for e in endpoints):
                continue
            endpoints.append(Endpoint(name=name, kind=kind, url=url, api_key=key))

    for i, e in enumerate(raw.get("email") or []):
        try:
            email.append(_email_account(e, i))
        except MissingPassword as w:
            warnings.append(str(w))

    presets = []
    for i, p in enumerate(raw.get("presets") or []):
        name = str(p.get("name") or "").strip()
        if not name or not p.get("system_prompt"):
            raise ConfigError(f"presets[{i}] needs a name and a system_prompt")
        model = str(p.get("model") or "")
        if model and "/" not in model:
            raise ConfigError(f"preset {name!r}: model must look like \"<endpoint name>/<model>\"")
        presets.append(Preset(name, str(p["system_prompt"]), model, p["tools"] if isinstance(p.get("tools"), bool) else None))
    if len({p.name for p in presets}) != len(presets):
        raise ConfigError("preset names must be unique")

    return Config(
        endpoints=endpoints,
        presets=presets,
        memory=bool(raw.get("memory", True)),
        workspace=str(raw.get("workspace") or ""),
        system_prompt=str(raw.get("system_prompt") or ""),
        default_model=str(raw.get("default_model") or ""),
        auto_detect=bool(raw.get("auto_detect", True)),
        max_tokens=int(raw.get("max_tokens") or 64000),
        ollama_context=ollama_context,
        tools=bool(raw.get("tools", True)),
        brave_api_key=str(raw.get("brave_api_key") or os.environ.get("BRAVE_API_KEY", "")),
        email=email,
        warnings=warnings,
    )

"""Configuration for odysseus-tui.

Local servers (Ollama on :11434, llama.cpp on :8080, LM Studio on :1234) are
detected automatically, and cloud endpoints are added when their API key is in
the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY, OPENROUTER_API_KEY). Anything
else goes in ~/.config/odysseus-tui/config.toml (or $ODYSSEUS_TUI_CONFIG):

    system_prompt = "You are a concise assistant."
    default_model = "Ollama/qwen3:8b"     # "<endpoint name>/<model>"
    auto_detect = true                    # probe the local ports above
    max_tokens = 64000                    # output cap for Anthropic models

    [[endpoints]]
    name = "gpu-box"
    kind = "openai"                       # openai | ollama | anthropic
    url = "http://192.168.1.20:8080/v1"

    [[endpoints]]
    name = "Groq"
    kind = "openai"
    url = "https://api.groq.com/openai/v1"
    api_key_env = "GROQ_API_KEY"          # or api_key = "..."
    models = ["llama-3.3-70b-versatile"]  # optional; skips /models discovery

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


def config_path() -> Path:
    return Path(os.environ.get("ODYSSEUS_TUI_CONFIG", "~/.config/odysseus-tui/config.toml")).expanduser()


def data_dir() -> Path:
    return Path(os.environ.get("ODYSSEUS_TUI_DATA", "~/.local/share/odysseus-tui")).expanduser()


@dataclass
class Endpoint:
    name: str
    kind: str
    url: str
    api_key: str = ""
    models: list[str] = field(default_factory=list)
    local: bool = False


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
class Config:
    endpoints: list[Endpoint] = field(default_factory=list)
    system_prompt: str = ""
    default_model: str = ""
    auto_detect: bool = True
    max_tokens: int = 64000
    tools: bool = True
    brave_api_key: str = ""
    email: list[EmailAccount] = field(default_factory=list)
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

    endpoints = [_endpoint(e, i) for i, e in enumerate(raw.get("endpoints") or [])]
    names = {e.name for e in endpoints}
    if len(names) != len(endpoints):
        raise ConfigError("endpoint names must be unique")
    for name, kind, url, env in _ENV_ENDPOINTS:
        key = os.environ.get(env, "")
        if key and name not in names:
            endpoints.append(Endpoint(name=name, kind=kind, url=url, api_key=key))

    warnings, email = [], []
    for i, e in enumerate(raw.get("email") or []):
        try:
            email.append(_email_account(e, i))
        except MissingPassword as w:
            warnings.append(str(w))

    return Config(
        endpoints=endpoints,
        system_prompt=str(raw.get("system_prompt") or ""),
        default_model=str(raw.get("default_model") or ""),
        auto_detect=bool(raw.get("auto_detect", True)),
        max_tokens=int(raw.get("max_tokens") or 64000),
        tools=bool(raw.get("tools", True)),
        brave_api_key=str(raw.get("brave_api_key") or os.environ.get("BRAVE_API_KEY", "")),
        email=email,
        warnings=warnings,
    )

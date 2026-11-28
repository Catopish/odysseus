"""Token accounting per reply and per chat, and Helipod cost estimates."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from .config import Endpoint
from .helipod_prices import HELIPOD

WIB = timezone(timedelta(hours=7))


def is_helipod(ep: Endpoint | None) -> bool:
    return ep is not None and "ai.helipod.io" in ep.url


def is_peak(now: datetime) -> bool:
    local = now.astimezone(WIB)
    return local.weekday() < 5 and (8 <= local.hour < 11 or 13 <= local.hour < 17)


def helipod_cost(model: str, usage: dict, now: datetime | None = None) -> float | None:
    """Estimated Rupiah for one request, or None when the model's price is unknown."""
    entry = HELIPOD.get(model)
    if entry is None or not usage.get("output") and not usage.get("input"):
        return None
    now = now or datetime.now(timezone.utc)
    prices = entry["price"]
    if "peak" in entry and is_peak(now):
        prices = entry["peak"]
    long = entry.get("long")
    if long and (usage.get("input") or 0) > long[0]:
        prices = long[1]
    total_in = usage.get("input") or 0
    cached = min(usage.get("cached") or 0, total_in)
    rp_in, rp_cached, rp_out = prices
    return ((total_in - cached) * rp_in + cached * rp_cached + (usage.get("output") or 0) * rp_out) / 1_000_000


def context_window(ep: Endpoint | None, model: str) -> int | None:
    if ep is None:
        return None
    if ep.context:
        return ep.context
    if is_helipod(ep) and model in HELIPOD:
        return HELIPOD[model]["context"]
    return None


def fmt_tokens(n: int) -> str:
    if n < 1000:
        return str(n)
    if n < 100_000:
        return f"{n / 1000:.1f}k"
    if n < 1_000_000:
        return f"{n / 1000:.0f}k"
    return f"{n / 1_000_000:.2f}M"


def fmt_rp(value: float) -> str:
    if value < 10:
        return f"Rp {value:.2f}"
    return "Rp " + f"{value:,.0f}".replace(",", ".")


def chat_totals(messages: list[dict]) -> dict:
    """Totals over every model request in a chat. `context` is the size of the
    latest request (prompt + reply) — roughly what the next message resends."""
    totals = {"requests": 0, "input": 0, "output": 0, "cost": None, "context": 0}
    for m in messages:
        usage = m.get("usage")
        if not usage:
            continue
        totals["requests"] += m.get("requests", 1)
        totals["input"] += usage.get("input") or 0
        totals["output"] += usage.get("output") or 0
        if m.get("role") == "assistant":  # tool-internal calls (research) don't grow the chat itself
            totals["context"] = (usage.get("input") or 0) + (usage.get("output") or 0)
        if m.get("cost") is not None:
            totals["cost"] = (totals["cost"] or 0) + m["cost"]
    return totals


def usage_bar(totals: dict, window: int | None) -> tuple[str, str]:
    """Text for the chat usage bar and a level: "" / "warn" / "full"."""
    if not totals["requests"]:
        return "", ""
    parts = [
        f"this chat: {totals['requests']} request{'s' * (totals['requests'] != 1)}",
        f"↑{fmt_tokens(totals['input'])} in  ↓{fmt_tokens(totals['output'])} out",
    ]
    level = ""
    if window:
        share = totals["context"] / window
        parts.append(f"context {fmt_tokens(totals['context'])} / {fmt_tokens(window)} ({share:.0%})")
        level = "full" if share >= 0.85 else "warn" if share >= 0.6 else ""
    else:
        parts.append(f"context {fmt_tokens(totals['context'])}")
    if totals["cost"] is not None:
        parts.append(f"≈{fmt_rp(totals['cost'])}")
    if level:
        parts.append("Ctrl+N for a new chat")
    return "  ·  ".join(parts), level

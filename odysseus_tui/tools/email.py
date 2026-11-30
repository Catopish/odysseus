"""Email tools over IMAP/SMTP (stdlib only; blocking calls run in a thread)."""
from __future__ import annotations

import asyncio
import imaplib
import re
import smtplib
import ssl
import time
from contextlib import contextmanager
from datetime import datetime
from email import message_from_bytes, policy
from email.message import EmailMessage
from email.utils import formataddr, format_datetime, make_msgid, parsedate_to_datetime

from ..config import EmailAccount
from . import Tool, ToolError, clip, params
from .web import html_to_text

_LIST_LINE = re.compile(rb'\((?P<flags>[^)]*)\) (?P<delim>"[^"]*"|NIL) (?P<name>.+)')
_FETCH_META = re.compile(rb"UID (\d+).*?FLAGS \(([^)]*)\)", re.S)
SPECIAL_USE = {"drafts": rb"\Drafts", "sent": rb"\Sent", "archive": (rb"\Archive", rb"\All"), "trash": rb"\Trash"}
# Used when the server doesn't flag its special folders (iCloud, Outlook, ...).
BULK_CHUNK = 500
MAX_BULK = 50_000

FALLBACK_NAMES = {
    "drafts": ("Drafts",),
    "sent": ("Sent", "Sent Messages", "Sent Items", "Sent Mail"),
    "archive": ("Archive",),
    "trash": ("Trash", "Deleted Messages", "Deleted Items"),
}


def quote(name: str) -> str:
    return name if name.startswith('"') else '"' + name.replace("\\", "\\\\").replace('"', r"\"") + '"'


def parse_list(lines: list[bytes]) -> list[tuple[bytes, str]]:
    """IMAP LIST response lines -> [(flags, folder name)]."""
    out = []
    for line in lines:
        m = _LIST_LINE.match(line or b"")
        if m:
            name = m.group("name").strip()
            if name.startswith(b'"') and name.endswith(b'"'):
                name = name[1:-1].replace(rb"\"", b'"').replace(b"\\\\", b"\\")
            out.append((m.group("flags"), name.decode("utf-8", "replace")))
    return out


def find_special(folders: list[tuple[bytes, str]], role: str) -> str | None:
    wanted = SPECIAL_USE[role]
    wanted = wanted if isinstance(wanted, tuple) else (wanted,)
    for flag in wanted:
        for flags, name in folders:
            if flag.lower() in flags.lower().split():
                return name
    by_name = {name.lower(): name for _, name in folders}
    return next((by_name[n.lower()] for n in FALLBACK_NAMES[role] if n.lower() in by_name), None)


def parse_fetch(data: list) -> list[tuple[str, list[str], bytes]]:
    """imaplib FETCH response -> [(uid, flags, payload)]."""
    out = []
    for item in data:
        if isinstance(item, tuple) and len(item) >= 2:
            m = _FETCH_META.search(item[0])
            if m:
                out.append((m.group(1).decode(), m.group(2).decode().split(), item[1]))
    return out


def search_uids(typ: str, data: list) -> list[bytes]:
    """UIDs from a UID SEARCH reply; an empty match comes back as [None] or [b""]."""
    if typ != "OK":
        raise ToolError(f"search failed: {data[0].decode(errors='replace') if data and data[0] else typ}")
    return b" ".join(d for d in data if d).split()


def _date(value: str) -> str:
    try:
        return parsedate_to_datetime(value).astimezone().strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return value or "?"


def _since(value: str) -> str:
    try:
        return datetime.strptime(value, "%Y-%m-%d").strftime("%d-%b-%Y")
    except ValueError as e:
        raise ToolError("since must be a date like 2026-11-01") from e


def summarize(uid: str, flags: list[str], header_bytes: bytes) -> str:
    msg = message_from_bytes(header_bytes, policy=policy.default)
    unread = "\\Seen" not in flags
    star = " ★" if "\\Flagged" in flags else ""
    return f"[uid {uid}]{' (unread)' if unread else ''}{star} {_date(msg.get('Date', ''))} — {msg.get('From', '?')} — {msg.get('Subject', '(no subject)')}"


def body_text(msg) -> str:
    part = msg.get_body(preferencelist=("plain", "html"))
    if part is None:
        return ""
    content = part.get_content()
    if part.get_content_subtype() == "html":
        return html_to_text(content)[1]
    return content.strip()


def build_message(account: EmailAccount, to: str, subject: str, body: str, cc: str = "", original=None) -> EmailMessage:
    msg = EmailMessage()
    msg["From"] = formataddr((account.display_name, account.address))
    msg["To"] = to
    if cc:
        msg["Cc"] = cc
    if original is not None:
        orig_subject = original.get("Subject", "")
        subject = subject or (orig_subject if orig_subject.lower().startswith("re:") else f"Re: {orig_subject}")
        if original.get("Message-ID"):
            msg["In-Reply-To"] = original["Message-ID"]
            msg["References"] = " ".join(filter(None, [original.get("References", ""), original["Message-ID"]]))
    msg["Subject"] = subject
    msg["Date"] = format_datetime(datetime.now().astimezone())
    msg["Message-ID"] = make_msgid(domain=account.address.rsplit("@", 1)[-1])
    msg.set_content(body)
    return msg


class Mailbox:
    def __init__(self, account: EmailAccount) -> None:
        self.account = account
        self._folders: list[tuple[bytes, str]] | None = None

    @contextmanager
    def imap(self):
        try:
            conn = imaplib.IMAP4_SSL(self.account.imap_host, self.account.imap_port, timeout=30)
            conn.login(self.account.login, self.account.password)
        except (imaplib.IMAP4.error, OSError) as e:
            raise ToolError(f"IMAP login to {self.account.imap_host} failed: {e}") from e
        try:
            yield conn
        except imaplib.IMAP4.error as e:
            raise ToolError(f"IMAP error: {e}") from e
        finally:
            try:
                conn.logout()
            except Exception:
                pass

    def folder(self, conn, role: str) -> str:
        configured = getattr(self.account, f"{role}_folder")
        if configured:
            return configured
        if self._folders is None:
            typ, data = conn.list()
            self._folders = parse_list(data if typ == "OK" else [])
        found = find_special(self._folders, role)
        if not found:
            raise ToolError(f"no {role} folder found on the server; set {role}_folder in the config")
        return found

    def _select(self, conn, folder: str, readonly: bool = True) -> None:
        typ, data = conn.select(quote(folder), readonly=readonly)
        if typ != "OK":
            raise ToolError(f"cannot open folder {folder!r}: {data[0].decode(errors='replace') if data else typ}")

    def _headers(self, conn, uids: list[bytes]) -> str:
        if not uids:
            return "No messages."
        typ, data = conn.uid("FETCH", b",".join(uids), "(UID FLAGS BODY.PEEK[HEADER.FIELDS (FROM SUBJECT DATE)])")
        rows = {uid: summarize(uid, flags, payload) for uid, flags, payload in parse_fetch(data)}
        return "\n".join(rows[u.decode()] for u in uids if u.decode() in rows)

    def check(self) -> str:
        """Log in and report which special folders were found (for --check-email)."""
        with self.imap() as conn:
            lines = [f"IMAP login OK ({self.account.login} @ {self.account.imap_host})"]
            for role in ("drafts", "sent", "archive", "trash"):
                try:
                    lines.append(f"  {role:8} {self.folder(conn, role)}")
                except ToolError:
                    lines.append(f"  {role:8} (not found — set {role}_folder)")
            self._select(conn, "INBOX")
            lines.append(f"  INBOX    {len(search_uids(*conn.uid('SEARCH', None, 'UNSEEN')))} unread")
        return "\n".join(lines)

    def list_folders(self) -> str:
        with self.imap() as conn:
            typ, data = conn.list()
            return "\n".join(name for _, name in parse_list(data)) or "No folders."

    def list_emails(self, folder: str, limit: int, unread_only: bool) -> str:
        with self.imap() as conn:
            self._select(conn, folder)
            uids = search_uids(*conn.uid("SEARCH", None, "UNSEEN" if unread_only else "ALL"))[-limit:][::-1]
            return self._headers(conn, uids)

    def _find(self, conn, sel: dict) -> list[bytes]:
        """UIDs in the selected folder matching a selection: explicit uids, a Gmail search,
        or IMAP criteria (query, sender, since, before, unread_only); all=true for everything."""
        if sel.get("uids"):
            uids = [str(u).strip() for u in sel["uids"]]
            if not all(u.isdigit() for u in uids):
                raise ToolError("uids must be numbers from list_emails or search_emails")
            return [u.encode() for u in uids]
        if sel.get("gmail_search"):
            if "X-GM-EXT-1" not in conn.capabilities:
                raise ToolError("gmail_search only works on Gmail accounts; use query/sender/since instead")
            conn._encoding = "utf-8"
            return search_uids(*conn.uid("SEARCH", "CHARSET", "UTF-8", "X-GM-RAW", quote(sel["gmail_search"])))
        criteria: list[str] = ["UNSEEN"] if sel.get("unread_only") else []
        if sel.get("query"):
            criteria += ["TEXT", quote(sel["query"])]
        if sel.get("sender"):
            criteria += ["FROM", quote(sel["sender"])]
        if sel.get("since"):
            criteria += ["SINCE", _since(sel["since"])]
        if sel.get("before"):
            criteria += ["BEFORE", _since(sel["before"])]
        if not criteria:
            if not sel.get("all"):
                raise ToolError("give uids, a filter (query, sender, since, before, unread_only, gmail_search) or all=true")
            criteria = ["ALL"]
        text = (sel.get("query") or "") + (sel.get("sender") or "")
        if text.isascii():
            return search_uids(*conn.uid("SEARCH", None, *criteria))
        conn._encoding = "utf-8"
        return search_uids(*conn.uid("SEARCH", "CHARSET", "UTF-8", *criteria))

    def search(self, folder: str, limit: int, query: str, sender: str, since: str, unread_only: bool = False) -> str:
        if not (query or sender or since or unread_only):
            raise ToolError("give at least one of query, sender, since or unread_only")
        with self.imap() as conn:
            self._select(conn, folder)
            uids = self._find(conn, {"query": query, "sender": sender, "since": since,
                                     "unread_only": unread_only})[-limit:][::-1]
            return self._headers(conn, uids)

    def bulk_preview(self, folder: str, action: str, sel: dict) -> str:
        """What a bulk action would touch: the count and the newest few messages."""
        with self.imap() as conn:
            self._select(conn, folder)
            uids = self._find(conn, sel)
            if not uids:
                return f"No messages in {folder} match, so nothing will change."
            sample = self._headers(conn, uids[-8:][::-1])
        more = f"\n… and {len(uids) - 8} more" if len(uids) > 8 else ""
        verb = {"trash": "move to Trash", "archive": "archive"}.get(action, action.replace("_", " "))
        return f"{verb[0].upper()}{verb[1:]} {len(uids)} message{'s' * (len(uids) != 1)} in {self.account.name} / {folder}:\n\n{sample}{more}"

    def bulk(self, folder: str, action: str, sel: dict) -> str:
        with self.imap() as conn:
            target = self.folder(conn, action) if action in ("archive", "trash") else None
            self._select(conn, folder, readonly=False)
            uids = self._find(conn, sel)
            if not uids:
                return "No messages matched; nothing changed."
            if len(uids) > MAX_BULK:
                raise ToolError(f"{len(uids)} messages match; narrow the filter (limit {MAX_BULK} per call)")
            can_move = "MOVE" in conn.capabilities
            for i in range(0, len(uids), BULK_CHUNK):
                chunk = b",".join(uids[i:i + BULK_CHUNK])
                if action in ("mark_read", "mark_unread"):
                    typ, data = conn.uid("STORE", chunk, "+FLAGS" if action == "mark_read" else "-FLAGS", r"(\Seen)")
                elif can_move:
                    typ, data = conn.uid("MOVE", chunk, quote(target))
                else:
                    typ, data = conn.uid("COPY", chunk, quote(target))
                    if typ == "OK":
                        conn.uid("STORE", chunk, "+FLAGS", r"(\Deleted)")
                if typ != "OK":
                    done = f" ({i} of {len(uids)} were done before this)" if i else ""
                    raise ToolError(f"{action} failed: {data}{done}")
            if target and not can_move:
                conn.expunge()
        where = f" to {target}" if target else ""
        label = {"mark_read": "Marked as read", "mark_unread": "Marked as unread", "archive": "Archived",
                 "trash": "Moved"}[action]
        return f"{label}{where}: {len(uids)} message{'s' * (len(uids) != 1)} in {folder}."

    def _fetch_message(self, conn, uid: str):
        typ, data = conn.uid("FETCH", uid, "(UID FLAGS BODY.PEEK[])")
        rows = parse_fetch(data)
        if not rows:
            raise ToolError(f"no message with uid {uid} in this folder")
        return message_from_bytes(rows[0][2], policy=policy.default)

    def read(self, folder: str, uid: str, max_chars: int = 6000) -> str:
        with self.imap() as conn:
            self._select(conn, folder)
            msg = self._fetch_message(conn, uid)
        lines = [f"{h}: {msg[h]}" for h in ("From", "To", "Cc", "Date", "Subject") if msg[h]]
        attachments = [
            f"{part.get_filename()} ({len(part.get_payload(decode=True) or b'') // 1024} KB)"
            for part in msg.iter_attachments() if part.get_filename()
        ]
        if attachments:
            lines.append("Attachments: " + ", ".join(attachments))
        body = clip(body_text(msg) or "(no text body)", max_chars)
        return "\n".join(lines) + "\n\n" + body

    def original(self, folder: str, uid: str):
        with self.imap() as conn:
            self._select(conn, folder)
            return self._fetch_message(conn, uid)

    def save_draft(self, msg: EmailMessage) -> str:
        with self.imap() as conn:
            drafts = self.folder(conn, "drafts")
            typ, data = conn.append(quote(drafts), r"(\Draft \Seen)", imaplib.Time2Internaldate(time.time()), msg.as_bytes())
            if typ != "OK":
                raise ToolError(f"saving the draft failed: {data}")
        return f"Draft saved to {drafts}: “{msg['Subject']}” to {msg['To']}."

    def send(self, msg: EmailMessage) -> str:
        acct = self.account
        try:
            if acct.smtp_port == 465:
                smtp = smtplib.SMTP_SSL(acct.smtp_host, acct.smtp_port, timeout=30, context=ssl.create_default_context())
            else:
                smtp = smtplib.SMTP(acct.smtp_host, acct.smtp_port, timeout=30)
                smtp.starttls(context=ssl.create_default_context())
            with smtp:
                smtp.login(acct.login, acct.password)
                smtp.send_message(msg)
        except (smtplib.SMTPException, OSError) as e:
            raise ToolError(f"sending failed: {e}") from e
        note = ""
        if "gmail" not in acct.smtp_host.lower():  # Gmail files sent mail itself
            try:
                with self.imap() as conn:
                    conn.append(quote(self.folder(conn, "sent")), r"(\Seen)", imaplib.Time2Internaldate(time.time()), msg.as_bytes())
            except ToolError as e:
                note = f" (not copied to Sent: {e})"
        return f"Sent “{msg['Subject']}” to {msg['To']}.{note}"

    def set_read(self, folder: str, uid: str, read: bool) -> str:
        with self.imap() as conn:
            self._select(conn, folder, readonly=False)
            conn.uid("STORE", uid, "+FLAGS" if read else "-FLAGS", r"(\Seen)")
        return f"Marked uid {uid} as {'read' if read else 'unread'}."

    def move(self, folder: str, uid: str, role: str) -> str:
        with self.imap() as conn:
            target = self.folder(conn, role)
            self._select(conn, folder, readonly=False)
            typ, _ = conn.uid("MOVE", uid, quote(target)) if "MOVE" in conn.capabilities else ("NO", None)
            if typ != "OK":
                typ, data = conn.uid("COPY", uid, quote(target))
                if typ != "OK":
                    raise ToolError(f"moving uid {uid} to {target} failed: {data}")
                conn.uid("STORE", uid, "+FLAGS", r"(\Deleted)")
                conn.expunge()
        return f"Moved uid {uid} from {folder} to {target}."


def email_tools(accounts: list[EmailAccount]) -> list[Tool]:
    boxes = {a.name: Mailbox(a) for a in accounts}
    default = accounts[0].name
    names = list(boxes)

    def box(args: dict) -> Mailbox:
        name = args.get("account") or default
        if name not in boxes:
            raise ToolError(f"unknown account {name!r}; accounts: {', '.join(names)}")
        return boxes[name]

    def limit(args: dict) -> int:
        return max(1, min(int(args.get("limit") or 20), 100))

    account = {"type": "string", "enum": names, "description": f"Account name (default {default})"}
    folder = {"type": "string", "description": "IMAP folder (default INBOX)"}
    uid = {"type": "string", "description": "Message UID from list_emails or search_emails"}

    def run(fn):
        async def call(args: dict) -> str:
            return await asyncio.to_thread(fn, args)
        return call

    def compose(args: dict) -> EmailMessage:
        mb = box(args)
        original = mb.original(args.get("folder") or "INBOX", str(args["reply_to_uid"])) if args.get("reply_to_uid") else None
        if not args.get("to") and original is not None:
            args["to"] = original.get("Reply-To") or original.get("From", "")
        if not args.get("to"):
            raise ToolError("to is required unless replying")
        return build_message(mb.account, args["to"], args.get("subject", ""), args["body"], args.get("cc", ""), original)

    def describe_send(args: dict) -> str:
        mb = boxes.get(args.get("account") or default)
        lines = [f"From: {mb.account.address if mb else args.get('account')}"]
        lines.append(f"To: {args.get('to') or '(sender of the original message)'}")
        if args.get("cc"):
            lines.append(f"Cc: {args['cc']}")
        if args.get("reply_to_uid"):
            lines.append(f"In reply to: uid {args['reply_to_uid']} in {args.get('folder') or 'INBOX'}")
        lines.append(f"Subject: {args.get('subject') or '(Re: original subject)'}")
        return "\n".join(lines) + "\n\n" + args.get("body", "")

    def bulk_confirm(args: dict):
        """Archive/trash: an async preview (count + sample) for approval. Read-state changes need none."""
        if args.get("action") not in ("archive", "trash"):
            return None
        return asyncio.to_thread(box(args).bulk_preview, args.get("folder") or "INBOX", args["action"], args)

    compose_params = params(
        ["body"],
        to={"type": "string", "description": "Recipient address(es), comma separated. Optional when replying."},
        subject={"type": "string", "description": "Subject (defaults to Re: … when replying)"},
        body={"type": "string", "description": "Plain-text body"},
        cc={"type": "string"},
        reply_to_uid={"type": "string", "description": "UID of the message being replied to (threads the reply)"},
        folder={"type": "string", "description": "Folder of the message being replied to (default INBOX)"},
        account=account,
    )

    return [
        Tool("list_email_accounts", "List the configured email accounts.", params(),
             run(lambda a: "\n".join(f"{n}: {b.account.address}" for n, b in boxes.items()))),
        Tool("list_email_folders", "List the IMAP folders of an account.", params(account=account),
             run(lambda a: box(a).list_folders())),
        Tool("list_emails", "List the newest emails in a folder, newest first, with UIDs.",
             params(folder=folder, limit={"type": "integer", "description": "Max messages (default 20)"},
                    unread_only={"type": "boolean"}, account=account),
             run(lambda a: box(a).list_emails(a.get("folder") or "INBOX", limit(a), bool(a.get("unread_only"))))),
        Tool("search_emails", "Search a folder by text (subject and body), sender, date and/or unread state. Returns UIDs.",
             params(query={"type": "string", "description": "Text to find"},
                    sender={"type": "string", "description": "Sender name or address"},
                    since={"type": "string", "description": "Only messages on or after this date, YYYY-MM-DD"},
                    unread_only={"type": "boolean"},
                    folder=folder, limit={"type": "integer"}, account=account),
             run(lambda a: box(a).search(a.get("folder") or "INBOX", limit(a), a.get("query", ""), a.get("sender", ""),
                                         a.get("since", ""), bool(a.get("unread_only"))))),
        Tool("read_email", "Read one email (headers, text body, attachment names) by UID without marking it read. "
             "Long bodies are cut to max_chars; ask for more only if the cut-off part matters.",
             params(["uid"], uid=uid, folder=folder, account=account,
                    max_chars={"type": "integer", "description": "Body length limit (default 6000, max 20000)"}),
             run(lambda a: box(a).read(a.get("folder") or "INBOX", str(a["uid"]),
                                       max(500, min(int(a.get("max_chars") or 6000), 20000))))),
        Tool("draft_email", "Save an email (or a threaded reply) to the Drafts folder for the user to review. Does not send. "
             "Prefer this over send_email unless the user explicitly asks to send.",
             compose_params, run(lambda a: box(a).save_draft(compose(a)))),
        Tool("send_email", "Send an email (or a threaded reply) now. Only when the user explicitly asks to send; "
             "the user is shown the message and must approve it.",
             compose_params, run(lambda a: box(a).send(compose(a))), confirm=describe_send),
        Tool("bulk_email", "Act on many emails in one call: mark_read, mark_unread, archive or trash. Select them "
             "with uids, or a filter: query, sender, since/before (YYYY-MM-DD), unread_only, or gmail_search "
             "(Gmail search syntax, e.g. 'category:promotions newer_than:30d'; Gmail accounts only). all=true "
             "selects the whole folder. Always use this instead of repeating single-message tools. Archive and "
             "trash show the user a preview and need approval.",
             params(["action"], action={"type": "string", "enum": ["mark_read", "mark_unread", "archive", "trash"]},
                    uids={"type": "array", "items": {"type": "string"}},
                    query={"type": "string"}, sender={"type": "string"},
                    since={"type": "string", "description": "On or after, YYYY-MM-DD"},
                    before={"type": "string", "description": "Before, YYYY-MM-DD"},
                    unread_only={"type": "boolean"}, gmail_search={"type": "string"},
                    all={"type": "boolean", "description": "Every message in the folder"},
                    folder=folder, account=account),
             run(lambda a: box(a).bulk(a.get("folder") or "INBOX", a["action"], a)),
             confirm=bulk_confirm),
        Tool("mark_email_read", "Mark ONE email read or unread (use bulk_email for several).",
             params(["uid", "read"], uid=uid, read={"type": "boolean"}, folder=folder, account=account),
             run(lambda a: box(a).set_read(a.get("folder") or "INBOX", str(a["uid"]), bool(a["read"])))),
        Tool("archive_email", "Move ONE email to the archive folder (use bulk_email for several).",
             params(["uid"], uid=uid, folder=folder, account=account),
             run(lambda a: box(a).move(a.get("folder") or "INBOX", str(a["uid"]), "archive"))),
        Tool("delete_email", "Move ONE email to Trash (use bulk_email for several). The user must approve.",
             params(["uid"], uid=uid, folder=folder, account=account),
             run(lambda a: box(a).move(a.get("folder") or "INBOX", str(a["uid"]), "trash")),
             confirm=lambda a: f"Move uid {a.get('uid')} in {a.get('folder') or 'INBOX'} "
                               f"({a.get('account') or default}) to Trash?"),
    ]

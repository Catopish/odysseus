"""File and git tools, confined to one workspace folder.

Reading is free; staging, committing, switching branches and stashing ask the
user first; nothing pushes or pulls. Secret-looking files (.env, keys, .ssh,
...) are never read, listed or searched.
"""
from __future__ import annotations

import asyncio
import fnmatch
import os
import re
import shutil
import subprocess
from pathlib import Path

from . import Tool, ToolError, clip, params

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", "dist", "build"}
SECRET_DIRS = {".ssh", ".gnupg", ".aws", ".kube", ".docker"}
SECRET_NAMES = [".env", ".env.*", "*.env", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ed25519*", "id_ecdsa*",
                ".netrc", ".pgpass", "credentials", "credentials.*", "*.keystore", ".npmrc", ".pypirc"]
MAX_FILE_BYTES = 2_000_000


def is_secret(path: Path) -> bool:
    return any(part in SECRET_DIRS for part in path.parts) or any(fnmatch.fnmatch(path.name, p) for p in SECRET_NAMES)


def usable_workspace(root: Path) -> bool:
    """A workspace must be a real project folder, not the home folder or the filesystem root."""
    root = root.resolve()
    return root.is_dir() and root not in (Path.home().resolve(), Path("/"))


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.git_root = self._git_root()

    def _git_root(self) -> Path | None:
        try:
            out = subprocess.run(["git", "-C", str(self.root), "rev-parse", "--show-toplevel"],
                                 capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return Path(out.stdout.strip()).resolve() if out.returncode == 0 and out.stdout.strip() else None

    def resolve(self, path: str = ".", must_exist: bool = True) -> Path:
        target = (self.root / os.path.expanduser(path or ".")).resolve()
        if target != self.root and self.root not in target.parents:
            raise ToolError(f"{path!r} is outside the workspace {self.root}")
        if target != self.root and is_secret(target.relative_to(self.root)):
            raise ToolError(f"{path!r} looks like a secret file; it is never read")
        if must_exist and not target.exists():
            raise ToolError(f"{path!r} does not exist (paths are relative to {self.root})")
        return target

    def rel(self, path: Path) -> str:
        return str(path.relative_to(self.root)) or "."

    # ── git ──────────────────────────────────────────────────────────

    def git(self, *args: str, timeout: float = 30) -> str:
        if self.git_root is None:
            raise ToolError("the workspace is not a git repository")
        env = {**os.environ, "GIT_PAGER": "cat", "PAGER": "cat", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
        try:
            out = subprocess.run(["git", "-C", str(self.git_root), "-c", "color.ui=false", *args],
                                 capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired as e:
            raise ToolError(f"git {args[0]} timed out") from e
        if out.returncode != 0:
            raise ToolError(f"git {args[0]} failed: {(out.stderr or out.stdout).strip()[:1500]}")
        return out.stdout


def walk_files(top: Path):
    """Files under `top`, skipping build/vendor folders and secret folders."""
    if top.is_file():
        yield top
        return
    for dirpath, dirnames, filenames in os.walk(top):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and d not in SECRET_DIRS]
        for name in filenames:
            yield Path(dirpath, name)


def _safe_ref(value: str, what: str = "ref") -> str:
    value = (value or "").strip()
    if not value or value.startswith("-") or not re.fullmatch(r"[\w./@{}^~:+-]+", value):
        raise ToolError(f"invalid {what} {value!r}")
    return value


def workspace_tools(ws: Workspace) -> list[Tool]:
    def thread(fn):
        async def call(args: dict) -> str:
            return await asyncio.to_thread(fn, args)
        return call

    # ── files ────────────────────────────────────────────────────────

    def list_files(a: dict) -> str:
        target = ws.resolve(a.get("path") or ".")
        if target.is_file():
            return f"{ws.rel(target)}  ({target.stat().st_size} bytes)"
        entries = []
        for p in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if is_secret(p.relative_to(ws.root)):
                continue
            if p.is_dir():
                entries.append(f"{p.name}/" + ("  (skipped in searches)" if p.name in SKIP_DIRS else ""))
            else:
                entries.append(f"{p.name}  ({p.stat().st_size} bytes)")
        return clip(f"{ws.rel(target)}:\n" + ("\n".join(entries[:500]) or "(empty)"))

    def read_file(a: dict) -> str:
        target = ws.resolve(a["path"])
        if target.is_dir():
            raise ToolError(f"{a['path']!r} is a folder; use list_files")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("file is too large to read (over 2 MB)")
        data = target.read_bytes()
        if b"\0" in data[:8000]:
            raise ToolError("binary file; not readable as text")
        lines = data.decode("utf-8", "replace").splitlines()
        start = max(1, int(a.get("start_line") or 1))
        count = max(1, min(int(a.get("max_lines") or 400), 2000))
        chunk = lines[start - 1:start - 1 + count]
        body = "\n".join(f"{i:>5}  {line}" for i, line in enumerate(chunk, start))
        more = f"\n[lines {start}-{start + len(chunk) - 1} of {len(lines)}; use start_line to read more]" \
            if start - 1 + count < len(lines) else ""
        return clip(f"{ws.rel(target)}\n{body}{more}")

    def find_files(a: dict) -> str:
        pattern = a["pattern"]
        found = []
        for path in walk_files(ws.root):
            rel = path.relative_to(ws.root)
            if not is_secret(rel) and (fnmatch.fnmatch(path.name, pattern) or fnmatch.fnmatch(str(rel), pattern)):
                found.append(str(rel))
                if len(found) >= 300:
                    return "\n".join(found) + "\n[stopped at 300 matches]"
        return "\n".join(sorted(found)) or "No files match."

    def search_files(a: dict) -> str:
        target = ws.resolve(a.get("path") or ".")
        limit = max(1, min(int(a.get("max_results") or 100), 500))
        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "--line-number", "--no-heading", "--color", "never", "--max-columns", "300",
                   "--max-count", "20", "-e", a["pattern"]]
            for name in SECRET_NAMES:
                cmd += ["--glob", f"!{name}"]
            for d in SKIP_DIRS | SECRET_DIRS:
                cmd += ["--glob", f"!{d}/"]
            if a.get("glob"):
                cmd += ["--glob", a["glob"]]
            out = subprocess.run(cmd + ["--", str(target)], capture_output=True, text=True, timeout=30)
            if out.returncode == 2:
                raise ToolError(f"search failed: {out.stderr.strip()[:500]}")
            lines = [line.replace(str(ws.root) + os.sep, "", 1) for line in out.stdout.splitlines()]
        else:
            try:
                regex = re.compile(a["pattern"])
            except re.error as e:
                raise ToolError(f"bad pattern: {e}") from e
            lines = []
            for path in walk_files(target):
                rel = path.relative_to(ws.root)
                if is_secret(rel) or (a.get("glob") and not fnmatch.fnmatch(path.name, a["glob"])):
                    continue
                try:
                    if path.stat().st_size > MAX_FILE_BYTES:
                        continue
                    for n, line in enumerate(path.read_text(errors="ignore").splitlines(), 1):
                        if regex.search(line):
                            lines.append(f"{rel}:{n}:{line[:300]}")
                except OSError:
                    continue
                if len(lines) >= limit:
                    break
        if not lines:
            return "No matches."
        extra = f"\n[{len(lines) - limit} more matches not shown; narrow the pattern or path]" if len(lines) > limit else ""
        return clip("\n".join(lines[:limit]) + extra)

    # ── git: read ────────────────────────────────────────────────────

    def git_status(a: dict) -> str:
        out = ws.git("status", "--short", "--branch")
        try:
            ahead = ws.git("log", "--oneline", "@{u}..HEAD")
            out += "\nUnpushed commits:\n" + (ahead or "(none)\n")
        except ToolError:
            out += "\n(No upstream branch is set, so unpushed commits can't be listed with @{u}; " \
                   "compare against a base branch with git_log range, e.g. 'dev..HEAD'.)\n"
        stashes = ws.git("stash", "list")
        if stashes:
            out += "\nStashes:\n" + stashes
        return clip(out)

    def git_log(a: dict) -> str:
        args = ["log", f"-n{max(1, min(int(a.get('count') or 20), 200))}", "--date=short",
                "--format=%h %ad %an%d%n    %s"]
        if a.get("stat"):
            args.append("--stat")
        if a.get("author"):
            args.append(f"--author={a['author']}")
        if a.get("since"):
            args.append(f"--since={_safe_ref(a['since'], 'date')}")
        if a.get("range"):
            args.append(_safe_ref(a["range"], "range"))
        if a.get("path"):
            args += ["--", ws.rel(ws.resolve(a["path"], must_exist=False))]
        return clip(ws.git(*args) or "No commits.")

    def git_diff(a: dict) -> str:
        args = ["diff", "--no-ext-diff"]
        if a.get("staged"):
            args.append("--cached")
        if a.get("stat"):
            args.append("--stat")
        if a.get("ref"):
            args.append(_safe_ref(a["ref"]))
        if a.get("path"):
            args += ["--", ws.rel(ws.resolve(a["path"], must_exist=False))]
        return clip(ws.git(*args) or "No differences.")

    def git_show(a: dict) -> str:
        args = ["show", "--no-ext-diff", "--format=%H%nAuthor: %an <%ae>%nDate:   %ad%n%n%B"]
        if a.get("stat"):
            args.append("--stat")
        return clip(ws.git(*args, _safe_ref(a.get("ref") or "HEAD")))

    def git_branch(a: dict) -> str:
        return ws.git("branch", "-vv", "--all" if a.get("all") else "--list")

    def git_blame(a: dict) -> str:
        path = ws.rel(ws.resolve(a["path"]))
        args = ["blame", "--date=short"]
        if a.get("start_line"):
            end = a.get("end_line") or int(a["start_line"]) + 40
            args.append(f"-L{int(a['start_line'])},{int(end)}")
        return clip(ws.git(*args, "--", path))

    # ── git: write (each asks the user) ──────────────────────────────

    def paths_of(a: dict) -> list[str]:
        paths = a.get("paths") or []
        if not paths:
            raise ToolError("paths is required (use [\".\"] for everything)")
        return [ws.rel(ws.resolve(p, must_exist=False)) for p in paths]

    def git_add(a: dict) -> str:
        ws.git("add", "--", *paths_of(a))
        return "Staged. Now staged:\n" + (ws.git("diff", "--cached", "--stat") or "(nothing)")

    def git_commit(a: dict) -> str:
        if not ws.git("diff", "--cached", "--name-only").strip():
            raise ToolError("nothing is staged; use git_add first")
        ws.git("commit", "-m", a["message"])
        return ws.git("log", "-1", "--stat", "--format=Committed %h: %s")

    def git_switch(a: dict) -> str:
        branch = _safe_ref(a["branch"], "branch")
        ws.git("switch", *(["-c"] if a.get("create") else []), branch)
        return ws.git("status", "--short", "--branch")

    def git_stash(a: dict) -> str:
        if a["action"] == "push":
            ws.git("stash", "push", "--include-untracked", *(["-m", a["message"]] if a.get("message") else []))
        else:
            ws.git("stash", "pop")
        return ws.git("status", "--short", "--branch") + "\nStashes:\n" + (ws.git("stash", "list") or "(none)\n")

    def describe_add(a: dict) -> str:
        return f"Stage in {ws.git_root}:\n" + "\n".join(f"  {p}" for p in (a.get("paths") or []))

    def describe_commit(a: dict) -> str:
        try:
            staged = ws.git("diff", "--cached", "--stat") or "(nothing staged)"
        except ToolError as e:
            staged = str(e)
        return f"Commit in {ws.git_root} with message:\n\n{a.get('message', '')}\n\nStaged changes:\n{staged}"

    def describe_switch(a: dict) -> str:
        return f"{'Create and switch to' if a.get('create') else 'Switch to'} branch {a.get('branch')!r} in {ws.git_root}?"

    def describe_stash(a: dict) -> str:
        return (f"Stash all uncommitted changes (including untracked files) in {ws.git_root}?"
                if a.get("action") == "push" else f"Apply and drop the latest stash in {ws.git_root}?")

    path = {"type": "string", "description": "Path relative to the workspace"}
    tools = [
        Tool("list_files", "List a folder in the workspace (folders first, with file sizes).",
             params(path=path), thread(list_files)),
        Tool("read_file", "Read a text file from the workspace, with line numbers.",
             params(["path"], path=path, start_line={"type": "integer", "description": "First line (default 1)"},
                    max_lines={"type": "integer", "description": "Lines to read (default 400)"}), thread(read_file)),
        Tool("find_files", "Find files by name or glob, e.g. '*.py' or 'src/**/test_*.py'.",
             params(["pattern"], pattern={"type": "string"}), thread(find_files)),
        Tool("search_files", "Search file contents with a regular expression (like grep/ripgrep). Returns path:line:text.",
             params(["pattern"], pattern={"type": "string", "description": "Regular expression"}, path=path,
                    glob={"type": "string", "description": "Only files matching this glob, e.g. '*.py'"},
                    max_results={"type": "integer", "description": "Default 100"}), thread(search_files)),
    ]
    if ws.git_root is None:
        return tools
    return tools + [
        Tool("git_status", "Current branch, changed files, unpushed commits and stashes.", params(), thread(git_status)),
        Tool("git_log", "Commit history. range examples: 'dev..HEAD' (commits not in dev), '@{u}..HEAD' (unpushed), "
             "'v1.0..v1.1'.",
             params(count={"type": "integer", "description": "Default 20"}, range={"type": "string"},
                    path=path, author={"type": "string"}, since={"type": "string", "description": "e.g. 2026-11-01"},
                    stat={"type": "boolean", "description": "Include changed files per commit"}), thread(git_log)),
        Tool("git_diff", "Show changes: unstaged by default, staged=true for what will be committed, or against a ref.",
             params(staged={"type": "boolean"}, ref={"type": "string", "description": "e.g. HEAD~3, dev, a1b2c3d"},
                    path=path, stat={"type": "boolean", "description": "Summary only"}), thread(git_diff)),
        Tool("git_show", "Show one commit: message, author and diff.",
             params(ref={"type": "string", "description": "Commit (default HEAD)"},
                    stat={"type": "boolean", "description": "Files changed only, no full diff"}), thread(git_show)),
        Tool("git_branch", "List branches with their upstreams and ahead/behind counts.",
             params(all={"type": "boolean", "description": "Include remote branches"}), thread(git_branch)),
        Tool("git_blame", "Who last changed each line of a file.",
             params(["path"], path=path, start_line={"type": "integer"}, end_line={"type": "integer"}), thread(git_blame)),
        Tool("git_add", "Stage files for commit. The user must approve.",
             params(["paths"], paths={"type": "array", "items": {"type": "string"}}), thread(git_add), confirm=describe_add),
        Tool("git_commit", "Commit the staged changes. Write a clear message (summary line, blank line, details). "
             "The user sees the message and staged files and must approve.",
             params(["message"], message={"type": "string"}), thread(git_commit), confirm=describe_commit),
        Tool("git_switch", "Switch to a branch, or create one with create=true. The user must approve.",
             params(["branch"], branch={"type": "string"}, create={"type": "boolean"}), thread(git_switch),
             confirm=describe_switch),
        Tool("git_stash", "Stash uncommitted changes (push) or restore the latest stash (pop). The user must approve.",
             params(["action"], action={"type": "string", "enum": ["push", "pop"]}, message={"type": "string"}),
             thread(git_stash), confirm=describe_stash),
    ]

"""Start and stop model servers that [[models]] entries describe with `command`."""
from __future__ import annotations

import asyncio
import atexit
import os
import shlex
import signal
import subprocess
import time
from pathlib import Path
from typing import Callable

import httpx

from .config import Endpoint
from .providers import ProviderError


class LocalServers:
    """Owns the server processes the TUI started. Only one runs at a time so
    two large models never compete for memory; servers someone else started
    are used as-is and never stopped."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = log_dir
        self.procs: dict[str, subprocess.Popen] = {}
        atexit.register(self.stop_all)

    def log_path(self, name: str) -> Path:
        return self.log_dir / f"{''.join(c if c.isalnum() or c in '-_.' else '_' for c in name)}.log"

    def running(self, name: str) -> bool:
        proc = self.procs.get(name)
        return proc is not None and proc.poll() is None

    async def ready(self, http: httpx.AsyncClient, ep: Endpoint) -> bool:
        try:
            r = await http.get(f"{ep.url}/models", timeout=2)
        except httpx.HTTPError:
            return False
        return r.status_code == 200  # llama.cpp answers 503 while the model loads

    async def ensure(self, ep: Endpoint, http: httpx.AsyncClient, status: Callable[[str], None]) -> None:
        if await self.ready(http, ep):
            return
        if not self.running(ep.name):
            for other in [n for n in self.procs if n != ep.name]:
                status(f"stopping {other} to free memory…")
                await asyncio.to_thread(self.stop, other)
            self.procs[ep.name] = self._start(ep)
        proc = self.procs[ep.name]
        started = time.monotonic()
        while time.monotonic() - started < ep.launch.ready_timeout:
            status(f"starting {ep.name}… {time.monotonic() - started:.0f}s")
            if proc.poll() is not None:
                del self.procs[ep.name]
                raise ProviderError(f"{ep.name} server exited with code {proc.returncode}:\n{self.log_tail(ep.name)}")
            if await self.ready(http, ep):
                return
            await asyncio.sleep(1)
        raise ProviderError(
            f"{ep.name} did not become ready within {ep.launch.ready_timeout:.0f}s "
            f"(still loading? raise ready_timeout). Log: {self.log_path(ep.name)}"
        )

    def _start(self, ep: Endpoint) -> subprocess.Popen:
        command = ep.launch.command.replace("{port}", str(ep.launch.port))
        try:
            args = [os.path.expanduser(a) for a in shlex.split(command)]
        except ValueError as e:  # e.g. an unbalanced quote in the config's command
            raise ProviderError(f"{ep.name}: cannot parse command ({e}); check the quotes in its config entry") from e
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path(ep.name), "ab")
        log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {command}\n".encode())
        log.flush()
        try:
            return subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        except OSError as e:
            raise ProviderError(f"cannot start {ep.name}: {e}") from e
        finally:
            log.close()

    def log_tail(self, name: str, lines: int = 12) -> str:
        try:
            return "\n".join(self.log_path(name).read_text(errors="replace").splitlines()[-lines:])
        except OSError:
            return "(no log)"

    def stop(self, name: str) -> None:
        proc = self.procs.pop(name, None)
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass

    def stop_all(self) -> None:
        for name in list(self.procs):
            self.stop(name)

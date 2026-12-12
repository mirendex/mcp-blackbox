"""stdio proxy: the agent starts `blackbox run <server>` instead of the server itself.

The proxy starts the real server as a child process and sits on its stdin and
stdout. Messages are newline-delimited JSON-RPC, as the MCP stdio transport
defines. Calls that wait for a human approval run in their own task, so other
traffic (pings, listings, other calls) keeps flowing meanwhile.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
from typing import Any

from mcp_blackbox import jsonrpc
from mcp_blackbox.interceptor import Interceptor

STREAM_LIMIT = 32 * 1024 * 1024


class StdioProxy:
    def __init__(
        self,
        interceptor: Interceptor,
        command: str,
        args: list[str],
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        self.ic = interceptor
        self.command = command
        self.args = args
        self.env = env or {}
        self.cwd = cwd
        self._to_server_lock = asyncio.Lock()
        self._to_client_lock = asyncio.Lock()
        self._tasks: set[asyncio.Task[Any]] = set()
        self.proc: asyncio.subprocess.Process | None = None

    async def run(self, client_in: asyncio.StreamReader | None = None, client_out: Any = None) -> int:
        reader = client_in or await _stdin_reader()
        writer = client_out or sys.stdout.buffer
        self._client_out = writer
        self.proc = await asyncio.create_subprocess_exec(
            self.command,
            *self.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=None,
            env={**os.environ, **self.env},
            cwd=self.cwd,
            limit=STREAM_LIMIT,
        )
        self.ic.store.add_event(
            self.ic.session_id,
            "proxy",
            "server_started",
            payload={"command": self.command, "args": self.args, "pid": self.proc.pid},
        )
        pump_up = asyncio.create_task(self._client_to_server(reader))
        pump_down = asyncio.create_task(self._server_to_client())
        done, _ = await asyncio.wait({pump_up, pump_down}, return_when=asyncio.FIRST_COMPLETED)
        if pump_up in done:
            # client went away: let in-flight work finish, then close the server's stdin
            if self._tasks:
                await asyncio.wait(self._tasks, timeout=5)
            # answers to requests already sent are still worth recording
            deadline = asyncio.get_running_loop().time() + 5
            while self.ic.pending and not pump_down.done() and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.02)
            if self.proc.stdin and not self.proc.stdin.is_closing():
                self.proc.stdin.close()
            try:
                await asyncio.wait_for(pump_down, timeout=5)
            except TimeoutError:
                pump_down.cancel()
        else:
            pump_up.cancel()
        code = await self._stop_server()
        self.ic.store.add_event(self.ic.session_id, "proxy", "server_exited", payload={"returncode": code})
        self.ic.store.end_session(self.ic.session_id)
        return code

    async def _stop_server(self) -> int:
        assert self.proc is not None
        try:
            return await asyncio.wait_for(self.proc.wait(), timeout=5)
        except TimeoutError:
            self.proc.terminate()
            try:
                return await asyncio.wait_for(self.proc.wait(), timeout=3)
            except TimeoutError:
                self.proc.kill()
                return await self.proc.wait()

    async def _send_server(self, msg: Any) -> None:
        assert self.proc is not None and self.proc.stdin is not None
        async with self._to_server_lock:
            self.proc.stdin.write((jsonrpc.dump(msg) + "\n").encode("utf-8"))
            await self.proc.stdin.drain()

    async def _send_client(self, msg: Any) -> None:
        data = (jsonrpc.dump(msg) + "\n").encode("utf-8")
        async with self._to_client_lock:
            out = self._client_out
            if isinstance(out, asyncio.StreamWriter):
                out.write(data)
                await out.drain()
            else:
                out.write(data)
                out.flush()

    async def _handle_client_message(self, msg: Any) -> None:
        result = await self.ic.from_client(msg)
        for m in result.forward:
            await self._send_server(m)
        for m in result.reply:
            await self._send_client(m)

    async def _client_to_server(self, reader: asyncio.StreamReader) -> None:
        while True:
            line = await reader.readline()
            if not line:
                return
            try:
                frame = jsonrpc.parse_line(line)
            except ValueError as exc:
                self.ic.store.add_event(
                    self.ic.session_id, "client->server", "invalid", payload={"error": str(exc)}
                )
                continue
            if frame is None:
                continue
            messages = frame if isinstance(frame, list) else [frame]
            for msg in messages:
                if isinstance(msg, dict) and msg.get("method") == "tools/call" and "id" in msg:
                    task = asyncio.create_task(self._handle_client_message(msg))
                    self._tasks.add(task)
                    task.add_done_callback(self._tasks.discard)
                else:
                    await self._handle_client_message(msg)

    async def _server_to_client(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                return
            try:
                frame = jsonrpc.parse_line(line)
            except ValueError:
                # not JSON: servers sometimes print logs to stdout. Never forward it,
                # it would corrupt the client's stream.
                self.ic.store.add_event(
                    self.ic.session_id,
                    "server->client",
                    "invalid",
                    payload={"line": line.decode("utf-8", "replace")[:2000]},
                )
                continue
            if frame is None:
                continue
            if isinstance(frame, list):
                out = [m for m in (self.ic.from_server(x) for x in frame) if m is not None]
                if out:
                    await self._send_client(out)
            else:
                out_msg = self.ic.from_server(frame)
                if out_msg is not None:
                    await self._send_client(out_msg)


async def _stdin_reader() -> asyncio.StreamReader:
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit=STREAM_LIMIT)
    protocol = asyncio.StreamReaderProtocol(reader)
    with contextlib.suppress(ValueError):
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)
    return reader

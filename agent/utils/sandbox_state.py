"""Shared sandbox state used by server and middleware."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import threading
from collections.abc import Awaitable, Callable

from deepagents.backends.protocol import (
    EditResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileUploadResponse,
    GlobResult,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
)
from langgraph.config import get_config
from langgraph_sdk import get_client

from .github_token import get_cached_github_token_for_thread
from .sandbox import create_sandbox

logger = logging.getLogger(__name__)

_POSIX_DUMMY_GH_TOKEN_RE = re.compile(
    r"(?P<ws>\s*)GH_TOKEN=(?:dummy|\"dummy\"|'dummy')\s+"
)
_CMD_DUMMY_GH_TOKEN_RE = re.compile(
    r"(?P<ws>\s*)set\s+"
    r"(?:\"GH_TOKEN=dummy\"|GH_TOKEN=(?:dummy|\"dummy\"|'dummy'))\s*&&\s*",
    re.IGNORECASE,
)
_POWERSHELL_DUMMY_GH_TOKEN_RE = re.compile(
    r"(?P<ws>\s*)\$env:GH_TOKEN\s*=\s*(?:dummy|\"dummy\"|'dummy')\s*;\s*",
    re.IGNORECASE,
)
_REDACTED_GITHUB_TOKEN = "[REDACTED_GITHUB_TOKEN]"


class SandboxBackendProxy(SandboxBackendProtocol):
    """Stable per-thread backend handle whose target can be replaced."""

    def __init__(
        self,
        backend: SandboxBackendProtocol | None = None,
        *,
        thread_id: str | None = None,
        reconnect: Callable[[], Awaitable[SandboxBackendProtocol]] | None = None,
    ) -> None:
        self._backend = backend
        self._thread_id = thread_id
        self._reconnect = reconnect
        self._lock: asyncio.Lock | None = None
        self._env_lock = threading.RLock()

    @property
    def current(self) -> SandboxBackendProtocol:
        return self._get_backend()

    @property
    def id(self) -> str:
        return self._get_backend().id

    def replace_backend(self, backend: SandboxBackendProtocol) -> None:
        self._backend = backend

    @property
    def has_backend(self) -> bool:
        return self._backend is not None

    def set_reconnect(
        self,
        reconnect: Callable[[], Awaitable[SandboxBackendProtocol]] | None,
    ) -> None:
        self._reconnect = reconnect

    def _get_backend(self) -> SandboxBackendProtocol:
        if self._backend is None:
            suffix = f" for thread {self._thread_id}" if self._thread_id else ""
            raise RuntimeError(f"No sandbox backend cached{suffix}")
        return self._backend

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _aget_backend(self) -> SandboxBackendProtocol:
        if self._backend is not None:
            return self._backend
        if not self._thread_id:
            raise RuntimeError("No sandbox backend cached")

        async with self._get_lock():
            if self._backend is not None:
                return self._backend

            if self._reconnect is not None:
                logger.info("Reconnecting sandbox backend for thread %s", self._thread_id)
                sandbox_backend = await self._reconnect()
                self._backend = unwrap_sandbox_backend(sandbox_backend)
                return self._backend

            sandbox_id = await get_sandbox_id_from_metadata(self._thread_id)
            if not sandbox_id:
                raise ValueError(f"Missing sandbox_id in thread metadata for {self._thread_id}")

            logger.info("Reconnecting sandbox backend for thread %s from metadata", self._thread_id)
            self._backend = await create_sandbox(sandbox_id)
            SANDBOX_BACKENDS[self._thread_id] = self
            return self._backend

    def ls(self, path: str) -> LsResult:
        return self._get_backend().ls(path)

    async def als(self, path: str) -> LsResult:
        return await (await self._aget_backend()).als(path)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self._get_backend().read(file_path, offset, limit)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return await (await self._aget_backend()).aread(file_path, offset, limit)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
    ) -> GrepResult:
        return self._get_backend().grep(pattern, path, glob)

    async def agrep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
    ) -> GrepResult:
        return await (await self._aget_backend()).agrep(pattern, path, glob)

    def glob(self, pattern: str, path: str = "/") -> GlobResult:
        return self._get_backend().glob(pattern, path)

    async def aglob(self, pattern: str, path: str = "/") -> GlobResult:
        return await (await self._aget_backend()).aglob(pattern, path)

    def write(self, file_path: str, content: str) -> WriteResult:
        return self._get_backend().write(file_path, content)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return await (await self._aget_backend()).awrite(file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return self._get_backend().edit(file_path, old_string, new_string, replace_all)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return await (await self._aget_backend()).aedit(
            file_path, old_string, new_string, replace_all
        )

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return self._get_backend().upload_files(files)

    async def aupload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return await (await self._aget_backend()).aupload_files(files)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return self._get_backend().download_files(paths)

    async def adownload_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        return await (await self._aget_backend()).adownload_files(paths)

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        backend = self._get_backend()
        command, token, env_backend = self._prepare_local_github_command(command, backend)
        with _temporary_github_token_env(env_backend, token, lock=self._env_lock):
            result = backend.execute(command, timeout=timeout)
        return _redact_token_from_execute_response(result, token)

    async def aexecute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        backend = await self._aget_backend()
        command, token, env_backend = self._prepare_local_github_command(command, backend)
        with _temporary_github_token_env(env_backend, token, lock=self._env_lock):
            result = await backend.aexecute(command, timeout=timeout)
        return _redact_token_from_execute_response(result, token)

    def _prepare_local_github_command(
        self,
        command: str,
        backend: SandboxBackendProtocol,
    ) -> tuple[str, str | None, SandboxBackendProtocol | None]:
        if os.getenv("SANDBOX_TYPE", "langsmith") != "local":
            return command, None, None
        command_without_dummy_token, has_dummy_token = _strip_dummy_github_token_prefix(command)
        if not has_dummy_token:
            return command, None, None

        token = get_cached_github_token_for_thread(self._thread_id)
        if not token:
            return command, None, None

        env_backend = _find_env_backend(backend)
        if env_backend is None:
            return command, None, None
        return command_without_dummy_token, token, env_backend


# Thread ID -> stable SandboxBackendProxy, shared between server.py and middleware.
SANDBOX_BACKENDS: dict[str, SandboxBackendProxy] = {}


def unwrap_sandbox_backend(sandbox_backend: SandboxBackendProtocol) -> SandboxBackendProtocol:
    if isinstance(sandbox_backend, SandboxBackendProxy):
        return sandbox_backend.current
    return sandbox_backend


def set_sandbox_backend(
    thread_id: str,
    sandbox_backend: SandboxBackendProtocol,
) -> SandboxBackendProxy:
    if isinstance(sandbox_backend, SandboxBackendProxy):
        SANDBOX_BACKENDS[thread_id] = sandbox_backend
        return sandbox_backend

    existing = SANDBOX_BACKENDS.get(thread_id)
    if isinstance(existing, SandboxBackendProxy):
        existing.replace_backend(sandbox_backend)
        return existing

    proxy = SandboxBackendProxy(sandbox_backend, thread_id=thread_id)
    SANDBOX_BACKENDS[thread_id] = proxy
    return proxy


def get_or_create_sandbox_backend_proxy(
    thread_id: str,
    *,
    reconnect: Callable[[], Awaitable[SandboxBackendProtocol]] | None = None,
) -> SandboxBackendProxy:
    sandbox_backend = SANDBOX_BACKENDS.get(thread_id)
    if sandbox_backend:
        sandbox_backend.set_reconnect(reconnect)
        return sandbox_backend

    sandbox_backend = SandboxBackendProxy(thread_id=thread_id, reconnect=reconnect)
    SANDBOX_BACKENDS[thread_id] = sandbox_backend
    return sandbox_backend


def clear_sandbox_backend(thread_id: str) -> None:
    SANDBOX_BACKENDS.pop(thread_id, None)


@contextlib.contextmanager
def _temporary_github_token_env(
    backend: SandboxBackendProtocol | None,
    token: str | None,
    *,
    lock: threading.RLock,
):
    if backend is None or not token:
        yield
        return

    env = getattr(backend, "_env", None)
    if not isinstance(env, dict):
        yield
        return

    with lock:
        previous = env.get("GH_TOKEN")
        had_previous = "GH_TOKEN" in env
        env["GH_TOKEN"] = token
        try:
            yield
        finally:
            if had_previous:
                env["GH_TOKEN"] = previous
            else:
                env.pop("GH_TOKEN", None)


def _redact_token_from_execute_response(
    result: ExecuteResponse,
    token: str | None,
) -> ExecuteResponse:
    if not token:
        return result
    return ExecuteResponse(
        output=result.output.replace(token, _REDACTED_GITHUB_TOKEN),
        exit_code=result.exit_code,
        truncated=result.truncated,
    )


def _strip_dummy_github_token_prefix(command: str) -> tuple[str, bool]:
    removals: list[tuple[int, int]] = []
    for segment_start in _shell_segment_starts(command):
        match_range = _dummy_github_token_match_range(command, segment_start)
        if match_range is not None:
            removals.append(match_range)

    if not removals:
        return command, False

    out: list[str] = []
    cursor = 0
    for start, end in removals:
        out.append(command[cursor:start])
        cursor = end
    out.append(command[cursor:])
    return "".join(out), True


def _dummy_github_token_match_range(
    command: str, segment_start: int
) -> tuple[int, int] | None:
    segment = command[segment_start:]
    for pattern in (
        _POSIX_DUMMY_GH_TOKEN_RE,
        _CMD_DUMMY_GH_TOKEN_RE,
        _POWERSHELL_DUMMY_GH_TOKEN_RE,
    ):
        match = pattern.match(segment)
        if match:
            return segment_start + match.end("ws"), segment_start + match.end()
    return None


def _shell_segment_starts(command: str) -> list[int]:
    starts = [0]
    quote: str | None = None
    escaped = False
    i = 0
    while i < len(command):
        char = command[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if char == "\\":
            escaped = True
            i += 1
            continue
        if quote:
            if char == quote:
                quote = None
            i += 1
            continue
        if char in ("'", '"'):
            quote = char
            i += 1
            continue
        if command.startswith("&&", i) or command.startswith("||", i):
            starts.append(i + 2)
            i += 2
            continue
        if char in (";", "|"):
            starts.append(i + 1)
        i += 1
    return starts


def _find_env_backend(sandbox_backend: SandboxBackendProtocol) -> SandboxBackendProtocol | None:
    seen: set[int] = set()
    stack: list[object] = [sandbox_backend]
    while stack:
        candidate = stack.pop()
        candidate_id = id(candidate)
        if candidate_id in seen:
            continue
        seen.add(candidate_id)

        if isinstance(getattr(candidate, "_env", None), dict):
            return candidate  # type: ignore[return-value]

        for attr_name in ("current", "default", "sandbox", "_sandbox"):
            nested = getattr(candidate, attr_name, None)
            if nested is not None:
                stack.append(nested)
    return None


async def get_sandbox_id_from_metadata(thread_id: str) -> str | None:
    """Fetch sandbox_id from thread metadata."""
    try:
        config = get_config()
        metadata = config.get("metadata", {})
        if isinstance(metadata, dict):
            sandbox_id = metadata.get("sandbox_id")
            if isinstance(sandbox_id, str):
                return sandbox_id
    except Exception:
        logger.debug(
            "Failed to read inline thread metadata for sandbox; falling back to live lookup",
            exc_info=True,
        )

    try:
        client = get_client()
        thread = await client.threads.get(thread_id)
    except Exception:
        logger.exception("Failed to fetch live thread metadata for sandbox")
        return None

    metadata = thread.get("metadata", {}) if isinstance(thread, dict) else {}
    sandbox_id = metadata.get("sandbox_id") if isinstance(metadata, dict) else None
    return sandbox_id if isinstance(sandbox_id, str) else None


async def get_sandbox_backend(thread_id: str) -> SandboxBackendProxy:
    """Get sandbox backend from cache, or connect using thread metadata."""
    sandbox_backend = SANDBOX_BACKENDS.get(thread_id)
    if sandbox_backend and sandbox_backend.has_backend:
        return sandbox_backend

    sandbox_id = await get_sandbox_id_from_metadata(thread_id)
    if not sandbox_id:
        raise ValueError(f"Missing sandbox_id in thread metadata for {thread_id}")

    sandbox_backend = await create_sandbox(sandbox_id)
    return set_sandbox_backend(thread_id, sandbox_backend)

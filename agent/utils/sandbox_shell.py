"""Shell helpers for sandbox backends."""

from __future__ import annotations

import os
import posixpath
import shlex
import subprocess
from pathlib import Path
from typing import Any, Literal

from deepagents.backends.protocol import SandboxBackendProtocol

SandboxShell = Literal["posix", "windows"]

_PROVIDER_ATTR_NAMES = ("current", "default", "sandbox", "_sandbox")


def sandbox_shell(sandbox_backend: SandboxBackendProtocol | None = None) -> SandboxShell:
    if is_local_sandbox_backend(sandbox_backend) and os.name == "nt":
        return "windows"
    return "posix"


def is_local_sandbox_backend(sandbox_backend: SandboxBackendProtocol | None = None) -> bool:
    if os.getenv("SANDBOX_TYPE", "langsmith") == "local":
        return True
    return find_virtual_local_backend(sandbox_backend) is not None


def can_rewrite_dummy_github_token(sandbox_backend: SandboxBackendProtocol | None) -> bool:
    return callable(getattr(sandbox_backend, "_prepare_local_github_command", None))


def find_virtual_local_backend(sandbox_backend: SandboxBackendProtocol | None) -> Any | None:
    if sandbox_backend is None:
        return None
    for provider in iter_path_providers(sandbox_backend):
        if getattr(provider, "virtual_mode", False) and getattr(provider, "cwd", None):
            return provider
    return None


def iter_path_providers(sandbox_backend: SandboxBackendProtocol) -> list[Any]:
    providers: list[Any] = [sandbox_backend]
    for attr_name in _PROVIDER_ATTR_NAMES:
        provider = getattr(sandbox_backend, attr_name, None)
        if provider is not None:
            providers.append(provider)
    return providers


def shell_quote(value: str, *, shell: SandboxShell) -> str:
    if shell == "windows":
        return subprocess.list2cmdline([value])
    return shlex.quote(value)


def shell_join(args: list[str], *, shell: SandboxShell) -> str:
    if shell == "windows":
        return subprocess.list2cmdline(args)
    return shlex.join(args)


def to_shell_path(sandbox_backend: SandboxBackendProtocol, path: str) -> str:
    local_backend = find_virtual_local_backend(sandbox_backend)
    if local_backend is None:
        return path
    if not path.startswith("/"):
        return path

    cwd = Path(local_backend.cwd)
    relative = path.lstrip("/")
    if not relative:
        return str(cwd)
    return str(cwd.joinpath(*relative.split("/")))


def join_virtual_path(*parts: str) -> str:
    cleaned = [part.strip("/") for part in parts if part]
    if not cleaned:
        return "/"
    return "/" + posixpath.join(*cleaned)


def local_shell_prompt(
    sandbox_backend: SandboxBackendProtocol,
    *,
    file_work_dir: str,
) -> str:
    local_backend = find_virtual_local_backend(sandbox_backend)
    if local_backend is None:
        return ""
    host_root = str(Path(local_backend.cwd))
    if sandbox_shell(sandbox_backend) == "windows":
        return (
            "\n\nLocal sandbox note: file tools use virtual POSIX paths rooted at "
            f"`{file_work_dir}`. The `execute` tool runs in the Windows host shell "
            f"from `{host_root}`. For shell commands, use Windows-compatible commands "
            "and paths, or relative paths from the shell working directory; do not pass "
            "virtual paths like `/repo` to `execute`."
        )
    return (
        "\n\nLocal sandbox note: file tools use virtual POSIX paths rooted at "
        f"`{file_work_dir}`. The `execute` tool runs in the local POSIX shell "
        f"from `{host_root}`. Use relative paths from that shell working directory "
        "or host paths when running shell commands."
    )

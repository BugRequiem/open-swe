from __future__ import annotations

import shlex

from deepagents.backends.protocol import ExecuteResponse

from agent.utils.sandbox_paths import (
    aresolve_repo_dir,
    resolve_repo_dir,
    resolve_sandbox_work_dir,
)
from agent.utils.sandbox_shell import local_shell_prompt, shell_join, to_shell_path


class _FakeProvider:
    def __init__(self, work_dir: str | None = None, home_dir: str | None = None) -> None:
        self._work_dir = work_dir
        self._home_dir = home_dir

    def get_work_dir(self) -> str:
        if self._work_dir is None:
            raise RuntimeError("work dir unavailable")
        return self._work_dir

    def get_user_home_dir(self) -> str:
        if self._home_dir is None:
            raise RuntimeError("home dir unavailable")
        return self._home_dir


class _FakeSandboxBackend:
    def __init__(
        self,
        *,
        provider: _FakeProvider | None = None,
        shell_paths: dict[str, str] | None = None,
        writable_dirs: set[str] | None = None,
    ) -> None:
        self.sandbox = provider
        self.shell_paths = shell_paths or {}
        self.writable_dirs = writable_dirs or set()
        self.commands: list[str] = []

    @property
    def id(self) -> str:
        return "fake-sandbox"

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        del timeout
        self.commands.append(command)

        if command in self.shell_paths:
            return ExecuteResponse(
                output=self.shell_paths[command],
                exit_code=0,
                truncated=False,
            )

        if command.startswith("test -d "):
            path = shlex.split(command)[2]
            exit_code = 0 if path in self.writable_dirs else 1
            return ExecuteResponse(output="", exit_code=exit_code, truncated=False)

        return ExecuteResponse(output="", exit_code=1, truncated=False)


class _FakeVirtualLocalBackend(_FakeSandboxBackend):
    virtual_mode = True

    def __init__(self, cwd) -> None:
        super().__init__()
        self.cwd = cwd


class _FakeProxyBackend(_FakeSandboxBackend):
    def __init__(self, current) -> None:
        super().__init__()
        self.current = current


def test_resolve_repo_dir_uses_provider_work_dir() -> None:
    backend = _FakeSandboxBackend(
        provider=_FakeProvider(work_dir="/workspace"),
        writable_dirs={"/workspace"},
    )

    repo_dir = resolve_repo_dir(backend, "open-swe")

    assert repo_dir == "/workspace/open-swe"
    assert backend.commands == ["test -d /workspace && test -w /workspace"]


def test_resolve_sandbox_work_dir_uses_virtual_root_for_local_backend(tmp_path) -> None:
    backend = _FakeVirtualLocalBackend(tmp_path)

    work_dir = resolve_sandbox_work_dir(backend)

    assert work_dir == "/"
    assert backend.commands == []


def test_resolve_sandbox_work_dir_unwraps_proxy_for_virtual_local_backend(tmp_path) -> None:
    local_backend = _FakeVirtualLocalBackend(tmp_path)
    backend = _FakeProxyBackend(local_backend)

    work_dir = resolve_sandbox_work_dir(backend)

    assert work_dir == "/"
    assert backend.commands == []


def test_virtual_local_path_maps_to_host_shell_path(tmp_path) -> None:
    backend = _FakeVirtualLocalBackend(tmp_path)

    assert to_shell_path(backend, "/repo/subdir") == str(tmp_path / "repo" / "subdir")
    assert to_shell_path(backend, "relative") == "relative"


def test_windows_shell_join_quotes_paths_with_spaces() -> None:
    command = shell_join(["git", "-C", r"C:\Work Dir\repo", "status"], shell="windows")

    assert command == 'git -C "C:\\Work Dir\\repo" status'


def test_local_shell_prompt_describes_virtual_and_shell_paths(tmp_path) -> None:
    backend = _FakeVirtualLocalBackend(tmp_path)

    prompt = local_shell_prompt(backend, file_work_dir="/")

    assert "file tools use virtual POSIX paths" in prompt
    assert str(tmp_path) in prompt


def test_resolve_sandbox_work_dir_falls_back_to_home_when_work_dir_is_not_writable() -> None:
    backend = _FakeSandboxBackend(
        provider=_FakeProvider(work_dir="/workspace", home_dir="/home/daytona"),
        shell_paths={
            "pwd": "/workspace",
            "printf '%s' \"$HOME\"": "/home/daytona",
        },
        writable_dirs={"/home/daytona"},
    )

    work_dir = resolve_sandbox_work_dir(backend)

    assert work_dir == "/home/daytona"
    assert backend.commands == [
        "test -d /workspace && test -w /workspace",
        "pwd",
        "test -d /home/daytona && test -w /home/daytona",
    ]


def test_resolve_sandbox_work_dir_caches_the_result() -> None:
    backend = _FakeSandboxBackend(
        provider=_FakeProvider(work_dir="/workspace"),
        writable_dirs={"/workspace"},
    )

    first = resolve_sandbox_work_dir(backend)
    second = resolve_sandbox_work_dir(backend)

    assert first == "/workspace"
    assert second == "/workspace"
    assert backend.commands == ["test -d /workspace && test -w /workspace"]


async def test_aresolve_repo_dir_offloads_sync_resolution() -> None:
    backend = _FakeSandboxBackend(
        provider=_FakeProvider(work_dir="/home/daytona"),
        writable_dirs={"/home/daytona"},
    )

    repo_dir = await aresolve_repo_dir(backend, "open-swe")

    assert repo_dir == "/home/daytona/open-swe"
    assert backend.commands == ["test -d /home/daytona && test -w /home/daytona"]

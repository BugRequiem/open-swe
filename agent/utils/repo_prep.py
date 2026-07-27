"""Deterministic repo prep for the reviewer sandbox.

The reviewer reviews a single PR, so we clone its repo and check out the PR
head during agent init -- before the first model call -- instead of asking the
LLM to narrate ``gh repo clone`` mid-run. Pre-cloning also lets ``SkillsMiddleware``
discover the repo's ``.agents/skills`` / ``.claude/skills`` at its one-shot
``before_agent`` scan.

Best-effort: any failure leaves the sandbox usable (the review still works off
the fetched diff) and returns ``False`` so callers can skip skill wiring.
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
from collections.abc import Sequence

from deepagents.backends.protocol import SandboxBackendProtocol

from .sandbox_shell import (
    can_rewrite_dummy_github_token,
    shell_join,
    to_shell_path,
)

logger = logging.getLogger(__name__)

CLONE_TIMEOUT_SECONDS = 240

DEFAULT_SKILL_DIRS = (".agents/skills", ".claude/skills")

TRUSTED_SKILLS_DIRNAME = ".review-skills"


async def _execute(
    sandbox_backend: SandboxBackendProtocol,
    args: list[str],
    *,
    timeout: int | None = None,
) -> tuple[bool, str]:
    from .sandbox_shell import sandbox_shell

    command = shell_join(args, shell=sandbox_shell(sandbox_backend))
    result = await asyncio.to_thread(sandbox_backend.execute, command, timeout=timeout)
    output = getattr(result, "output", "") or ""
    exit_code = getattr(result, "exit_code", None)
    return exit_code in (0, None), output


async def _execute_with_dummy_github_token(
    sandbox_backend: SandboxBackendProtocol,
    args: list[str],
    *,
    timeout: int | None = None,
) -> tuple[bool, str]:
    from .sandbox_shell import sandbox_shell

    command = shell_join(args, shell=sandbox_shell(sandbox_backend))
    if can_rewrite_dummy_github_token(sandbox_backend):
        command = f"GH_TOKEN=dummy {command}"
        result = await asyncio.to_thread(sandbox_backend.execute, command, timeout=timeout)
        output = getattr(result, "output", "") or ""
        exit_code = getattr(result, "exit_code", None)
        return exit_code in (0, None), output

    result = await asyncio.to_thread(sandbox_backend.execute, command, timeout=timeout)
    output = getattr(result, "output", "") or ""
    exit_code = getattr(result, "exit_code", None)
    return exit_code in (0, None), output


async def _git(
    sandbox_backend: SandboxBackendProtocol,
    repo_dir: str,
    args: list[str],
    *,
    timeout: int | None = None,
) -> tuple[bool, str]:
    return await _execute(sandbox_backend, ["git", "-C", repo_dir, *args], timeout=timeout)


async def _git_with_dummy_github_token(
    sandbox_backend: SandboxBackendProtocol,
    repo_dir: str,
    args: list[str],
    *,
    timeout: int | None = None,
) -> tuple[bool, str]:
    return await _execute_with_dummy_github_token(
        sandbox_backend,
        ["git", "-C", repo_dir, *args],
        timeout=timeout,
    )


async def prepare_review_repo(
    sandbox_backend: SandboxBackendProtocol,
    *,
    work_dir: str,
    repo_owner: str,
    repo_name: str,
    head_sha: str,
    pr_number: int | None = None,
    base_sha: str = "",
) -> bool:
    """Clone-or-fetch the repo and check out ``head_sha`` in the sandbox.

    Returns ``True`` only when the repo is prepped at ``work_dir/repo_name``
    and (when ``head_sha`` is given) actually checked out at the PR head.
    """
    if not repo_owner or not repo_name:
        return False

    try:
        repo_dir = to_shell_path(sandbox_backend, posixpath.join(work_dir, repo_name))
        ok, _ = await _git(sandbox_backend, repo_dir, ["rev-parse", "--git-dir"], timeout=30)
        if ok:
            await _git_with_dummy_github_token(
                sandbox_backend, repo_dir, ["fetch", "--all", "--quiet"], timeout=120
            )
        else:
            ok, output = await _execute_with_dummy_github_token(
                sandbox_backend,
                ["gh", "repo", "clone", f"{repo_owner}/{repo_name}", repo_dir],
                timeout=CLONE_TIMEOUT_SECONDS,
            )
            if not ok:
                logger.warning(
                    "Review repo clone for %s/%s failed: %s",
                    repo_owner,
                    repo_name,
                    output,
                )
                return False

        if base_sha:
            await _git_with_dummy_github_token(
                sandbox_backend,
                repo_dir,
                ["fetch", "origin", base_sha, "--quiet"],
                timeout=120,
            )
        if head_sha:
            fetch_ok, _ = await _git_with_dummy_github_token(
                sandbox_backend,
                repo_dir,
                ["fetch", "origin", head_sha, "--quiet"],
                timeout=120,
            )
            if not fetch_ok and pr_number is not None:
                await _git_with_dummy_github_token(
                    sandbox_backend,
                    repo_dir,
                    ["fetch", "origin", f"refs/pull/{pr_number}/head", "--quiet"],
                    timeout=120,
                )
            ok, output = await _git(
                sandbox_backend,
                repo_dir,
                ["checkout", "--force", head_sha, "--quiet"],
                timeout=60,
            )
            if not ok:
                logger.warning(
                    "Review repo checkout for %s/%s failed: %s",
                    repo_owner,
                    repo_name,
                    output,
                )
                return False
            ok, output = await _git(sandbox_backend, repo_dir, ["rev-parse", "HEAD"], timeout=30)
            if not ok or output.strip().splitlines()[0:1] != [head_sha]:
                logger.warning(
                    "Review repo prep for %s/%s did not reach head %s: %s",
                    repo_owner,
                    repo_name,
                    head_sha,
                    output,
                )
                return False
    except Exception:  # noqa: BLE001
        logger.warning("Failed to prep review repo %s/%s", repo_owner, repo_name, exc_info=True)
        return False

    logger.info(
        "Prepped review repo %s/%s at %s (head=%s)",
        repo_owner,
        repo_name,
        posixpath.join(work_dir, repo_name),
        head_sha or "<none>",
    )
    return True


async def materialize_trusted_skills(
    sandbox_backend: SandboxBackendProtocol,
    *,
    repo_dir: str,
    trusted_ref: str,
    skill_dirs: Sequence[str] = DEFAULT_SKILL_DIRS,
) -> list[str]:
    """Extract skill dirs from ``trusted_ref`` into a path outside the checkout.

    Skills are sourced from the PR's base sha -- never the PR head, which the
    PR author controls -- so a PR cannot inject instructions into the reviewer
    prompt by adding or editing a ``SKILL.md``. Returns the extracted source
    dirs (with a trailing slash, as SkillsMiddleware expects).
    """
    if not trusted_ref:
        return []
    dest_root = posixpath.join(posixpath.dirname(repo_dir), TRUSTED_SKILLS_DIRNAME)
    repo_dir_shell = to_shell_path(sandbox_backend, repo_dir)

    sources: list[str] = []
    for skill_dir in skill_dirs:
        dest = posixpath.join(dest_root, skill_dir)
        try:
            exists, _ = await _git(
                sandbox_backend,
                repo_dir_shell,
                ["cat-file", "-e", f"{trusted_ref}:{skill_dir}"],
                timeout=30,
            )
            if not exists:
                continue
            listed, output = await _git(
                sandbox_backend,
                repo_dir_shell,
                ["ls-tree", "-r", "--name-only", trusted_ref, "--", skill_dir],
                timeout=30,
            )
            if not listed:
                continue

            wrote = False
            prefix = f"{skill_dir.rstrip('/')}/"
            for path in output.splitlines():
                path = path.strip()
                if not path.startswith(prefix) or path.endswith("/"):
                    continue
                shown, content = await _git(
                    sandbox_backend,
                    repo_dir_shell,
                    ["show", f"{trusted_ref}:{path}"],
                    timeout=30,
                )
                if not shown:
                    continue
                relative_path = path.removeprefix(prefix)
                await asyncio.to_thread(
                    sandbox_backend.write,
                    posixpath.join(dest, relative_path),
                    content,
                )
                wrote = True
        except Exception:  # noqa: BLE001
            logger.warning("Failed to extract trusted skills %s", skill_dir, exc_info=True)
            continue
        if wrote:
            sources.append(f"{dest}/")
    return sources

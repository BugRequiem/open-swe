"""Dashboard API helpers for Product Projects."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import HTTPException
from pydantic import BaseModel, Field, field_validator

from ..dispatch import create_durable_run
from ..utils.thread_ops import (
    get_thread_active_status,
    langgraph_client,
    langgraph_url,
    list_queued_messages_for_thread,
    queue_message_for_thread,
)
from .product_projects import (
    PRODUCT_APPROVAL_APPROVED,
    PRODUCT_APPROVAL_REJECTED,
    delete_product_project,
    delete_product_upload,
    get_product_project,
    list_engineering_tasks,
    list_product_documents,
    list_product_features,
    list_product_threads,
    list_product_uploads,
    record_product_thread,
    save_product_upload,
    set_product_approval,
    upsert_product_project,
)
from .repo_access import repo_config_for_user, require_repo_access_for_user
from .thread_api import (
    _DASHBOARD_STREAM_MODES,
    _PROXY_REQUEST_TIMEOUT,
    _agent_version_metadata,
    _command_message_content,
    _command_prompt_text,
    _extract_run_id_from_command_response,
    _langgraph_proxy_headers,
    _now_ms,
    _require_json_content_type,
    _resolve_run_email,
    get_dashboard_thread_state,
    proxy_dashboard_thread_history,
    proxy_dashboard_thread_run_cancel,
    proxy_dashboard_thread_stream_events,
)

_PRODUCT_ASSISTANT_ID = "product"
_PRODUCT_SOURCE = "product"
logger = logging.getLogger(__name__)


class ProductProjectCreateBody(BaseModel):
    title: str = Field(min_length=1, max_length=160)
    prompt: str | None = Field(default=None, max_length=20_000)
    repo: str | None = None


class ProductProjectMessageBody(BaseModel):
    content: str = Field(min_length=1, max_length=20_000)
    thread_id: str | None = None


class ProductProjectThreadCreateBody(BaseModel):
    title: str | None = Field(default=None, max_length=160)


class ProductUploadBody(BaseModel):
    file_name: str = Field(min_length=1, max_length=240)
    content: str | None = Field(default=None, max_length=1_500_000)
    data_base64: str | None = Field(default=None, max_length=1_500_000)
    mime_type: str | None = Field(default=None, max_length=120)
    size: int | None = Field(default=None, ge=0, le=1_000_000)

    @field_validator("file_name")
    @classmethod
    def _clean_file_name(cls, value: str) -> str:
        return value.replace("\\", "/").rsplit("/", 1)[-1].strip()

    @field_validator("content", "data_base64")
    @classmethod
    def _non_empty_optional(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ProductApprovalDecisionBody(BaseModel):
    approved: bool
    notes: str | None = Field(default=None, max_length=4000)
    continue_run: bool = False
    thread_id: str | None = None


def _project_summary(record: dict[str, Any]) -> dict[str, Any]:
    repo = record.get("repo") if isinstance(record.get("repo"), dict) else None
    return {
        "projectId": record.get("project_id"),
        "title": record.get("title"),
        "repo": f"{repo.get('owner')}/{repo.get('name')}" if repo else None,
        "status": record.get("status"),
        "currentPhase": record.get("current_phase"),
        "lastThreadId": record.get("last_thread_id"),
        "createdAt": record.get("created_at"),
        "updatedAt": record.get("updated_at"),
        "approvals": record.get("approvals") if isinstance(record.get("approvals"), dict) else {},
    }


def _upload_summary(upload: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in upload.items() if key != "content"}


async def _project_detail(record: dict[str, Any]) -> dict[str, Any]:
    project_id = str(record["project_id"])
    product_threads = await list_product_threads(project_id)
    if product_threads:
        queued_by_thread = await asyncio.gather(
            *(
                list_queued_messages_for_thread(str(thread.get("thread_id") or ""))
                for thread in product_threads
            )
        )
        product_threads = [
            {**thread, "queuedMessages": queued}
            for thread, queued in zip(product_threads, queued_by_thread, strict=True)
        ]
    return {
        **_project_summary(record),
        "project": record,
        "documents": await list_product_documents(project_id),
        "uploadedDocuments": [
            _upload_summary(upload) for upload in await list_product_uploads(project_id)
        ],
        "productThreads": product_threads,
        "features": await list_product_features(project_id),
        "engineeringTasks": await list_engineering_tasks(project_id),
    }


async def _search_project_values(filter: dict[str, Any]) -> list[dict[str, Any]]:
    client = langgraph_client()
    result = await client.store.search_items(["product_projects"], filter=filter, limit=1000)
    items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
    records: list[dict[str, Any]] = []
    for item in items or []:
        value = item.get("value") if isinstance(item, dict) else getattr(item, "value", None)
        if isinstance(value, dict):
            records.append(value)
    return records


async def _thread_product_project_id(thread_id: str) -> str | None:
    try:
        thread = await langgraph_client().threads.get(thread_id)
    except Exception:
        return None
    metadata = (
        thread.get("metadata") if isinstance(thread, dict) else getattr(thread, "metadata", {})
    )
    if not isinstance(metadata, dict):
        return None
    project_id = metadata.get("product_project_id")
    return project_id if isinstance(project_id, str) and project_id else None


async def _dedupe_project_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        group_key = str(record.get("last_thread_id") or record.get("project_id") or uuid.uuid4())
        grouped.setdefault(group_key, []).append(record)

    deduped: list[dict[str, Any]] = []
    for group_key, group in grouped.items():
        if len(group) == 1:
            deduped.append(group[0])
            continue
        thread_project_id = await _thread_product_project_id(group_key)
        selected = next(
            (
                record
                for record in group
                if thread_project_id and record.get("project_id") == thread_project_id
            ),
            None,
        )
        deduped.append(
            selected
            or max(
                group,
                key=lambda item: (
                    bool(item.get("last_thread_id")),
                    str(item.get("updated_at") or ""),
                ),
            )
        )
    return deduped


async def list_product_projects(login: str) -> list[dict[str, Any]]:
    records = await _search_project_values({"owner_login": login})
    records = await _dedupe_project_records(records)
    records.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
    return [_project_summary(record) for record in records]


async def get_product_project_detail(project_id: str, login: str) -> dict[str, Any]:
    record = await get_product_project(project_id)
    if not record or record.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    repo = record.get("repo")
    if isinstance(repo, dict) and repo.get("owner") and repo.get("name"):
        await require_repo_access_for_user(login, f"{repo['owner']}/{repo['name']}")
    return await _project_detail(record)


def _guess_upload_kind(file_name: str, mime_type: str | None) -> str:
    lower_name = file_name.lower()
    lower_mime = (mime_type or "").lower()
    if lower_mime == "application/pdf" or lower_name.endswith(".pdf"):
        return "pdf"
    if (
        lower_mime
        == "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        or lower_name.endswith(".docx")
    ):
        return "docx"
    return "text"


def _decode_upload_bytes(body: ProductUploadBody) -> bytes:
    if body.data_base64 is not None:
        try:
            return base64.b64decode(body.data_base64, validate=True)
        except binascii.Error as exc:
            raise HTTPException(400, "invalid base64 document data") from exc
    if body.content is not None:
        return body.content.encode("utf-8")
    raise HTTPException(400, "document content is required")


def _extract_pdf_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF parsing requires pypdf to be installed") from exc
    reader = PdfReader(io.BytesIO(data))
    pages: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(f"--- page {index} ---\n{page_text.strip()}")
    return "\n\n".join(pages)


def _extract_docx_text(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("DOCX parsing requires python-docx to be installed") from exc
    document = Document(io.BytesIO(data))
    paragraphs = [paragraph.text.strip() for paragraph in document.paragraphs]
    table_rows: list[str] = []
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                table_rows.append(" | ".join(cells))
    return "\n".join([line for line in [*paragraphs, *table_rows] if line])


def _extract_text_upload(body: ProductUploadBody) -> dict[str, str | None]:
    data = _decode_upload_bytes(body)
    kind = _guess_upload_kind(body.file_name, body.mime_type)
    parse_status = "parsed"
    parse_error = None
    try:
        if kind == "pdf":
            content = _extract_pdf_text(data)
        elif kind == "docx":
            content = _extract_docx_text(data)
        else:
            content = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HTTPException(400, "uploaded text document must be UTF-8 encoded") from exc
    except Exception as exc:
        content = ""
        parse_status = "failed"
        parse_error = str(exc)
    content = content.strip()
    if not content and parse_status == "parsed":
        parse_status = "empty"
    return {
        "content": content,
        "content_type": kind,
        "parse_status": parse_status,
        "parse_error": parse_error,
        "summary": _summarize_upload_content(content, parse_status=parse_status, parse_error=parse_error),
    }


def _summarize_upload_content(
    content: str,
    *,
    parse_status: str | None = None,
    parse_error: str | None = None,
) -> str:
    if parse_status == "failed":
        return f"Parsing failed: {parse_error or 'unknown error'}"
    if not content.strip():
        return "No extractable text was found."
    compact = " ".join(line.strip() for line in content.splitlines() if line.strip())
    return compact[:1200]


def _uploaded_documents_context(uploads: list[dict[str, Any]]) -> str:
    if not uploads:
        return ""
    sections: list[str] = []
    for upload in uploads:
        summary = str(upload.get("summary") or "").strip()
        if not summary and upload.get("content"):
            summary = _summarize_upload_content(str(upload.get("content") or ""))
        sections.append(
            f"## {upload.get('file_name') or upload.get('upload_id')}\n"
            f"upload_id: {upload.get('upload_id')}\n"
            f"mime_type: {upload.get('mime_type') or 'unknown'}\n"
            f"content_type: {upload.get('content_type') or 'text'}\n"
            f"parse_status: {upload.get('parse_status') or 'parsed'}\n"
            f"size: {upload.get('size') or 'unknown'} bytes\n"
            f"summary: {summary or 'No summary available.'}"
        )
    return (
        "\n\nUploaded project document index:\n\n"
        + "\n\n".join(sections)
        + "\n\nUse `read_product_upload_tool` with an upload_id when you need full extracted text."
    )


async def create_product_project(
    login: str,
    body: ProductProjectCreateBody,
    *,
    email: str | None = None,
) -> dict[str, Any]:
    repo = await repo_config_for_user(login, body.repo)
    project = await upsert_product_project(
        title=body.title,
        owner_login=login,
        repo=repo,
        source_thread_id=None,
    )
    if body.prompt and body.prompt.strip():
        project = await upsert_product_project(
            project_id=str(project["project_id"]),
            title=body.title,
            owner_login=login,
            repo=repo,
            source_thread_id=None,
            status=project.get("status"),
            current_phase=project.get("current_phase"),
        )
        project["initial_prompt"] = body.prompt.strip()
        await langgraph_client().store.put_item(
            ["product_projects"], str(project["project_id"]), project
        )
    return await _project_detail(project)


async def _product_thread_metadata(
    *,
    project: dict[str, Any],
    project_id: str,
    login: str,
    thread_id: str,
) -> dict[str, Any]:
    repo = project.get("repo") if isinstance(project.get("repo"), dict) else None
    now_ms = _now_ms()
    metadata: dict[str, Any] = {
        "source": _PRODUCT_SOURCE,
        "kind": "product_project",
        "product_project_id": project_id,
        "github_login": login,
        "title": project.get("title") or "Product project",
        "created_at_ms": now_ms,
        "updated_at_ms": now_ms,
    }
    if repo:
        metadata["repo_owner"] = repo["owner"]
        metadata["repo_name"] = repo["name"]
    return metadata


async def create_product_project_thread(
    project_id: str,
    login: str,
    body: ProductProjectThreadCreateBody,
) -> dict[str, Any]:
    project = await get_product_project(project_id)
    if not project or project.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    project_id = str(project["project_id"])
    thread_id = str(uuid.uuid4())
    metadata = await _product_thread_metadata(
        project=project,
        project_id=project_id,
        login=login,
        thread_id=thread_id,
    )
    title = (body.title or "").strip() or f"Product discussion {len(await list_product_threads(project_id)) + 1}"
    metadata["title"] = title
    client = langgraph_client()
    await client.threads.create(thread_id=thread_id, metadata=metadata, if_exists="do_nothing")
    await client.threads.update(thread_id=thread_id, metadata=metadata)
    await record_product_thread(
        project_id=project_id,
        thread_id=thread_id,
        role="intake",
        title=title,
    )
    project = await upsert_product_project(
        project_id=project_id,
        title=str(project.get("title") or "Product project"),
        owner_login=login,
        repo=project.get("repo") if isinstance(project.get("repo"), dict) else None,
        source_thread_id=thread_id,
    )
    return {**(await _project_detail(project)), "threadId": thread_id, "runId": None}


async def _require_product_thread(
    project_id: str,
    thread_id: str,
    login: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    project = await get_product_project(project_id)
    if not project or project.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    if not any(item.get("thread_id") == thread_id for item in await list_product_threads(project_id)):
        raise HTTPException(404, "product thread not found")
    return project, project.get("repo") if isinstance(project.get("repo"), dict) else None


def _product_command_content_with_context(
    content: Any,
    uploads: list[dict[str, Any]],
) -> Any:
    uploaded_context = _uploaded_documents_context(uploads)
    if not uploaded_context:
        return content
    if isinstance(content, str):
        return content + uploaded_context
    if isinstance(content, list):
        next_content = list(content)
        for block in reversed(next_content):
            if isinstance(block, dict) and block.get("type") in {"text", "input_text"}:
                text = str(block.get("text") or "")
                block["text"] = text + uploaded_context
                return next_content
        next_content.append({"type": "text", "text": uploaded_context.strip()})
        return next_content
    return content


def _set_product_command_last_message_content(params: dict[str, Any], content: Any) -> None:
    messages = params.get("input", {}).get("messages") if isinstance(params.get("input"), dict) else None
    if isinstance(messages, list) and messages:
        last = messages[-1]
        if isinstance(last, dict):
            last["content"] = content


async def _enrich_product_run_start_command(
    project_id: str,
    thread_id: str,
    login: str,
    command: dict[str, Any],
    *,
    email: str | None = None,
) -> dict[str, Any]:
    project, repo = await _require_product_thread(project_id, thread_id, login)
    params = command.get("params")
    if not isinstance(params, dict):
        params = {}
        command["params"] = params
    client_config = params.get("config")
    if not isinstance(client_config, dict):
        client_config = {}

    content = _command_message_content(params)
    content = _product_command_content_with_context(
        content,
        await list_product_uploads(project_id),
    )
    _set_product_command_last_message_content(params, content)

    metadata = await _product_thread_metadata(
        project=project,
        project_id=project_id,
        login=login,
        thread_id=thread_id,
    )
    metadata["title"] = _command_prompt_text(content)[:120] or metadata.get("title")
    await langgraph_client().threads.update(
        thread_id=thread_id,
        metadata={**metadata, "updated_at_ms": _now_ms()},
    )
    await record_product_thread(
        project_id=project_id,
        thread_id=thread_id,
        role="intake",
        title=str(metadata.get("title") or "Product discussion"),
    )
    await upsert_product_project(
        project_id=project_id,
        title=str(project.get("title") or "Product project"),
        owner_login=login,
        repo=repo,
        status=project.get("status"),
        current_phase=project.get("current_phase"),
        source_thread_id=thread_id,
    )

    configurable: dict[str, Any] = {
        "thread_id": thread_id,
        "source": _PRODUCT_SOURCE,
        "github_login": login,
        "user_email": email or "",
        "product_project_id": project_id,
    }
    if repo:
        configurable["repo"] = repo
        configurable["chat_repo_owner"] = repo["owner"]
        configurable["chat_repo_name"] = repo["name"]

    run_metadata = params.get("metadata")
    if not isinstance(run_metadata, dict):
        run_metadata = {}

    params["assistant_id"] = _PRODUCT_ASSISTANT_ID
    params.setdefault("stream_mode", list(_DASHBOARD_STREAM_MODES))
    params.setdefault("stream_resumable", True)
    params["config"] = {**client_config, "configurable": configurable}
    params["metadata"] = {**run_metadata, **_agent_version_metadata()}
    return command


async def proxy_product_thread_commands(
    project_id: str,
    thread_id: str,
    login: str,
    body: bytes,
    *,
    email: str | None = None,
    content_type: str = "application/json",
) -> tuple[int, bytes, str | None]:
    _require_json_content_type(content_type)
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, "command body must be a JSON object") from exc
    if not isinstance(parsed, dict):
        raise HTTPException(400, "command body must be a JSON object")
    await _require_product_thread(project_id, thread_id, login)
    if parsed.get("method") == "run.start":
        parsed = await _enrich_product_run_start_command(
            project_id,
            thread_id,
            login,
            parsed,
            email=email,
        )
    url = f"{langgraph_url().rstrip('/')}/threads/{thread_id}/commands"
    headers = _langgraph_proxy_headers(content_type=content_type)
    async with httpx.AsyncClient(timeout=_PROXY_REQUEST_TIMEOUT) as client:
        response = await client.post(url, content=json.dumps(parsed).encode(), headers=headers)
    if parsed.get("method") == "run.start" and response.status_code in {200, 202, 204}:
        run_id = None
        if response.content:
            try:
                run_id = _extract_run_id_from_command_response(json.loads(response.content))
            except json.JSONDecodeError:
                run_id = None
        if run_id:
            await langgraph_client().threads.update(
                thread_id=thread_id,
                metadata={
                    "latest_run_id": run_id,
                    "latest_run_status": "pending",
                    "updated_at_ms": _now_ms(),
                },
            )
    return response.status_code, response.content, response.headers.get("content-type")


async def proxy_product_thread_stream_events(
    project_id: str,
    thread_id: str,
    login: str,
    body: bytes,
    *,
    email: str | None = None,
    content_type: str = "application/json",
) -> AsyncIterator[bytes]:
    await _require_product_thread(project_id, thread_id, login)
    return await proxy_dashboard_thread_stream_events(
        thread_id,
        login,
        body,
        email=email,
        content_type=content_type,
    )


async def get_product_thread_state(
    project_id: str,
    thread_id: str,
    login: str,
    *,
    email: str | None = None,
) -> dict[str, Any]:
    await _require_product_thread(project_id, thread_id, login)
    return await get_dashboard_thread_state(thread_id, login, email=email)


async def proxy_product_thread_history(
    project_id: str,
    thread_id: str,
    login: str,
    body: bytes,
    *,
    email: str | None = None,
    content_type: str = "application/json",
) -> tuple[int, bytes, str | None]:
    await _require_product_thread(project_id, thread_id, login)
    return await proxy_dashboard_thread_history(
        thread_id,
        login,
        body,
        email=email,
        content_type=content_type,
    )


async def proxy_product_thread_run_cancel(
    project_id: str,
    thread_id: str,
    run_id: str,
    login: str,
    *,
    wait: str = "0",
    action: str = "interrupt",
    email: str | None = None,
) -> tuple[int, bytes, str | None]:
    await _require_product_thread(project_id, thread_id, login)
    return await proxy_dashboard_thread_run_cancel(
        thread_id,
        run_id,
        login,
        wait=wait,
        action=action,
        email=email,
    )


async def send_product_project_message(
    project_id: str,
    login: str,
    body: ProductProjectMessageBody,
    *,
    email: str | None = None,
) -> dict[str, Any]:
    project = await get_product_project(project_id)
    if not project or project.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    repo = project.get("repo") if isinstance(project.get("repo"), dict) else None
    project_id = str(project["project_id"])
    requested_thread_id = body.thread_id.strip() if isinstance(body.thread_id, str) else ""
    thread_id = requested_thread_id or project.get("last_thread_id")
    thread_id = thread_id if isinstance(thread_id, str) and thread_id else str(uuid.uuid4())
    now_ms = _now_ms()
    metadata = await _product_thread_metadata(
        project=project,
        project_id=project_id,
        login=login,
        thread_id=thread_id,
    )
    if requested_thread_id:
        matching_thread = next(
            (
                item
                for item in await list_product_threads(project_id)
                if item.get("thread_id") == requested_thread_id
            ),
            None,
        )
        if not matching_thread:
            raise HTTPException(404, "product thread not found")
        metadata["title"] = matching_thread.get("title") or metadata["title"]
    client = langgraph_client()
    await client.threads.create(thread_id=thread_id, metadata=metadata, if_exists="do_nothing")
    await client.threads.update(thread_id=thread_id, metadata=metadata)
    await record_product_thread(
        project_id=project_id,
        thread_id=thread_id,
        role="intake",
        title=str(metadata.get("title") or project.get("title") or "Product discussion"),
    )
    profile: dict[str, Any] = {}
    user_email = (await _resolve_run_email(login, profile)) or email or ""
    configurable: dict[str, Any] = {
        "thread_id": thread_id,
        "source": _PRODUCT_SOURCE,
        "github_login": login,
        "user_email": user_email,
        "product_project_id": project_id,
    }
    if repo:
        configurable["repo"] = repo
        configurable["chat_repo_owner"] = repo["owner"]
        configurable["chat_repo_name"] = repo["name"]
    uploads = await list_product_uploads(project_id)
    content = body.content.strip() + _uploaded_documents_context(uploads)

    active = await get_thread_active_status(thread_id)
    if active is None:
        raise HTTPException(502, "could not determine whether product thread is active")
    if active:
        queued = await queue_message_for_thread(
            thread_id,
            {
                "text": content,
                "display_text": body.content.strip(),
                "source": _PRODUCT_SOURCE,
            },
        )
        if not queued:
            raise HTTPException(502, "failed to queue product message")
        project = await upsert_product_project(
            project_id=project_id,
            title=str(project.get("title") or "Product project"),
            owner_login=login,
            repo=repo,
            source_thread_id=thread_id,
        )
        return {**(await _project_detail(project)), "threadId": thread_id, "runId": None}

    run = await create_durable_run(
        thread_id,
        _PRODUCT_ASSISTANT_ID,
        input={"messages": [{"role": "user", "content": content}]},
        source=_PRODUCT_SOURCE,
        config={"configurable": configurable, "metadata": _agent_version_metadata()},
        metadata=metadata,
        client=client,
        stream_mode=list(_DASHBOARD_STREAM_MODES),
        stream_resumable=True,
    )
    run_id = run.get("run_id") if isinstance(run, dict) else getattr(run, "run_id", None)
    project = await upsert_product_project(
        project_id=project_id,
        title=str(project.get("title") or "Product project"),
        owner_login=login,
        repo=repo,
        source_thread_id=thread_id,
    )
    await client.threads.update(
        thread_id=thread_id,
        metadata={"latest_run_id": run_id, "latest_run_status": "pending", "updated_at_ms": now_ms},
    )
    return {**(await _project_detail(project)), "threadId": thread_id, "runId": run_id}


async def upload_product_project_document(
    project_id: str,
    login: str,
    body: ProductUploadBody,
) -> dict[str, Any]:
    project = await get_product_project(project_id)
    if not project or project.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    parsed = _extract_text_upload(body)
    await save_product_upload(
        project_id=project_id,
        file_name=body.file_name,
        content=str(parsed["content"] or ""),
        mime_type=body.mime_type,
        size=body.size,
        uploaded_by=login,
        summary=parsed["summary"],
        content_type=parsed["content_type"],
        parse_status=parsed["parse_status"],
        parse_error=parsed["parse_error"],
    )
    return await _project_detail(project)


async def delete_product_project_upload(
    project_id: str, upload_id: str, login: str
) -> dict[str, Any]:
    project = await get_product_project(project_id)
    if not project or project.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    deleted = await delete_product_upload(project_id, upload_id)
    if not deleted:
        raise HTTPException(404, "uploaded document not found")
    return await _project_detail(project)


async def decide_product_approval(
    project_id: str,
    approval_key: str,
    login: str,
    body: ProductApprovalDecisionBody,
) -> dict[str, Any]:
    record = await get_product_project(project_id)
    if not record or record.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    status = PRODUCT_APPROVAL_APPROVED if body.approved else PRODUCT_APPROVAL_REJECTED
    updated = await set_product_approval(
        project_id=project_id,
        approval_key=approval_key,
        status=status,
        summary=f"Dashboard {'approved' if body.approved else 'rejected'} {approval_key}",
        decided_by=login,
        notes=(body.notes or "").strip(),
    )
    if not updated:
        raise HTTPException(404, "product project not found")
    if body.approved and body.continue_run:
        return await send_product_project_message(
            project_id,
            login,
            ProductProjectMessageBody(
                content=(
                    f"Approval `{approval_key}` has been approved in the dashboard. "
                    "Continue to the next appropriate Product Agent step."
                ),
                thread_id=body.thread_id,
            ),
        )
    return await _project_detail(updated)


async def delete_product_project_for_user(project_id: str, login: str) -> None:
    record = await get_product_project(project_id)
    if not record or record.get("owner_login") != login:
        raise HTTPException(404, "product project not found")
    client = langgraph_client()
    now_ms = _now_ms()
    thread_ids = {
        thread_id
        for thread in await list_product_threads(project_id)
        if isinstance((thread_id := thread.get("thread_id")), str) and thread_id
    }
    try:
        matched_threads = await client.threads.search(
            metadata={"source": _PRODUCT_SOURCE, "product_project_id": project_id},
            limit=1000,
            select=["thread_id"],
        )
    except Exception:
        logger.debug(
            "Could not search product threads for deleted project %s",
            project_id,
            exc_info=True,
        )
        matched_threads = []
    for thread in matched_threads or []:
        if not isinstance(thread, dict):
            continue
        thread_id = thread.get("thread_id") or thread.get("id")
        if isinstance(thread_id, str) and thread_id:
            thread_ids.add(thread_id)
    for thread_id in thread_ids:
        try:
            await client.threads.update(
                thread_id=thread_id,
                metadata={
                    "deleted_product_project": True,
                    "deleted_product_project_id": project_id,
                    "resolved": True,
                    "resolved_at_ms": now_ms,
                    "updated_at_ms": now_ms,
                },
            )
        except Exception:
            logger.debug(
                "Could not mark product thread %s deleted for project %s",
                thread_id,
                project_id,
                exc_info=True,
            )
    deleted = await delete_product_project(project_id)
    if not deleted:
        raise HTTPException(404, "product project not found")

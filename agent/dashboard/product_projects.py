"""Store-backed Product Agent project state.

Product projects are durable planning objects. They live in LangGraph Store,
not in any sandbox, so dashboard views and follow-up runs can load them across
threads, sandboxes, and engineering PRs.
"""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from typing import Any

from langgraph_sdk import get_client

PRODUCT_PROJECTS_NAMESPACE: list[str] = ["product_projects"]
PRODUCT_PROJECT_DOCUMENTS_NAMESPACE = "product_project_documents"
PRODUCT_PROJECT_DOCUMENT_VERSIONS_NAMESPACE = "product_project_document_versions"
PRODUCT_PROJECT_UPLOADS_NAMESPACE = "product_project_uploads"
PRODUCT_PROJECT_FEATURES_NAMESPACE = "product_project_features"
PRODUCT_PROJECT_THREADS_NAMESPACE = "product_project_threads"
PRODUCT_PROJECT_ENGINEERING_TASKS_NAMESPACE = "product_project_engineering_tasks"

DEFAULT_PROJECT_STATUS = "planning"
DEFAULT_PROJECT_PHASE = "intake"
DEFAULT_FEATURE_STATUS = "pending"
PRODUCT_APPROVAL_APPROVED = "approved"
PRODUCT_APPROVAL_PENDING = "pending"
PRODUCT_APPROVAL_REJECTED = "rejected"


def _client():
    return get_client()


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def _project_namespace(project_id: str, suffix: str) -> list[str]:
    return [suffix, project_id]


def _document_version_namespace(project_id: str, store_key: str) -> list[str]:
    return [PRODUCT_PROJECT_DOCUMENT_VERSIONS_NAMESPACE, project_id, store_key]


def _value(item: Any) -> dict[str, Any] | None:
    if item is None:
        return None
    value = item.get("value") if isinstance(item, dict) else getattr(item, "value", None)
    return value if isinstance(value, dict) else None


def _clean_id(value: str, *, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_.-]+", "-", value.strip()).strip("-._").lower()
    return cleaned or fallback


def normalize_product_doc_key(doc_key: str) -> str:
    cleaned = re.sub(r"\s+", "-", doc_key.strip().replace("\\", "/")).strip("/").lower()
    cleaned = re.sub(r"/+", "/", cleaned)
    if cleaned.endswith(".markdown"):
        cleaned = f"{cleaned.removesuffix('.markdown')}.md"
    if cleaned and "." not in cleaned.rsplit("/", 1)[-1]:
        cleaned = f"{cleaned}.md"
    return cleaned


def product_doc_store_key(doc_key: str) -> str:
    logical_key = normalize_product_doc_key(doc_key)
    if logical_key.endswith(".md"):
        logical_key = logical_key.removesuffix(".md")
    return logical_key.replace(".", "-")


def new_project_id(title: str | None = None) -> str:
    prefix = _clean_id(title or "product-project", fallback="product-project")[:40]
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


async def get_product_project(project_id: str) -> dict[str, Any] | None:
    return _value(await _client().store.get_item(PRODUCT_PROJECTS_NAMESPACE, project_id))


async def upsert_product_project(
    *,
    project_id: str | None = None,
    title: str,
    owner_login: str | None = None,
    repo: dict[str, str] | None = None,
    status: str | None = None,
    current_phase: str | None = None,
    source_thread_id: str | None = None,
) -> dict[str, Any]:
    resolved_id = project_id or new_project_id(title)
    now = _now_iso()
    existing = await get_product_project(resolved_id)
    record: dict[str, Any] = {
        **(existing or {}),
        "project_id": resolved_id,
        "title": title.strip() or existing.get("title") if existing else title.strip(),
        "owner_login": owner_login or (existing or {}).get("owner_login"),
        "repo": repo if repo is not None else (existing or {}).get("repo"),
        "status": status or (existing or {}).get("status") or DEFAULT_PROJECT_STATUS,
        "current_phase": current_phase
        or (existing or {}).get("current_phase")
        or DEFAULT_PROJECT_PHASE,
        "updated_at": now,
    }
    if existing is None:
        record["created_at"] = now
    if source_thread_id:
        record["last_thread_id"] = source_thread_id
    await _client().store.put_item(PRODUCT_PROJECTS_NAMESPACE, resolved_id, record)
    if source_thread_id:
        await record_product_thread(
            project_id=resolved_id,
            thread_id=source_thread_id,
            role="intake",
        )
    return record


async def update_product_project(project_id: str, patch: dict[str, Any]) -> dict[str, Any] | None:
    existing = await get_product_project(project_id)
    if not existing:
        return None
    record = {**existing, **patch, "updated_at": _now_iso()}
    await _client().store.put_item(PRODUCT_PROJECTS_NAMESPACE, project_id, record)
    return record


async def set_product_approval(
    *,
    project_id: str,
    approval_key: str,
    status: str,
    summary: str,
    requested_by: str | None = None,
    decided_by: str | None = None,
    notes: str | None = None,
) -> dict[str, Any] | None:
    existing = await get_product_project(project_id)
    if not existing:
        return None
    approvals = existing.get("approvals") if isinstance(existing.get("approvals"), dict) else {}
    current = approvals.get(approval_key) if isinstance(approvals.get(approval_key), dict) else {}
    now = _now_iso()
    record = {
        **current,
        "approval_key": approval_key,
        "status": status,
        "summary": summary,
        "notes": notes,
        "updated_at": now,
    }
    if status == PRODUCT_APPROVAL_PENDING:
        record["requested_by"] = requested_by
        record["requested_at"] = now
        record.pop("decided_by", None)
        record.pop("decided_at", None)
    else:
        record["decided_by"] = decided_by
        record["decided_at"] = now
    return await update_product_project(
        project_id, {"approvals": {**approvals, approval_key: record}}
    )


async def product_approval_status(project_id: str, approval_key: str) -> str | None:
    project = await get_product_project(project_id)
    if not project:
        return None
    approvals = project.get("approvals")
    if not isinstance(approvals, dict):
        return None
    record = approvals.get(approval_key)
    if not isinstance(record, dict):
        return None
    status = record.get("status")
    return status if isinstance(status, str) else None


async def get_product_thread(project_id: str, thread_id: str) -> dict[str, Any] | None:
    return _value(
        await _client().store.get_item(
            _project_namespace(project_id, PRODUCT_PROJECT_THREADS_NAMESPACE),
            thread_id,
        )
    )


async def record_product_thread(
    *,
    project_id: str,
    thread_id: str,
    role: str,
    title: str | None = None,
) -> dict[str, Any]:
    now = _now_iso()
    existing = await get_product_thread(project_id, thread_id)
    record = {
        **(existing or {}),
        "project_id": project_id,
        "thread_id": thread_id,
        "role": role,
        "title": title or (existing or {}).get("title") or role,
        "updated_at": now,
        "created_at": (existing or {}).get("created_at") or now,
    }
    await _client().store.put_item(
        _project_namespace(project_id, PRODUCT_PROJECT_THREADS_NAMESPACE),
        thread_id,
        record,
    )
    return record


async def delete_product_thread(project_id: str, thread_id: str) -> bool:
    item = await _client().store.get_item(
        _project_namespace(project_id, PRODUCT_PROJECT_THREADS_NAMESPACE),
        thread_id,
    )
    if not _value(item):
        return False
    await _client().store.delete_item(
        _project_namespace(project_id, PRODUCT_PROJECT_THREADS_NAMESPACE),
        thread_id,
    )
    return True


async def get_product_document(project_id: str, doc_key: str) -> dict[str, Any] | None:
    logical_key = normalize_product_doc_key(doc_key)
    store_key = product_doc_store_key(doc_key)
    document = _value(
        await _client().store.get_item(
            _project_namespace(project_id, PRODUCT_PROJECT_DOCUMENTS_NAMESPACE),
            store_key,
        )
    )
    if document is not None:
        return {**document, "doc_key": logical_key, "store_key": store_key}
    if store_key == doc_key:
        return None
    document = _value(
        await _client().store.get_item(
            _project_namespace(project_id, PRODUCT_PROJECT_DOCUMENTS_NAMESPACE),
            doc_key,
        )
    )
    if document is None:
        return None
    return {**document, "doc_key": logical_key, "store_key": doc_key}


async def list_product_documents(project_id: str) -> list[dict[str, Any]]:
    result = await _client().store.search_items(
        _project_namespace(project_id, PRODUCT_PROJECT_DOCUMENTS_NAMESPACE),
        limit=1000,
    )
    items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
    docs = [value for item in items or [] if (value := _value(item)) is not None]
    merged: dict[str, dict[str, Any]] = {}
    for doc in docs:
        raw_key = str(doc.get("store_key") or doc.get("doc_key") or "")
        logical_key = normalize_product_doc_key(str(doc.get("doc_key") or raw_key))
        store_key = str(doc.get("store_key") or product_doc_store_key(logical_key))
        if not logical_key:
            continue
        existing = merged.get(logical_key)
        candidate = {**doc, "doc_key": logical_key, "store_key": store_key}
        if raw_key and raw_key not in {logical_key, store_key}:
            candidate["legacy_doc_keys"] = sorted({*candidate.get("legacy_doc_keys", []), raw_key})
        if existing is None or str(candidate.get("updated_at") or "") >= str(
            existing.get("updated_at") or ""
        ):
            legacy_keys = set(existing.get("legacy_doc_keys", []) if existing else [])
            legacy_keys.update(candidate.get("legacy_doc_keys", []))
            candidate["legacy_doc_keys"] = sorted(legacy_keys)
            merged[logical_key] = candidate
        elif raw_key and raw_key not in {logical_key, store_key}:
            existing["legacy_doc_keys"] = sorted({*existing.get("legacy_doc_keys", []), raw_key})
    docs = list(merged.values())
    docs.sort(key=lambda item: item.get("doc_key", ""))
    return docs


async def save_product_upload(
    *,
    project_id: str,
    file_name: str,
    content: str,
    mime_type: str | None = None,
    size: int | None = None,
    uploaded_by: str | None = None,
    summary: str | None = None,
    content_type: str | None = None,
    parse_status: str | None = None,
    parse_error: str | None = None,
) -> dict[str, Any]:
    upload_id = uuid.uuid4().hex
    now = _now_iso()
    record = {
        "project_id": project_id,
        "upload_id": upload_id,
        "file_name": file_name,
        "mime_type": mime_type,
        "size": size,
        "content": content,
        "summary": summary,
        "content_type": content_type or "text",
        "parse_status": parse_status or "parsed",
        "parse_error": parse_error,
        "uploaded_by": uploaded_by,
        "created_at": now,
        "updated_at": now,
    }
    await _client().store.put_item(
        _project_namespace(project_id, PRODUCT_PROJECT_UPLOADS_NAMESPACE),
        upload_id,
        record,
    )
    return record


async def get_product_upload(project_id: str, upload_id: str) -> dict[str, Any] | None:
    return _value(
        await _client().store.get_item(
            _project_namespace(project_id, PRODUCT_PROJECT_UPLOADS_NAMESPACE),
            upload_id,
        )
    )


async def list_product_uploads(project_id: str) -> list[dict[str, Any]]:
    result = await _client().store.search_items(
        _project_namespace(project_id, PRODUCT_PROJECT_UPLOADS_NAMESPACE),
        limit=1000,
    )
    items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
    uploads = [value for item in items or [] if (value := _value(item)) is not None]
    uploads.sort(key=lambda item: item.get("created_at", ""))
    return uploads


async def delete_product_upload(project_id: str, upload_id: str) -> bool:
    item = await _client().store.get_item(
        _project_namespace(project_id, PRODUCT_PROJECT_UPLOADS_NAMESPACE),
        upload_id,
    )
    if not _value(item):
        return False
    await _client().store.delete_item(
        _project_namespace(project_id, PRODUCT_PROJECT_UPLOADS_NAMESPACE),
        upload_id,
    )
    return True


async def _delete_product_document(project_id: str, doc: dict[str, Any]) -> None:
    keys = {
        str(doc.get("store_key") or ""),
        product_doc_store_key(str(doc.get("doc_key") or "")),
    }
    keys.update(str(key) for key in doc.get("legacy_doc_keys", []) if key)
    for key in {key for key in keys if key}:
        try:
            await _client().store.delete_item(
                _project_namespace(project_id, PRODUCT_PROJECT_DOCUMENTS_NAMESPACE),
                key,
            )
        except Exception:
            pass
        versions = await list_product_document_versions(project_id, key)
        for version in versions:
            version_key = str(version.get("version") or "")
            if version_key:
                await _client().store.delete_item(
                    _document_version_namespace(project_id, product_doc_store_key(key)),
                    version_key,
                )


async def save_product_document(
    *,
    project_id: str,
    doc_key: str,
    content: str,
    summary: str,
    metadata: dict[str, Any] | None = None,
    created_by: str | None = None,
    source_thread_id: str | None = None,
    source_run_id: str | None = None,
    source_message_ids: list[str] | None = None,
) -> dict[str, Any]:
    raw_doc_key = doc_key
    logical_key = normalize_product_doc_key(raw_doc_key)
    store_key = product_doc_store_key(raw_doc_key)
    existing = await get_product_document(project_id, raw_doc_key)
    version = int((existing or {}).get("current_version") or 0) + 1
    now = _now_iso()
    document = {
        "project_id": project_id,
        "doc_key": logical_key,
        "store_key": store_key,
        "current_version": version,
        "content": content,
        "summary": summary,
        "metadata": metadata or {},
        "updated_at": now,
        "created_at": (existing or {}).get("created_at") or now,
    }
    await _client().store.put_item(
        _project_namespace(project_id, PRODUCT_PROJECT_DOCUMENTS_NAMESPACE),
        store_key,
        document,
    )
    version_record = {
        "project_id": project_id,
        "doc_key": logical_key,
        "store_key": store_key,
        "version": version,
        "content": content,
        "summary": summary,
        "metadata": metadata or {},
        "created_by": created_by,
        "created_at": now,
        "source_thread_id": source_thread_id,
        "source_run_id": source_run_id,
        "source_message_ids": source_message_ids or [],
    }
    await _client().store.put_item(
        _document_version_namespace(project_id, store_key),
        str(version),
        version_record,
    )
    return document


async def list_product_document_versions(project_id: str, doc_key: str) -> list[dict[str, Any]]:
    raw_doc_key = doc_key.strip()
    logical_key = normalize_product_doc_key(raw_doc_key)
    store_key = product_doc_store_key(raw_doc_key)
    keys = [store_key]
    if raw_doc_key and raw_doc_key != store_key:
        keys.append(raw_doc_key)
    versions: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for key in keys:
        result = await _client().store.search_items(
            _document_version_namespace(project_id, key),
            limit=1000,
        )
        items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
        for item in items or []:
            value = _value(item)
            if value is None:
                continue
            version = int(value.get("version") or 0)
            dedupe_key = (str(value.get("created_at") or ""), version)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            versions.append({**value, "doc_key": logical_key, "store_key": store_key})
    versions.sort(key=lambda item: int(item.get("version") or 0), reverse=True)
    return versions


async def get_product_feature(project_id: str, feature_key: str) -> dict[str, Any] | None:
    return _value(
        await _client().store.get_item(
            _project_namespace(project_id, PRODUCT_PROJECT_FEATURES_NAMESPACE),
            feature_key,
        )
    )


async def list_product_features(project_id: str) -> list[dict[str, Any]]:
    result = await _client().store.search_items(
        _project_namespace(project_id, PRODUCT_PROJECT_FEATURES_NAMESPACE),
        limit=1000,
    )
    items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
    features = [value for item in items or [] if (value := _value(item)) is not None]
    features.sort(key=lambda item: item.get("feature_key", ""))
    return features


async def list_product_threads(project_id: str) -> list[dict[str, Any]]:
    result = await _client().store.search_items(
        _project_namespace(project_id, PRODUCT_PROJECT_THREADS_NAMESPACE),
        limit=1000,
    )
    items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
    threads = [value for item in items or [] if (value := _value(item)) is not None]
    threads.sort(key=lambda item: item.get("created_at", ""))
    return threads


async def upsert_product_feature(
    *,
    project_id: str,
    feature_key: str,
    title: str,
    description: str = "",
    depends_on: list[str] | None = None,
    status: str | None = None,
    design_doc_key: str | None = None,
    acceptance_criteria: list[str] | None = None,
    engineering_thread_id: str | None = None,
    pr_url: str | None = None,
) -> dict[str, Any]:
    existing = await get_product_feature(project_id, feature_key)
    now = _now_iso()
    record = {
        **(existing or {}),
        "project_id": project_id,
        "feature_key": feature_key,
        "title": title,
        "description": description,
        "depends_on": depends_on
        if depends_on is not None
        else (existing or {}).get("depends_on", []),
        "status": status or (existing or {}).get("status") or DEFAULT_FEATURE_STATUS,
        "design_doc_key": design_doc_key
        if design_doc_key is not None
        else (existing or {}).get("design_doc_key"),
        "acceptance_criteria": acceptance_criteria
        if acceptance_criteria is not None
        else (existing or {}).get("acceptance_criteria", []),
        "engineering_thread_id": engineering_thread_id
        if engineering_thread_id is not None
        else (existing or {}).get("engineering_thread_id"),
        "pr_url": pr_url if pr_url is not None else (existing or {}).get("pr_url"),
        "updated_at": now,
    }
    if existing is None:
        record["created_at"] = now
    await _client().store.put_item(
        _project_namespace(project_id, PRODUCT_PROJECT_FEATURES_NAMESPACE),
        feature_key,
        record,
    )
    return record


async def record_engineering_task(
    *,
    project_id: str,
    feature_key: str,
    thread_id: str,
    run_id: str | None,
    title: str,
    repo: dict[str, str],
    status: str,
) -> dict[str, Any]:
    now = _now_iso()
    record = {
        "project_id": project_id,
        "feature_key": feature_key,
        "thread_id": thread_id,
        "run_id": run_id,
        "title": title,
        "repo": repo,
        "status": status,
        "created_at": now,
        "updated_at": now,
    }
    await _client().store.put_item(
        _project_namespace(project_id, PRODUCT_PROJECT_ENGINEERING_TASKS_NAMESPACE),
        thread_id,
        record,
    )
    return record


async def update_engineering_task(
    *,
    project_id: str,
    thread_id: str,
    patch: dict[str, Any],
) -> dict[str, Any] | None:
    existing = _value(
        await _client().store.get_item(
            _project_namespace(project_id, PRODUCT_PROJECT_ENGINEERING_TASKS_NAMESPACE),
            thread_id,
        )
    )
    if not existing:
        return None
    record = {**existing, **patch, "updated_at": _now_iso()}
    await _client().store.put_item(
        _project_namespace(project_id, PRODUCT_PROJECT_ENGINEERING_TASKS_NAMESPACE),
        thread_id,
        record,
    )
    return record


async def list_engineering_tasks(project_id: str) -> list[dict[str, Any]]:
    result = await _client().store.search_items(
        _project_namespace(project_id, PRODUCT_PROJECT_ENGINEERING_TASKS_NAMESPACE),
        limit=1000,
    )
    items = result.get("items") if isinstance(result, dict) else getattr(result, "items", [])
    tasks = [value for item in items or [] if (value := _value(item)) is not None]
    tasks.sort(key=lambda item: item.get("created_at", ""))
    return tasks


async def delete_product_project(project_id: str) -> bool:
    project = await get_product_project(project_id)
    if not project:
        return False

    for document in await list_product_documents(project_id):
        await _delete_product_document(project_id, document)

    for upload in await list_product_uploads(project_id):
        upload_id = str(upload.get("upload_id") or "")
        if upload_id:
            await _client().store.delete_item(
                _project_namespace(project_id, PRODUCT_PROJECT_UPLOADS_NAMESPACE),
                upload_id,
            )

    for feature in await list_product_features(project_id):
        feature_key = str(feature.get("feature_key") or "")
        if feature_key:
            await _client().store.delete_item(
                _project_namespace(project_id, PRODUCT_PROJECT_FEATURES_NAMESPACE),
                feature_key,
            )

    for task in await list_engineering_tasks(project_id):
        task_key = str(task.get("thread_id") or task.get("task_id") or "")
        if task_key:
            await _client().store.delete_item(
                _project_namespace(project_id, PRODUCT_PROJECT_ENGINEERING_TASKS_NAMESPACE),
                task_key,
            )

    for thread in await list_product_threads(project_id):
        thread_key = str(thread.get("thread_id") or "")
        if thread_key:
            await _client().store.delete_item(
                _project_namespace(project_id, PRODUCT_PROJECT_THREADS_NAMESPACE),
                thread_key,
            )

    await _client().store.delete_item(PRODUCT_PROJECTS_NAMESPACE, project_id)
    return True

"""Tools for Product Agent project planning and engineering dispatch."""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.config import get_config

from ..dashboard.product_projects import (
    PRODUCT_APPROVAL_APPROVED,
    PRODUCT_APPROVAL_PENDING,
    PRODUCT_APPROVAL_REJECTED,
    get_product_document,
    get_product_feature,
    get_product_project,
    get_product_upload,
    list_engineering_tasks,
    list_product_document_versions,
    list_product_documents,
    list_product_features,
    list_product_uploads,
    product_approval_status,
    record_engineering_task,
    save_product_document,
    set_product_approval,
    update_engineering_task,
    upsert_product_feature,
    upsert_product_project,
)
from ..dispatch import dispatch_agent_run
from ..utils.thread_ops import langgraph_client

_PRODUCT_ASSISTANT_ID = "product"
_ENGINEERING_APPROVAL_KEY = "engineering_dispatch"


def _configurable() -> dict[str, Any]:
    try:
        config = get_config()
    except Exception:
        return {}
    configurable = config.get("configurable", {}) if isinstance(config, dict) else {}
    return configurable if isinstance(configurable, dict) else {}


def _thread_id() -> str | None:
    thread_id = _configurable().get("thread_id")
    return thread_id if isinstance(thread_id, str) and thread_id else None


def _project_id(explicit: str | None = None) -> str | None:
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    project_id = _configurable().get("product_project_id")
    return project_id if isinstance(project_id, str) and project_id else None


def _login() -> str | None:
    login = _configurable().get("github_login")
    return login if isinstance(login, str) and login else None


def _user_email() -> str | None:
    email = _configurable().get("user_email")
    return email if isinstance(email, str) and email else None


def _repo(owner: str, name: str) -> dict[str, str]:
    return {"owner": owner.strip(), "name": name.strip()}


def _split_lines(value: list[str] | str | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [line.strip() for line in value.splitlines() if line.strip()]


def _document_index(document: dict[str, Any]) -> dict[str, Any]:
    content = str(document.get("content") or "")
    return {
        key: value
        for key, value in document.items()
        if key != "content"
    } | {"content_chars": len(content)}


def _document_metadata_text(document: dict[str, Any]) -> str:
    metadata = document.get("metadata") if isinstance(document.get("metadata"), dict) else {}
    parts = [
        str(document.get("doc_key") or ""),
        str(document.get("summary") or ""),
    ]
    for key, value in metadata.items():
        parts.append(str(key))
        if isinstance(value, (list, tuple, set)):
            parts.extend(str(item) for item in value)
        elif isinstance(value, dict):
            parts.extend(f"{inner_key} {inner_value}" for inner_key, inner_value in value.items())
        else:
            parts.append(str(value))
    return "\n".join(parts).lower()


async def upsert_product_project_tool(
    title: str,
    project_id: str | None = None,
    repo_owner: str | None = None,
    repo_name: str | None = None,
    status: str | None = None,
    current_phase: str | None = None,
) -> dict[str, Any]:
    """Create or update the durable Product Project record.

    Call this early in a product-planning conversation. Product project state is
    stored in LangGraph Store, not in a sandbox. Reuse the returned project_id
    in later document, feature, and engineering-dispatch calls.
    """
    repo = None
    if repo_owner and repo_name:
        repo = _repo(repo_owner, repo_name)
    record = await upsert_product_project(
        project_id=_project_id(project_id),
        title=title,
        owner_login=_login(),
        repo=repo,
        status=status,
        current_phase=current_phase,
        source_thread_id=_thread_id(),
    )
    return {"ok": True, "project": record}


async def get_product_project_tool(
    project_id: str | None = None,
    include_document_content: bool = False,
) -> dict[str, Any]:
    """Read the current Product Project, document index, uploaded document index, and features.

    By default Product documents are returned as metadata/index records only.
    Set include_document_content=True only when the full current documents are
    genuinely needed; prefer `get_product_document_tool` or
    `search_product_documents_tool` for targeted reads.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    project = await get_product_project(resolved_project_id)
    if not project:
        return {"ok": False, "error": "product project not found"}
    uploads = [
        {key: value for key, value in upload.items() if key != "content"}
        for upload in await list_product_uploads(resolved_project_id)
    ]
    documents = await list_product_documents(resolved_project_id)
    if not include_document_content:
        documents = [_document_index(document) for document in documents]
    return {
        "ok": True,
        "project": project,
        "documents": documents,
        "uploaded_documents": uploads,
        "features": await list_product_features(resolved_project_id),
        "engineering_tasks": await list_engineering_tasks(resolved_project_id),
    }


async def get_product_project_context_tool(
    project_id: str,
    feature_key: str | None = None,
    include_document_content: bool = False,
) -> dict[str, Any]:
    """Read durable Product Project context.

    This tool is safe for the main coding agent. It returns the latest project,
    documents, feature DAG, engineering task records, and optionally the selected
    feature. By default it returns document metadata only; set
    include_document_content=True when full Product documents are needed.
    Product state is loaded from LangGraph Store, not from a sandbox.
    """
    project = await get_product_project(project_id)
    if not project:
        return {"ok": False, "error": "product project not found"}
    documents = await list_product_documents(project_id)
    uploads = await list_product_uploads(project_id)
    if not include_document_content:
        documents = [
            {key: value for key, value in document.items() if key != "content"}
            for document in documents
        ]
        uploads = [
            {key: value for key, value in upload.items() if key != "content"} for upload in uploads
        ]
    features = await list_product_features(project_id)
    selected_feature = None
    if feature_key:
        selected_feature = next(
            (feature for feature in features if feature.get("feature_key") == feature_key),
            None,
        )
    return {
        "ok": True,
        "project": project,
        "documents": documents,
        "uploaded_documents": uploads,
        "features": features,
        "selected_feature": selected_feature,
        "engineering_tasks": await list_engineering_tasks(project_id),
    }


async def record_product_pr_status_tool(
    project_id: str | None = None,
    feature_key: str | None = None,
    pr_url: str | None = None,
    status: str = "pr_opened",
    summary: str = "",
    thread_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Record PR/status progress for a Product-dispatched engineering task.

    Main Agent runs that were not dispatched by Product Agent can call this
    safely; it returns a clear error when product_project_id is unavailable.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {
            "ok": False,
            "error": "product_project_id missing; this run was not dispatched by Product Agent",
        }
    project = await get_product_project(resolved_project_id)
    if not project:
        return {"ok": False, "error": "product project not found"}

    resolved_feature_key = (
        feature_key
        if isinstance(feature_key, str) and feature_key.strip()
        else _configurable().get("product_feature_key")
    )
    resolved_feature_key = (
        resolved_feature_key.strip() if isinstance(resolved_feature_key, str) else ""
    )
    resolved_thread_id = thread_id.strip() if isinstance(thread_id, str) and thread_id else _thread_id()
    if not resolved_thread_id:
        return {"ok": False, "error": "engineering thread_id missing"}

    normalized_status = (status or "pr_opened").strip()
    allowed_statuses = {
        "in_progress",
        "pr_opened",
        "pr_updated",
        "completed",
        "blocked",
        "failed",
        "merged",
    }
    if normalized_status not in allowed_statuses:
        return {
            "ok": False,
            "error": f"unsupported status {normalized_status!r}",
            "allowed_statuses": sorted(allowed_statuses),
        }

    cleaned_pr_url = pr_url.strip() if isinstance(pr_url, str) and pr_url.strip() else None
    feature = None
    if resolved_feature_key:
        feature = await get_product_feature(resolved_project_id, resolved_feature_key)
        if not feature:
            return {"ok": False, "error": f"feature {resolved_feature_key!r} not found"}
        feature = await upsert_product_feature(
            project_id=resolved_project_id,
            feature_key=resolved_feature_key,
            title=str(feature.get("title") or resolved_feature_key),
            description=str(feature.get("description") or ""),
            depends_on=list(feature.get("depends_on") or []),
            status=normalized_status,
            design_doc_key=feature.get("design_doc_key"),
            acceptance_criteria=list(feature.get("acceptance_criteria") or []),
            engineering_thread_id=resolved_thread_id,
            pr_url=cleaned_pr_url,
        )

    task_patch: dict[str, Any] = {
        "feature_key": resolved_feature_key,
        "status": normalized_status,
    }
    if cleaned_pr_url:
        task_patch["pr_url"] = cleaned_pr_url
    if summary.strip():
        task_patch["summary"] = summary.strip()
    resolved_run_id = run_id or _configurable().get("run_id")
    if resolved_run_id:
        task_patch["run_id"] = resolved_run_id
    task = await update_engineering_task(
        project_id=resolved_project_id,
        thread_id=resolved_thread_id,
        patch=task_patch,
    )
    return {
        "ok": True,
        "project_id": resolved_project_id,
        "feature_key": resolved_feature_key or None,
        "thread_id": resolved_thread_id,
        "status": normalized_status,
        "pr_url": cleaned_pr_url,
        "feature": feature,
        "engineering_task": task,
        "warning": None if task else "engineering task record not found; feature status updated only",
    }


async def save_product_document_tool(
    doc_key: str,
    content: str,
    summary: str,
    metadata: dict[str, Any] | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Save a Product Project Markdown document and append a version record.

    Use stable Markdown doc keys such as requirements.md, architecture.md,
    tech-stack.md, frontend-design.md, feature-design-review.md,
    implementation-plan.md, or features/<feature-key>.md. For feature design
    documents, include structured metadata fields such as feature_key,
    api_routes, db_tables, db_fields, permissions, events, ui_pages,
    shared_terms, depends_on, open_questions, and conflict_notes. The storage
    layer maps doc keys to Store-safe keys.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    if not doc_key.strip():
        return {"ok": False, "error": "doc_key is required"}
    if not content.strip():
        return {"ok": False, "error": "content is required"}
    document = await save_product_document(
        project_id=resolved_project_id,
        doc_key=doc_key.strip(),
        content=content,
        summary=summary.strip(),
        metadata=metadata if isinstance(metadata, dict) else None,
        created_by=_login(),
        source_thread_id=_thread_id(),
        source_run_id=_configurable().get("run_id"),
    )
    return {"ok": True, "document": document}


async def get_product_document_tool(
    doc_key: str,
    project_id: str | None = None,
    include_versions: bool = False,
    offset: int = 0,
    limit: int = 20_000,
) -> dict[str, Any]:
    """Read one Product Project document chunk, optionally with version history.

    Use offset/limit for progressive reading of long documents. The returned
    document contains only the requested content slice plus metadata.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    document = await get_product_document(resolved_project_id, doc_key)
    if not document:
        return {"ok": False, "error": "document not found"}
    content = str(document.get("content") or "")
    start = max(0, int(offset or 0))
    size = min(max(1, int(limit or 20_000)), 40_000)
    end = min(len(content), start + size)
    result_document = {
        **document,
        "content": content[start:end],
        "content_offset": start,
        "next_offset": end if end < len(content) else None,
        "total_chars": len(content),
    }
    result: dict[str, Any] = {"ok": True, "document": result_document}
    if include_versions:
        result["versions"] = await list_product_document_versions(resolved_project_id, doc_key)
    return result


async def search_product_documents_tool(
    query: str,
    project_id: str | None = None,
    doc_key_prefix: str | None = None,
    feature_key: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    """Search Product Project document indexes and content for targeted reads.

    Use this before opening long documents during reconciliation. Results return
    document metadata, a short content snippet, and match counts, not full
    document bodies.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    needle = query.strip().lower()
    if not needle:
        return {"ok": False, "error": "query is required"}
    max_results = min(max(1, int(limit or 10)), 25)
    docs = await list_product_documents(resolved_project_id)
    matches: list[dict[str, Any]] = []
    for document in docs:
        doc_key = str(document.get("doc_key") or "")
        if doc_key_prefix and not doc_key.startswith(doc_key_prefix):
            continue
        metadata = document.get("metadata") if isinstance(document.get("metadata"), dict) else {}
        if feature_key and metadata.get("feature_key") != feature_key:
            continue
        content = str(document.get("content") or "")
        haystack = f"{_document_metadata_text(document)}\n{content.lower()}"
        count = haystack.count(needle)
        if count <= 0:
            continue
        index = content.lower().find(needle)
        start = max(0, index - 500) if index >= 0 else 0
        end = min(len(content), (index if index >= 0 else 0) + len(needle) + 500)
        matches.append(
            {
                "document": _document_index(document),
                "match_count": count,
                "snippet": content[start:end],
                "snippet_offset": start,
            }
        )
    matches.sort(key=lambda item: item["match_count"], reverse=True)
    return {"ok": True, "query": query, "matches": matches[:max_results]}


async def read_product_upload_tool(
    upload_id: str,
    project_id: str | None = None,
    offset: int = 0,
    limit: int = 20_000,
) -> dict[str, Any]:
    """Read extracted text from one uploaded Product Project document.

    Use this after inspecting `get_product_project_tool` or the chat-provided
    uploaded document index. Uploads are addressed by `upload_id`, not file name.
    `offset` and `limit` support progressive reading for large documents.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    upload = await get_product_upload(resolved_project_id, upload_id.strip())
    if not upload:
        return {"ok": False, "error": "uploaded document not found"}
    content = str(upload.get("content") or "")
    start = max(0, int(offset or 0))
    size = min(max(1, int(limit or 20_000)), 40_000)
    end = min(len(content), start + size)
    return {
        "ok": True,
        "upload": {key: value for key, value in upload.items() if key != "content"},
        "content": content[start:end],
        "offset": start,
        "next_offset": end if end < len(content) else None,
        "total_chars": len(content),
    }


async def upsert_product_feature_tool(
    feature_key: str,
    title: str,
    description: str = "",
    depends_on: list[str] | str | None = None,
    status: str | None = None,
    design_doc_key: str | None = None,
    acceptance_criteria: list[str] | str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Create or update one feature in the Product Project feature DAG."""
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    record = await upsert_product_feature(
        project_id=resolved_project_id,
        feature_key=feature_key.strip(),
        title=title.strip(),
        description=description.strip(),
        depends_on=_split_lines(depends_on),
        status=status,
        design_doc_key=design_doc_key,
        acceptance_criteria=_split_lines(acceptance_criteria),
    )
    return {"ok": True, "feature": record}


async def list_product_features_tool(project_id: str | None = None) -> dict[str, Any]:
    """List Product Project features and their dependency/status metadata."""
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    return {"ok": True, "features": await list_product_features(resolved_project_id)}


async def request_product_approval_tool(
    approval_key: str,
    summary: str,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Record that Product Agent is waiting for user approval.

    Use approval keys such as requirements_scope, architecture_design,
    feature_breakdown, tech_stack, feature_design, frontend_design, or
    engineering_dispatch. After calling this tool, ask the user to approve or
    request changes and stop. Do not proceed past the gate until the user
    explicitly confirms and `record_product_approval_tool` records approval.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    project = await set_product_approval(
        project_id=resolved_project_id,
        approval_key=approval_key.strip(),
        status=PRODUCT_APPROVAL_PENDING,
        summary=summary.strip(),
        requested_by=_login(),
    )
    if not project:
        return {"ok": False, "error": "product project not found"}
    return {"ok": True, "project": project, "approval_key": approval_key, "status": "pending"}


async def record_product_approval_tool(
    approval_key: str,
    approved: bool,
    summary: str,
    notes: str = "",
    project_id: str | None = None,
) -> dict[str, Any]:
    """Record the user's explicit approve/reject decision for a product gate.

    Call this only after the latest user message clearly approves or rejects the
    pending gate. This is the conversation-level human-in-the-loop record used
    by Product Agent tools to enforce gated actions.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    project = await set_product_approval(
        project_id=resolved_project_id,
        approval_key=approval_key.strip(),
        status=PRODUCT_APPROVAL_APPROVED if approved else PRODUCT_APPROVAL_REJECTED,
        summary=summary.strip(),
        decided_by=_login(),
        notes=notes.strip(),
    )
    if not project:
        return {"ok": False, "error": "product project not found"}
    return {
        "ok": True,
        "project": project,
        "approval_key": approval_key,
        "status": PRODUCT_APPROVAL_APPROVED if approved else PRODUCT_APPROVAL_REJECTED,
    }


def _feature_design_prompt(
    *,
    project: dict[str, Any],
    feature: dict[str, Any],
    documents: list[dict[str, Any]],
    repo: dict[str, str] | None,
) -> str:
    docs_text = "\n".join(
        "- {doc_key} (version {version}, updated {updated_at}, {chars} chars): {summary}".format(
            doc_key=doc.get("doc_key"),
            version=doc.get("current_version") or "?",
            updated_at=doc.get("updated_at") or "unknown",
            chars=doc.get("content_chars") or "?",
            summary=doc.get("summary") or "no summary",
        )
        for doc in documents
    )
    return f"""Design this Product Project feature in detail.

Product project: {project.get("project_id")} - {project.get("title")}
Repository: {repo or project.get("repo") or "not selected"}

Feature:
- key: {feature.get("feature_key")}
- title: {feature.get("title")}
- description: {feature.get("description") or ""}
- depends_on: {feature.get("depends_on") or []}

Product documents:
{docs_text or "- No documents saved yet."}

The full Product documents are not included in this prompt. Read only the
documents you need with `get_product_document_tool(doc_key=...)`. For UI
features, read `frontend-design.md` if it exists before designing page-level
behavior. For API/data work, read `architecture.md`, `tech-stack.md`, and the
most relevant requirements or implementation-plan document as needed.

Produce and persist `features/{feature.get("feature_key")}.md` with:
- user/system goal
- functional scope and out-of-scope items
- full API contracts
- database changes
- permissions
- errors and edge cases
- async jobs or event flows
- frontend impact if any
- 3-8 acceptance criteria
- implementation notes for the main engineering agent

When saving the feature design document, pass structured `metadata` with these
machine-checkable fields where applicable:
- feature_key
- api_routes
- db_tables
- db_fields
- permissions
- events
- ui_pages
- shared_terms
- depends_on
- open_questions
- conflict_notes

Also update the ProductFeature with status `design_review` and a design_doc_key.
Do not dispatch engineering work.
"""


async def dispatch_feature_design_task_tool(
    feature_key: str,
    repo_owner: str | None = None,
    repo_name: str | None = None,
    project_id: str | None = None,
) -> dict[str, Any]:
    """Start a separate Product Agent thread to design one feature.

    This creates a child product thread for detailed feature design. The child
    thread persists its output back into the same Product Project Store records.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    project = await get_product_project(resolved_project_id)
    if not project:
        return {"ok": False, "error": "product project not found"}
    features = await list_product_features(resolved_project_id)
    feature = next((item for item in features if item.get("feature_key") == feature_key), None)
    if not feature:
        return {"ok": False, "error": f"feature {feature_key!r} not found"}
    documents = [
        {
            key: value
            for key, value in document.items()
            if key not in {"content"}
        }
        | {"content_chars": len(str(document.get("content") or ""))}
        for document in await list_product_documents(resolved_project_id)
    ]
    repo = None
    if repo_owner and repo_name:
        repo = _repo(repo_owner, repo_name)
    elif isinstance(project.get("repo"), dict):
        repo = project["repo"]
    thread_id = str(uuid.uuid4())
    metadata = {
        "source": "product",
        "kind": "feature_design",
        "project_id": resolved_project_id,
        "parent_product_thread_id": _thread_id(),
        "feature_key": feature_key,
        "title": f"Design: {feature.get('title') or feature_key}",
        "github_login": _login(),
    }
    client = langgraph_client()
    await client.threads.create(thread_id=thread_id, metadata=metadata, if_exists="do_nothing")
    await client.threads.update(thread_id=thread_id, metadata=metadata)
    configurable = {
        "thread_id": thread_id,
        "source": "product",
        "github_login": _login(),
        "user_email": _user_email(),
        "product_project_id": resolved_project_id,
        "product_feature_key": feature_key,
        "feature_design_child": True,
    }
    if repo:
        configurable["repo"] = repo
    run = await dispatch_agent_run(
        thread_id,
        _feature_design_prompt(project=project, feature=feature, documents=documents, repo=repo),
        configurable,
        source="product",
        assistant_id=_PRODUCT_ASSISTANT_ID,
        metadata=metadata,
        client=client,
    )
    run_id = run.get("run_id") if isinstance(run, dict) else getattr(run, "run_id", None)
    return {"ok": True, "thread_id": thread_id, "run_id": run_id, "feature_key": feature_key}


def _engineering_prompt(
    *,
    project: dict[str, Any],
    feature: dict[str, Any] | None,
    title: str,
    task_description: str,
    acceptance_criteria: list[str],
    technical_context: str,
    documents: list[dict[str, Any]],
    merged_dependencies: list[dict[str, Any]],
) -> str:
    docs_text = "\n".join(
        "- {doc_key} (version {version}, updated {updated_at}, {chars} chars)".format(
            doc_key=doc.get("doc_key"),
            version=doc.get("current_version") or "?",
            updated_at=doc.get("updated_at") or "unknown",
            chars=len(str(doc.get("content") or "")),
        )
        for doc in documents
    )
    criteria_text = "\n".join(f"- {item}" for item in acceptance_criteria)
    deps_text = "\n".join(
        f"- {dep.get('feature_key')}: {dep.get('title')} ({dep.get('pr_url') or 'merged'})"
        for dep in merged_dependencies
    )
    feature_text = ""
    if feature:
        feature_text = (
            f"Feature key: {feature.get('feature_key')}\n"
            f"Feature title: {feature.get('title')}\n"
            f"Feature description: {feature.get('description') or ''}\n"
        )
    return f"""You are implementing one engineering task dispatched by the Product Agent.

Product project: {project.get("project_id")} - {project.get("title")}
Repository: {project.get("repo") or "see run config"}
Product feature key: {feature.get("feature_key") if feature else "not provided"}

Task title: {title}
{feature_text}
Task description:
{task_description}

Merged upstream dependencies:
{deps_text or "- None"}

Acceptance criteria:
{criteria_text or "- Implement the described behavior and verify it with relevant tests."}

Technical context:
{technical_context or "- Follow the existing repository architecture and conventions."}

Product documents:
{docs_text or "- No product documents were saved yet."}

The full Product documents are not included in this prompt. Use
`get_product_project_context_tool(project_id="{project.get("project_id")}", feature_key="{feature.get("feature_key") if feature else ""}", include_document_content=True)`
when detailed product context is needed.

Requirements:
- Keep changes scoped to this feature.
- Preserve the selected architecture and product contracts.
- Follow the repository's existing technology stack, style, and tests.
- Run relevant tests before finishing.
- Open or update a draft PR when implementation is ready.
- After opening/updating the PR, call `record_product_pr_status_tool` with the PR URL and status `pr_opened` or `pr_updated`.
- Report the PR URL, test results, and blockers.
"""


async def dispatch_engineering_task_tool(
    title: str,
    repo_owner: str,
    repo_name: str,
    task_description: str,
    acceptance_criteria: list[str] | str | None = None,
    technical_context: str = "",
    project_id: str | None = None,
    feature_key: str | None = None,
) -> dict[str, Any]:
    """Dispatch a ready feature to the main coding agent.

    Conservative dependency policy: if the selected feature depends on any
    feature that is not merged, this tool does not start an engineering run.
    """
    resolved_project_id = _project_id(project_id)
    if not resolved_project_id:
        return {"ok": False, "error": "product_project_id missing"}
    project = await get_product_project(resolved_project_id)
    if not project:
        return {"ok": False, "error": "product project not found"}
    approval_status = await product_approval_status(resolved_project_id, _ENGINEERING_APPROVAL_KEY)
    if approval_status != PRODUCT_APPROVAL_APPROVED:
        return {
            "ok": False,
            "error": "engineering dispatch requires approved engineering_dispatch gate",
            "approval_key": _ENGINEERING_APPROVAL_KEY,
            "approval_status": approval_status,
        }

    feature = None
    merged_dependencies: list[dict[str, Any]] = []
    blocked_by: list[dict[str, Any]] = []
    if feature_key:
        features = await list_product_features(resolved_project_id)
        feature_map = {item.get("feature_key"): item for item in features}
        feature = feature_map.get(feature_key)
        if not feature:
            return {"ok": False, "error": f"feature {feature_key!r} not found"}
        for dependency_key in feature.get("depends_on") or []:
            dependency = feature_map.get(dependency_key)
            if dependency and dependency.get("status") == "merged":
                merged_dependencies.append(dependency)
            else:
                blocked_by.append(
                    dependency
                    or {
                        "feature_key": dependency_key,
                        "status": "missing",
                    }
                )
        if blocked_by:
            await upsert_product_feature(
                project_id=resolved_project_id,
                feature_key=feature_key,
                title=str(feature.get("title") or title),
                description=str(feature.get("description") or ""),
                depends_on=list(feature.get("depends_on") or []),
                status="blocked",
                design_doc_key=feature.get("design_doc_key"),
                acceptance_criteria=list(feature.get("acceptance_criteria") or []),
            )
            return {
                "ok": False,
                "error": "feature has unmerged dependencies",
                "blocked_by": blocked_by,
            }

    documents = await list_product_documents(resolved_project_id)
    repo = _repo(repo_owner, repo_name)
    engineering_thread_id = str(uuid.uuid4())
    prompt = _engineering_prompt(
        project={**project, "repo": repo},
        feature=feature,
        title=title.strip(),
        task_description=task_description.strip(),
        acceptance_criteria=_split_lines(acceptance_criteria),
        technical_context=technical_context.strip(),
        documents=documents,
        merged_dependencies=merged_dependencies,
    )

    metadata = {
        "source": "product",
        "kind": "engineering_task",
        "project_id": resolved_project_id,
        "parent_product_thread_id": _thread_id(),
        "feature_key": feature_key,
        "depends_on": feature.get("depends_on") if feature else [],
        "repo_owner": repo_owner,
        "repo_name": repo_name,
        "title": title.strip(),
        "github_login": _login(),
    }
    client = langgraph_client()
    await client.threads.create(
        thread_id=engineering_thread_id,
        metadata=metadata,
        if_exists="do_nothing",
    )
    await client.threads.update(thread_id=engineering_thread_id, metadata=metadata)
    run = await dispatch_agent_run(
        engineering_thread_id,
        prompt,
        {
            "thread_id": engineering_thread_id,
            "source": "product",
            "github_login": _login(),
            "user_email": _user_email(),
            "repo": repo,
            "parent_product_thread_id": _thread_id(),
            "product_project_id": resolved_project_id,
            "product_feature_key": feature_key,
        },
        source="product",
        assistant_id="agent",
        metadata=metadata,
        client=client,
    )
    run_id = run.get("run_id") if isinstance(run, dict) else getattr(run, "run_id", None)
    await record_engineering_task(
        project_id=resolved_project_id,
        feature_key=feature_key or "",
        thread_id=engineering_thread_id,
        run_id=run_id,
        title=title.strip(),
        repo=repo,
        status="in_progress",
    )
    if feature_key and feature:
        await upsert_product_feature(
            project_id=resolved_project_id,
            feature_key=feature_key,
            title=str(feature.get("title") or title),
            description=str(feature.get("description") or ""),
            depends_on=list(feature.get("depends_on") or []),
            status="in_progress",
            design_doc_key=feature.get("design_doc_key"),
            acceptance_criteria=list(feature.get("acceptance_criteria") or []),
            engineering_thread_id=engineering_thread_id,
        )
    return {
        "ok": True,
        "thread_id": engineering_thread_id,
        "run_id": run_id,
        "project_id": resolved_project_id,
        "feature_key": feature_key,
    }
